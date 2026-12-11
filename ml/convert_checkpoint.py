"""Convert the notebook's .pt checkpoint into a safe, self-contained folder.

    python ml/convert_checkpoint.py --ckpt mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0

Writes:
  model.safetensors  the FP16 weights (no pickle, so loading them cannot run code)
  metadata.json      fold, best epoch, in-training validation scores, training config, SHA-256
  config.json        the Mask2Former config, only if transformers is installed (the worker
                     downloads it once otherwise)

Needs only numpy. The .pt file is read as a zip archive and its pickle is
parsed by a restricted reader that allows six known names (tensor rebuild,
half-precision storage, OrderedDict, numpy scalar/dtype, codecs) and refuses
everything else, so a tampered checkpoint cannot execute code here.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

STORAGE_DTYPES = {"HalfStorage": (np.float16, "F16"), "FloatStorage": (np.float32, "F32"),
                  "LongStorage": (np.int64, "I64"), "BFloat16Storage": (None, "BF16")}


class _Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


class _Storage:
    def __init__(self, kind: str, key: str, numel: int):
        self.kind, self.key, self.numel = kind, key, numel


class _NumpyScalar:
    def __init__(self, dtype, raw):
        self.value = np.frombuffer(raw, dtype=dtype)[0].item()


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        allowed = {
            ("torch._utils", "_rebuild_tensor_v2"): lambda storage, offset, size, stride, *rest: _Tensor(
                storage, offset, size, stride),
            ("collections", "OrderedDict"): OrderedDict,
            ("numpy._core.multiarray", "scalar"): _NumpyScalar,
            ("numpy.core.multiarray", "scalar"): _NumpyScalar,
            ("numpy", "dtype"): lambda *a, **k: np.dtype(a[0]),
            ("_codecs", "encode"): lambda text, enc="latin1": text.encode(enc),
        }
        if (module, name) in allowed:
            return allowed[(module, name)]
        if module == "torch" and name in STORAGE_DTYPES:
            return name
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from the checkpoint")

    def persistent_load(self, pid):
        _, kind, key, _location, numel = pid
        return _Storage(kind, key, numel)


def _plain(value):
    if isinstance(value, _NumpyScalar):
        return round(value.value, 4)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def read_checkpoint(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    archive = zipfile.ZipFile(path)
    root = archive.namelist()[0].split("/")[0]
    obj = _SafeUnpickler(io.BytesIO(archive.read(f"{root}/data.pkl"))).load()
    tensors: dict[str, np.ndarray] = {}
    cache: dict[str, np.ndarray] = {}
    for name, t in obj["state_dict_fp16"].items():
        np_dtype, _ = STORAGE_DTYPES[t.storage.kind]
        if np_dtype is None:
            raise ValueError(f"{name}: bfloat16 is not supported by this reader")
        if t.storage.key not in cache:
            cache[t.storage.key] = np.frombuffer(archive.read(f"{root}/data/{t.storage.key}"), dtype=np_dtype)
        flat = cache[t.storage.key]
        itemsize = flat.itemsize
        view = np.lib.stride_tricks.as_strided(
            flat[t.offset:], shape=t.size, strides=tuple(s * itemsize for s in t.stride), writeable=False)
        tensors[name] = np.ascontiguousarray(view)
    meta = {k: _plain(v) for k, v in obj.items() if k != "state_dict_fp16"}
    return meta, tensors


def write_safetensors(tensors: dict[str, np.ndarray], path: Path, metadata: dict[str, str]) -> None:
    kinds = {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32", np.dtype(np.int64): "I64"}
    header: dict = {"__metadata__": metadata}
    offset = 0
    for name, arr in tensors.items():
        header[name] = {"dtype": kinds[arr.dtype], "shape": list(arr.shape), "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for arr in tensors.values():
            f.write(arr.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    meta, tensors = read_checkpoint(args.ckpt)
    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.out / "model.safetensors"
    write_safetensors(tensors, weights, {"format": "pt", "fold": str(meta.get("fold"))})
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()

    metadata = {
        "fold": meta.get("fold"),
        "best_epoch": meta.get("best_epoch"),
        "in_training_val_metrics": meta.get("best_val_metrics"),
        "model_id": meta.get("model_id"),
        "training_config": meta.get("config"),
        "transformers_major_version": 5,
        "transformers_note": "Weight names follow transformers 5.x (encoder.swin.*); the notebook's load report "
                             "is the 5.x format. Use transformers>=5,<6.",
        "tensors": len(tensors),
        "parameters_millions": round(sum(a.size for a in tensors.values()) / 1e6, 2),
        "sha256": digest,
        "source_file": args.ckpt.name,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    try:
        from transformers import Mask2FormerConfig
    except ImportError:
        print("transformers not installed: config.json will be downloaded by the worker on first start")
    else:
        config = Mask2FormerConfig.from_pretrained(metadata["model_id"])
        config.id2label = {0: "background", 1: "organic", 2: "non_organic"}
        config.label2id = {v: k for k, v in config.id2label.items()}
        config.to_json_file(str(args.out / "config.json"))
    print(f"wrote {args.out}: {len(tensors)} tensors, {metadata['parameters_millions']}M parameters, "
          f"sha256 {digest[:16]}")


if __name__ == "__main__":
    main()
