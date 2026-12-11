"""The checkpoint converter must copy weights exactly and refuse code hidden in a pickle."""

from __future__ import annotations

import io
import json
import pickle
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml"))
import convert_checkpoint as cc  # noqa: E402


class _Evil:
    def __reduce__(self):
        import os

        return (os.system, ("echo pwned",))


def fake_pt(path: Path, payload: bytes) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ckpt/data.pkl", payload)


def test_refuses_code_in_pickle(tmp_path):
    fake_pt(tmp_path / "evil.pt", pickle.dumps({"state_dict_fp16": _Evil()}))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        cc.read_checkpoint(tmp_path / "evil.pt")


def test_safetensors_round_trip(tmp_path):
    tensors = {"a.weight": np.arange(12, dtype=np.float16).reshape(3, 4), "b.bias": np.ones(5, dtype=np.float16)}
    out = tmp_path / "model.safetensors"
    cc.write_safetensors(tensors, out, {"format": "pt"})
    raw = out.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + n])
    assert (8 + n) % 8 == 0
    for name, arr in tensors.items():
        start, end = header[name]["data_offsets"]
        got = np.frombuffer(raw[8 + n + start : 8 + n + end], dtype=np.float16).reshape(header[name]["shape"])
        assert np.array_equal(got, arr)
    assert io.BytesIO(raw).getbuffer().nbytes == 8 + n + sum(a.nbytes for a in tensors.values())
