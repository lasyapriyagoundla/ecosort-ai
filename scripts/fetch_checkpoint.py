"""Download the converted checkpoint from the Hugging Face Hub when it is missing.

The 421 MB weights do not belong in git or in the Docker image. Upload the
folder written by ml/convert_checkpoint.py to a (private) model repo once:

    huggingface-cli upload <you>/ecosort-mask2former-fold0 checkpoints/fold_0 .

then set HF_MODEL_REPO (and HF_TOKEN for a private repo) for the worker.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

target = Path(os.environ.get("CHECKPOINT_DIR", "/models/fold_0"))
if (target / "model.safetensors").exists():
    print(f"checkpoint present in {target}")
    sys.exit(0)

repo = os.environ.get("HF_MODEL_REPO")
if not repo:
    sys.exit(f"No checkpoint in {target} and HF_MODEL_REPO is not set. "
             "Mount the converted folder there or set HF_MODEL_REPO.")

from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download(repo_id=repo, local_dir=str(target), revision=os.environ.get("HF_MODEL_REVISION"))
print(f"downloaded {repo} to {target}")
