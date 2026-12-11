# Checkpoints (not in git)

Put the converted fold_0 model here:

```bash
python ml/convert_checkpoint.py --ckpt /path/to/mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0
```

This writes `model.safetensors`, `config.json` and `metadata.json`. The GPU worker
mounts this folder at `/models`. To deploy without copying files, upload the folder
to a Hugging Face model repo and set `HF_MODEL_REPO`.
