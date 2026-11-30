# Pinned Qwen27B resource readiness

The complete public checkpoint was downloaded to Pro6000 and verified there
against the pinned Hub LFS/Git hashes: 32 files, 18 safetensors shards,
55,586,114,863 bytes. This repository publishes selected small receipts and
model metadata only. The complete 26-record evidence archive, installer reports
and logs are retained outside Git under their recorded archive SHA.

The PC transport receipt checks archive CRC/all contained SHA and compares all
32 new file size/SHA records with the original verified NHN checkpoint. It does
not rehash the weights on the PC. Both download/installer PIDs were absent
after completion; neither setup job loaded a model or initialized CUDA.

The new runtime is Python3.12.3, Torch2.10.0+cu128 and Transformers5.24.1. It
passed a CPU import of Qwen3_5ForConditionalGeneration. Its official stable
Torch build differs from the historical NHN NVIDIA development build. Actual
GPU/model execution and per-run environment identities require their own logs.
