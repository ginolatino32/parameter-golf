# CUDA Candidate Sandbox

Source record: `2026-03-23_LeakyReLU_LegalTTT_ParallelMuon`

This folder is a scratch space for CUDA screening runs. Edit only this local `train_gpt.py`, not the source record.

## Suggested screen run

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/mlx_autoresearch.py \
  --target cuda \
  --script scratch/cuda_candidates/20260324-2026-03-23_LeakyReLU_LegalTTT_ParallelMuon-screen/train_gpt.py \
  --preset recordish_local \
  --set MAX_WALLCLOCK_SECONDS=300 \
  --set ITERATIONS=999999 \
  --set EVAL_STRIDE=64
```

## Suggested confirm run

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/mlx_autoresearch.py \
  --target cuda \
  --script scratch/cuda_candidates/20260324-2026-03-23_LeakyReLU_LegalTTT_ParallelMuon-screen/train_gpt.py \
  --preset recordish_local \
  --set MAX_WALLCLOCK_SECONDS=600 \
  --set ITERATIONS=999999 \
  --set EVAL_STRIDE=64
```

## Promotion rule

1. Screen at 300s.
2. Keep only clear improvements on the parsed final metric.
3. Confirm at 600s.
4. Only then package into a fresh `/records/.../` submission folder.
