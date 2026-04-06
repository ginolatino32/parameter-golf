# CUDA Autoresearch Loop

This is the practical adaptation of the Karpathy-style `autoresearch` idea for Parameter Golf.

## Goal

Use short CUDA screening runs to filter ideas quickly, then rerun only the winners under submission-like conditions.

## Why This Matches The Challenge

- Final leaderboard entries are decided on CUDA, not MLX.
- Full 600-second runs are too expensive to waste on weak ideas.
- The challenge rewards iterative pressure on architecture, quantization, and eval, which is exactly what an autoresearch loop is good at.

## Loop

1. Start from a credible CUDA script, not the naive baseline.
   Recommended start: a top public record script in `/records/.../train_gpt.py`.
2. Clone it into a scratch working folder outside `/records/`.
   Use:

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/bootstrap_cuda_candidate.py
```

For a cleaner pre-TTT base:

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/bootstrap_cuda_candidate.py \
  --source 2026-03-22_11L_EMA_GPTQ-lite_warmdown3500_QAT015_1.1233 \
  --name 20260324-prettt-gptq-screen
```

This creates scratch candidates under:

- `scratch/cuda_candidates/`

To run a pre-defined batch on GPU:

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/run_cuda_batch.py \
  scratch/cuda_candidates/20260324-prettt-gptq-screen/first_wave.json
```
3. Run 5-minute screening probes first.
   Set `MAX_WALLCLOCK_SECONDS=300`.
4. Evaluate with the same parsed final metric each time.
   Prefer `legal_ttt_exact` when TTT is enabled.
   Otherwise prefer `final_int6_sliding_window_s64_exact`.
5. Keep only changes that improve the parsed metric without violating artifact constraints.
6. Promote winners to 600-second confirmation runs.
7. Only after confirmation, package into a fresh `/records/.../` submission folder.

## Promotion Rules

- Screen on proxy conditions:
  - 300 seconds
  - smaller train-shard prefix if needed
  - same model family
  - same final parsed metric key
- Promote when:
  - improvement is clear relative to recent local variance
  - artifact size stays in range
  - no suspicious evaluation-only regression appears

## Candidate Order

The first CUDA ports should follow this order:

1. Zero-parameter wins
   - LeakyReLU(0.5)^2
   - Partial RoPE
   - LN Scale
   - XSA
2. Training and averaging wins
   - EMA
   - better warmdown
   - tighter gradient clipping
3. Compression wins
   - GPTQ-lite clip search
   - better int6/int8 split
4. Eval-time wins
   - sliding-window details
   - legal score-first TTT

## Runner

The repo-local runner already parses both MLX and CUDA log formats:

```bash
python tools/mlx_autoresearch.py \
  --target cuda \
  --script ./train_gpt.py \
  --preset recordish_local \
  --set MAX_WALLCLOCK_SECONDS=300 \
  --set ITERATIONS=999999 \
  --set EVAL_STRIDE=64
```

Use that for candidate bookkeeping, then archive winning scripts and logs separately.

## Current Seed Candidates

Already bootstrapped locally:

- Top public record with TTT:
  `scratch/cuda_candidates/20260324-2026-03-23_LeakyReLU_LegalTTT_ParallelMuon-screen`
- Strongest public non-TTT base:
  `scratch/cuda_candidates/20260324-prettt-gptq-screen`

Each candidate now also has a first-wave manifest for 300-second screening.

## Practical Caution

Do not waste time screening against a weak CUDA starting point if a stronger public record implementation already exists. The competition is late enough that most wins will likely come from:

- combining existing public wins more cleanly
- simplifying costly features without losing score
- using TTT and compression more effectively
- running a tighter experimentation loop than other entrants
