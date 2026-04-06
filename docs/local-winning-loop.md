# Local Winning Loop

Use local MLX runs to screen ideas cheaply, then port only the strongest ones into a CUDA record folder.

## What This Is Good For

- Validate that `train_gpt_mlx.py` still runs end to end on your Mac.
- Compare simple directional changes cheaply: depth, MLP width, batch size, sequence length, Muon momentum, warmdown, clipping.
- Use `VAL_TOKENS_LIMIT` for fast local proxy scoring, then promote only the best candidates to full-validation runs.
- Keep a clean local experiment log with exact `final_int8_zlib_roundtrip_exact` metrics and artifact size.

## What This Is Not Good For

The current MLX starter is still much simpler than the winning CUDA submissions. It does **not** yet include the merged record stack like XSA, BigramHash, SmearGate, partial RoPE, EMA, GPTQ-lite, or legal TTT. Treat local MLX as a filter, not the final battleground.

## Setup

```bash
cd "$(git rev-parse --show-toplevel)"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install mlx numpy sentencepiece huggingface-hub datasets tqdm
python data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

## Run The Harness

List presets:

```bash
source .venv/bin/activate
python tools/mlx_autoresearch.py --list-presets
```

Fast harness verification:

```bash
source .venv/bin/activate
python tools/mlx_autoresearch.py --preset verify_smoke
```

Record-inspired fast verification:

```bash
source .venv/bin/activate
python tools/mlx_autoresearch.py --preset recordish_verify
```

Challenge-shaped smoke baseline:

```bash
source .venv/bin/activate
python tools/mlx_autoresearch.py --preset baseline_smoke
```

Record-inspired smoke:

```bash
source .venv/bin/activate
python tools/mlx_autoresearch.py --preset recordish_smoke
```

Override specific knobs inline:

```bash
source .venv/bin/activate
python tools/mlx_autoresearch.py \
  --preset recordish_local \
  --name leaky-probe \
  --set ITERATIONS=600 \
  --set TRAIN_BATCH_TOKENS=32768 \
  --notes "recordish local probe before porting to CUDA"
```

Results are stored under `logs/autoresearch/`:

- `results.tsv`: append-only experiment table
- `<run_id>/train.log`: full training log
- `<run_id>/env.json`: exact env var payload
- `<run_id>/train_gpt_mlx.py`: snapshot of the script used for that run

## Near-Term Winning Sequence

1. Keep MLX runs short and directional. You want fast ranking signals, not local hero numbers.
2. Use a validation subset for screening and reserve full validation for promotion runs.
3. Port zero-parameter wins into MLX first because they are easiest to validate locally: LN scale, partial RoPE, LeakyReLU(0.5)^2.
4. Next port training-time wins that should transfer well: EMA, better warmdown, tighter clipping, better quant clip search.
5. Leave legal TTT and the more specialized CUDA-path systems work for the PyTorch record folder once the local direction is clear.

## Suggested First Ports

- `LeakyReLU(0.5)^2` in the MLX MLP
- `LN scale` on deeper blocks
- `Partial RoPE`
- `EMA` before quantized roundtrip eval
- Better post-training quant clip search

Those are the cleanest path to making the MLX local proxy look more like the actual leaderboard stack.

## CUDA Endgame

This runner already understands the final CUDA log formats used in the record folders. When you are ready to screen ideas on a remote GPU, point it at the real script:

```bash
python tools/mlx_autoresearch.py \
  --target cuda \
  --script ./train_gpt.py \
  --preset recordish_local \
  --set MAX_WALLCLOCK_SECONDS=300 \
  --set ITERATIONS=999999 \
  --set EVAL_STRIDE=64
```

The practical strategy is:

1. Run short CUDA screening probes first.
2. Keep only ideas that improve the final parsed metric.
3. Promote the winners into full 600-second confirmation runs.
4. Move only confirmed winners into a proper `/records/.../train_gpt.py` submission folder.
