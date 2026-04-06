# Winning Backlog

This is the active backlog for turning the local proxy into a credible feeder for final CUDA submissions.

## Public Winning Stack To Respect

These ideas show up repeatedly in the strongest public entries and should stay near the top of the queue:

- 11 layers, 512d, 3x MLP
- Muon for matrices plus Adam/AdamW for embeddings and small tensors
- Aggressive compression under the 16 MB cap
- Sliding-window eval with stride 64
- BigramHash plus SmearGate plus U-Net skips
- WD=0.04, grad clip 0.3, OrthoInit, muP scaling

## Highest-Leverage Differentiators

These are the next ideas to port or test because they move the score without obviously bloating the artifact:

1. LeakyReLU(0.5)^2
2. Legal score-first TTT
3. XSA on the deepest layers
4. Partial RoPE (16/64)
5. EMA averaging (0.997)
6. GPTQ-lite clip search
7. LN Scale (1 / sqrt(layer))

## Port Order

Start with the cheapest, cleanest wins first:

1. Zero-parameter architecture wins
2. Compression and quantization upgrades
3. Evaluation-time extraction
4. CUDA-only systems work

## Current MLX Proxy Status

Already present in the local proxy:

- Muon + Adam split optimizer
- U-Net-style skip structure
- LeakyReLU(0.5)^2 port path
- Partial RoPE port path
- LN Scale port path
- EMA port path
- Sliding-window eval port path
- XSA port path
- BigramHash port path
- SmearGate port path

Still missing from the local proxy:

- GPTQ-lite clip search
- Legal TTT
- Final CUDA submission-time compression path

## Practical Rule

Local MLX exists to rank ideas cheaply. The actual competition is won in the CUDA path, so every local change should answer one question:

Would this be worth porting into a `/records/.../train_gpt.py` submission candidate if the direction holds?
