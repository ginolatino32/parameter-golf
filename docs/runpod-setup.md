# RunPod Setup

These steps follow the remote-machine section in `README.md`.

## 1. Add Your SSH Key In RunPod

You already have a local SSH public key on this machine:

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFtKVxK3Jjgu+JyPGAs+gngdpmZqGRXlIc5MGHPVimsF bossimanuel@MacBook-Air-3.local
```

Paste that into RunPod Settings -> SSH Keys.

## 2. Create The Pod

- Create the RunPod account.
- Use the official Parameter Golf launch template from the repo README:
  [Launch Template](https://console.runpod.io/deploy?template=y5cejece4j&ref=nl2r56th)
- Start with `1x H100`.
- Enable SSH terminal access.
- Leave the other template defaults alone.

## 3. SSH Into The Pod

RunPod will show an SSH command in the pod panel. It usually looks like:

```bash
ssh root@<host> -p <port>
```

After you connect, you should land in `/workspace`.

## 4. Bootstrap The Remote Machine

For the plain upstream baseline, clone the official repo and download one shard:

```bash
cd /workspace
git clone https://github.com/openai/parameter-golf.git
cd /workspace/parameter-golf
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

For the custom CUDA-screening workflow in this checkout, push or otherwise expose a branch/fork that contains `tools/`, `docs/`, and `scratch/`, then bootstrap against that ref:

```bash
cd /workspace
git clone <your-fork-or-branch-url> parameter-golf
cd /workspace/parameter-golf
REPO_REF=<your-branch-name> bash tools/runpod_remote_bootstrap.sh
```

## 5. First Baseline Run

From `/workspace/parameter-golf`:

```bash
RUN_ID=baseline_sp1024 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

## 6. Start Screening

Bootstrap the CUDA scratch candidates locally first if they are not already in your clone, then on the GPU box run:

```bash
cd /workspace/parameter-golf
python3 tools/bootstrap_cuda_candidate.py \
  --source 2026-03-22_11L_EMA_GPTQ-lite_warmdown3500_QAT015_1.1233 \
  --name 20260324-prettt-gptq-screen
python3 tools/run_cuda_batch.py scratch/cuda_candidates/20260324-prettt-gptq-screen/first_wave.json
```

Or run the top TTT branch instead:

```bash
cd /workspace/parameter-golf
python3 tools/bootstrap_cuda_candidate.py
python3 tools/run_cuda_batch.py scratch/cuda_candidates/20260324-2026-03-23_LeakyReLU_LegalTTT_ParallelMuon-screen/first_wave.json
```

## Practical Recommendation

- Use `--train-shards 1` while checking that the pod and scripts work.
- Once the environment is stable, increase shard count.
- Screen on the pre-TTT candidate first.
- Keep TTT tuning on a separate branch so you can tell whether the gain came from architecture/compression or from TTT.
- The helper script `tools/runpod_remote_bootstrap.sh` is part of this local workflow branch, not the upstream `openai/parameter-golf` repo.
