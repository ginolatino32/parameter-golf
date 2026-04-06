#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "logs" / "autoresearch"
MLX_TRAIN_SCRIPT = REPO_ROOT / "train_gpt_mlx.py"
CUDA_TRAIN_SCRIPT = REPO_ROOT / "train_gpt.py"
ARTIFACT_LIMIT_BYTES = 16_000_000

FINAL_PATTERNS = (
    re.compile(r"legal_ttt_exact val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+)"),
    re.compile(r"final_int6_sliding_window_s64_exact val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+)"),
    re.compile(r"final_int6_sliding_window_exact val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+)"),
    re.compile(r"final_int6_roundtrip_exact val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+)"),
    re.compile(r"final_int8_zlib_roundtrip_exact val_loss:(?P<val_loss>[0-9.]+) val_bpb:(?P<val_bpb>[0-9.]+)"),
)
MLX_ARTIFACT_RE = re.compile(r"serialized_model_int8_zlib:(?P<artifact_bytes>\d+) bytes")
CUDA_TOTAL_RE = re.compile(r"Total submission size int6\+lzma:\s*(?P<total_bytes>\d+) bytes")
CUDA_MODEL_RE = re.compile(r"Serialized model int6\+lzma:\s*(?P<artifact_bytes>\d+) bytes")

RESULT_COLUMNS = [
    "timestamp",
    "run_id",
    "name",
    "preset",
    "status",
    "val_bpb",
    "val_loss",
    "artifact_bytes",
    "code_bytes",
    "total_bytes",
    "git_head",
    "train_script_sha256",
    "iterations",
    "max_wallclock_seconds",
    "num_layers",
    "model_dim",
    "mlp_mult",
    "train_seq_len",
    "train_batch_tokens",
    "log_path",
    "notes",
]

PRESETS: dict[str, dict[str, str]] = {
    "verify_smoke": {
        "ITERATIONS": "4",
        "WARMUP_STEPS": "0",
        "MAX_WALLCLOCK_SECONDS": "15",
        "TRAIN_SEQ_LEN": "512",
        "TRAIN_BATCH_TOKENS": "4096",
        "GRAD_ACCUM_STEPS": "1",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "262144",
        "VAL_TOKENS_LIMIT": "4194304",
    },
    "recordish_verify": {
        "ITERATIONS": "4",
        "WARMUP_STEPS": "0",
        "MAX_WALLCLOCK_SECONDS": "15",
        "TRAIN_SEQ_LEN": "512",
        "TRAIN_BATCH_TOKENS": "4096",
        "GRAD_ACCUM_STEPS": "1",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "262144",
        "VAL_TOKENS_LIMIT": "4194304",
        "EVAL_STRIDE": "64",
        "NUM_LAYERS": "11",
        "MLP_MULT": "3",
        "LEAKY_RELU_SLOPE": "0.5",
        "ROPE_DIMS": "16",
        "LN_SCALE": "1",
        "XSA_LAST_N": "4",
        "BIGRAM_VOCAB_SIZE": "2048",
        "BIGRAM_DIM": "128",
        "SMEARGATE_ENABLED": "1",
        "EMA_ENABLED": "1",
        "EMA_DECAY": "0.997",
        "GPTQ_LITE": "1",
        "MATRIX_LR": "0.025",
        "SCALAR_LR": "0.025",
        "TIED_EMBED_LR": "0.035",
        "MUON_MOMENTUM": "0.99",
        "MUON_MOMENTUM_WARMUP_START": "0.92",
        "MUON_MOMENTUM_WARMUP_STEPS": "500",
        "GRAD_CLIP_NORM": "0.3",
    },
    "baseline_smoke": {
        "ITERATIONS": "200",
        "TRAIN_BATCH_TOKENS": "8192",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "8192",
        "VAL_TOKENS_LIMIT": "8388608",
    },
    "recordish_smoke": {
        "ITERATIONS": "300",
        "TRAIN_BATCH_TOKENS": "16384",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "16384",
        "VAL_TOKENS_LIMIT": "8388608",
        "EVAL_STRIDE": "64",
        "NUM_LAYERS": "11",
        "MLP_MULT": "3",
        "LEAKY_RELU_SLOPE": "0.5",
        "ROPE_DIMS": "16",
        "LN_SCALE": "1",
        "XSA_LAST_N": "4",
        "BIGRAM_VOCAB_SIZE": "2048",
        "BIGRAM_DIM": "128",
        "SMEARGATE_ENABLED": "1",
        "EMA_ENABLED": "1",
        "EMA_DECAY": "0.997",
        "GPTQ_LITE": "1",
        "MATRIX_LR": "0.025",
        "SCALAR_LR": "0.025",
        "TIED_EMBED_LR": "0.035",
        "MUON_MOMENTUM": "0.99",
        "MUON_MOMENTUM_WARMUP_START": "0.92",
        "MUON_MOMENTUM_WARMUP_STEPS": "500",
        "WARMDOWN_ITERS": "150",
        "GRAD_CLIP_NORM": "0.3",
    },
    "recordish_local": {
        "ITERATIONS": "1500",
        "TRAIN_BATCH_TOKENS": "65536",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "65536",
        "VAL_TOKENS_LIMIT": "16777216",
        "EVAL_STRIDE": "64",
        "NUM_LAYERS": "11",
        "MLP_MULT": "3",
        "LEAKY_RELU_SLOPE": "0.5",
        "ROPE_DIMS": "16",
        "LN_SCALE": "1",
        "XSA_LAST_N": "4",
        "BIGRAM_VOCAB_SIZE": "2048",
        "BIGRAM_DIM": "128",
        "SMEARGATE_ENABLED": "1",
        "EMA_ENABLED": "1",
        "EMA_DECAY": "0.997",
        "GPTQ_LITE": "1",
        "MATRIX_LR": "0.025",
        "SCALAR_LR": "0.025",
        "TIED_EMBED_LR": "0.035",
        "MUON_MOMENTUM": "0.99",
        "MUON_MOMENTUM_WARMUP_START": "0.92",
        "MUON_MOMENTUM_WARMUP_STEPS": "1500",
        "WARMDOWN_ITERS": "350",
        "GRAD_CLIP_NORM": "0.3",
        "MLX_EAGER_EVAL": "1",
    },
    "long_context_local": {
        "ITERATIONS": "800",
        "TRAIN_BATCH_TOKENS": "32768",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "32768",
        "VAL_TOKENS_LIMIT": "16777216",
        "EVAL_STRIDE": "64",
        "TRAIN_SEQ_LEN": "2048",
        "NUM_LAYERS": "10",
        "MLP_MULT": "3",
        "LEAKY_RELU_SLOPE": "0.5",
        "ROPE_DIMS": "16",
        "LN_SCALE": "1",
        "XSA_LAST_N": "4",
        "BIGRAM_VOCAB_SIZE": "2048",
        "BIGRAM_DIM": "128",
        "SMEARGATE_ENABLED": "1",
        "EMA_ENABLED": "1",
        "EMA_DECAY": "0.997",
        "GPTQ_LITE": "1",
        "MATRIX_LR": "0.025",
        "SCALAR_LR": "0.025",
        "TIED_EMBED_LR": "0.035",
        "MUON_MOMENTUM": "0.99",
        "MUON_MOMENTUM_WARMUP_START": "0.92",
        "MUON_MOMENTUM_WARMUP_STEPS": "1000",
        "WARMDOWN_ITERS": "300",
        "GRAD_CLIP_NORM": "0.3",
        "MLX_EAGER_EVAL": "1",
    },
}


def resolve_default_python() -> str:
    venv_python = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    if sys.executable:
        return sys.executable
    return shutil.which("python3") or "python3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and log local MLX parameter-golf experiments.")
    parser.add_argument("--target", default="mlx", choices=["mlx", "cuda"])
    parser.add_argument("--preset", default="baseline_smoke", choices=sorted(PRESETS))
    parser.add_argument("--name", help="Short run label. Defaults to preset name.")
    parser.add_argument("--notes", default="", help="Free-form note stored in results.tsv.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override or add environment variables passed to train_gpt_mlx.py.",
    )
    parser.add_argument("--python", default=resolve_default_python(), help="Python interpreter to use.")
    parser.add_argument("--script", help="Training script path. Defaults to train_gpt_mlx.py or train_gpt.py based on target.")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR), help="Directory for logs and results.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved environment and exit.")
    parser.add_argument("--list-presets", action="store_true", help="Print presets and exit.")
    return parser.parse_args()


def parse_overrides(items: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE override, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in override: {item}")
        overrides[key] = value.strip()
    return overrides


def ensure_results_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, delimiter="\t")
        writer.writeheader()


def read_best_bpb(path: Path) -> float | None:
    if not path.exists():
        return None
    best: float | None = None
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            status = row.get("status", "")
            val_bpb_s = row.get("val_bpb", "")
            if status not in {"baseline", "keep"}:
                continue
            try:
                val_bpb = float(val_bpb_s)
            except (TypeError, ValueError):
                continue
            if best is None or val_bpb < best:
                best = val_bpb
    return best


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def print_presets() -> None:
    for name, values in sorted(PRESETS.items()):
        print(f"[{name}]")
        for key, value in sorted(values.items()):
            print(f"  {key}={value}")


def parse_log_metrics(log_path: Path, target: str) -> tuple[float, float, int | None, int | None]:
    val_loss: float | None = None
    val_bpb: float | None = None
    artifact_bytes: int | None = None
    total_bytes: int | None = None
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if target == "cuda":
                total_match = CUDA_TOTAL_RE.search(line)
                if total_match:
                    total_bytes = int(total_match.group("total_bytes"))
                model_match = CUDA_MODEL_RE.search(line)
                if model_match:
                    artifact_bytes = int(model_match.group("artifact_bytes"))
            else:
                artifact_match = MLX_ARTIFACT_RE.search(line)
                if artifact_match:
                    artifact_bytes = int(artifact_match.group("artifact_bytes"))
            for pattern in FINAL_PATTERNS:
                final_match = pattern.search(line)
                if final_match:
                    val_loss = float(final_match.group("val_loss"))
                    val_bpb = float(final_match.group("val_bpb"))
                    break
    if val_loss is None or val_bpb is None:
        raise RuntimeError(f"Failed to parse final metrics from {log_path}")
    return val_loss, val_bpb, artifact_bytes, total_bytes


def resolve_status(best_prior_bpb: float | None, val_bpb: float, total_bytes: int) -> str:
    if total_bytes > ARTIFACT_LIMIT_BYTES:
        return "oversize"
    if best_prior_bpb is None:
        return "baseline"
    return "keep" if val_bpb < best_prior_bpb else "discard"


def main() -> int:
    args = parse_args()
    if args.list_presets:
        print_presets()
        return 0

    preset_env = dict(PRESETS[args.preset])
    override_env = parse_overrides(args.set)
    run_env = {**preset_env, **override_env}
    run_name = args.name or args.preset

    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{run_name}"
    run_env["RUN_ID"] = run_id
    run_env["PYTHONUNBUFFERED"] = "1"

    out_dir = Path(args.out_dir).resolve()
    results_tsv = out_dir / "results.tsv"
    run_dir = out_dir / run_id
    log_path = run_dir / "train.log"
    env_path = run_dir / "env.json"
    train_snapshot = run_dir / "train_gpt_mlx.py"

    ensure_results_file(results_tsv)
    run_dir.mkdir(parents=True, exist_ok=True)

    python_path = Path(args.python)
    if not python_path.exists():
        raise FileNotFoundError(f"Python interpreter not found: {python_path}")
    train_script = Path(args.script) if args.script else (MLX_TRAIN_SCRIPT if args.target == "mlx" else CUDA_TRAIN_SCRIPT)
    if not train_script.exists():
        raise FileNotFoundError(f"Missing training script: {train_script}")

    shutil.copy2(train_script, train_snapshot)
    env_path.write_text(json.dumps(run_env, indent=2, sort_keys=True), encoding="utf-8")

    base_env = os.environ.copy()
    base_env.update(run_env)

    command = [str(python_path), str(train_script)]
    print(f"run_id={run_id}")
    print(f"log_path={log_path}")
    print(f"python={python_path}")
    print(f"target={args.target}")
    print(f"script={train_script}")
    for key, value in sorted(run_env.items()):
        print(f"{key}={value}")
    if args.dry_run:
        return 0

    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=base_env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )

    train_script_bytes = train_script.stat().st_size
    train_script_digest = sha256_file(train_script)
    head = git_head(REPO_ROOT)

    if process.returncode != 0:
        status = "crash"
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_id": run_id,
            "name": run_name,
            "preset": args.preset,
            "status": status,
            "val_bpb": "",
            "val_loss": "",
            "artifact_bytes": "",
            "code_bytes": str(train_script_bytes),
            "total_bytes": "",
            "git_head": head,
            "train_script_sha256": train_script_digest,
            "iterations": run_env.get("ITERATIONS", ""),
            "max_wallclock_seconds": run_env.get("MAX_WALLCLOCK_SECONDS", ""),
            "num_layers": run_env.get("NUM_LAYERS", ""),
            "model_dim": run_env.get("MODEL_DIM", ""),
            "mlp_mult": run_env.get("MLP_MULT", ""),
            "train_seq_len": run_env.get("TRAIN_SEQ_LEN", ""),
            "train_batch_tokens": run_env.get("TRAIN_BATCH_TOKENS", ""),
            "log_path": str(log_path),
            "notes": args.notes,
        }
        with results_tsv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, delimiter="\t")
            writer.writerow(row)
        print(f"status=crash log_path={log_path}")
        return process.returncode

    val_loss, val_bpb, artifact_bytes, logged_total_bytes = parse_log_metrics(log_path, args.target)
    total_bytes = logged_total_bytes if logged_total_bytes is not None else (artifact_bytes or 0) + train_script_bytes
    best_prior_bpb = read_best_bpb(results_tsv)
    status = resolve_status(best_prior_bpb, val_bpb, total_bytes)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "name": run_name,
        "preset": args.preset,
        "status": status,
        "val_bpb": f"{val_bpb:.8f}",
        "val_loss": f"{val_loss:.8f}",
        "artifact_bytes": "" if artifact_bytes is None else str(artifact_bytes),
        "code_bytes": str(train_script_bytes),
        "total_bytes": str(total_bytes),
        "git_head": head,
        "train_script_sha256": train_script_digest,
        "iterations": run_env.get("ITERATIONS", ""),
        "max_wallclock_seconds": run_env.get("MAX_WALLCLOCK_SECONDS", ""),
        "num_layers": run_env.get("NUM_LAYERS", ""),
        "model_dim": run_env.get("MODEL_DIM", ""),
        "mlp_mult": run_env.get("MLP_MULT", ""),
        "train_seq_len": run_env.get("TRAIN_SEQ_LEN", ""),
        "train_batch_tokens": run_env.get("TRAIN_BATCH_TOKENS", ""),
        "log_path": str(log_path),
        "notes": args.notes,
    }
    with results_tsv.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, delimiter="\t")
        writer.writerow(row)

    print(f"status={status}")
    print(f"val_loss={val_loss:.8f}")
    print(f"val_bpb={val_bpb:.8f}")
    print(f"artifact_bytes={artifact_bytes}")
    print(f"code_bytes={train_script_bytes}")
    print(f"total_bytes={total_bytes}")
    print(f"results_tsv={results_tsv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
