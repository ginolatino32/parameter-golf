#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS_ROOT = REPO_ROOT / "records" / "track_10min_16mb"
SCRATCH_ROOT = REPO_ROOT / "scratch" / "cuda_candidates"
DEFAULT_SOURCE = "2026-03-23_LeakyReLU_LegalTTT_ParallelMuon"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap a CUDA screening candidate from a public record folder.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Source record folder name under records/track_10min_16mb.")
    parser.add_argument("--name", help="Destination candidate name. Defaults to <date>-<source>-screen.")
    parser.add_argument("--list", action="store_true", help="List available source record folders and exit.")
    return parser.parse_args()


def list_sources() -> list[str]:
    if not RECORDS_ROOT.exists():
        return []
    return sorted(path.name for path in RECORDS_ROOT.iterdir() if path.is_dir())


def build_candidate_name(source: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d")
    return f"{stamp}-{source}-screen"


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def repo_rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def main() -> int:
    args = parse_args()
    if args.list:
        for name in list_sources():
            print(name)
        return 0

    source_dir = RECORDS_ROOT / args.source
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Missing source record directory: {source_dir}")

    candidate_name = args.name or build_candidate_name(args.source)
    candidate_dir = SCRATCH_ROOT / candidate_name
    candidate_dir.mkdir(parents=True, exist_ok=True)

    source_train = source_dir / "train_gpt.py"
    if not source_train.is_file():
        raise FileNotFoundError(f"Missing source train script: {source_train}")

    shutil.copy2(source_train, candidate_dir / "train_gpt.py")

    metadata = {
        "source_record": args.source,
        "source_dir": repo_rel(source_dir),
        "candidate_dir": repo_rel(candidate_dir),
        "recommended_screen_command": (
            "python tools/mlx_autoresearch.py "
            f"--target cuda --script {repo_rel(candidate_dir / 'train_gpt.py')} "
            "--preset recordish_local "
            "--set MAX_WALLCLOCK_SECONDS=300 "
            "--set ITERATIONS=999999 "
            "--set EVAL_STRIDE=64"
        ),
        "recommended_confirm_command": (
            "python tools/mlx_autoresearch.py "
            f"--target cuda --script {repo_rel(candidate_dir / 'train_gpt.py')} "
            "--preset recordish_local "
            "--set MAX_WALLCLOCK_SECONDS=600 "
            "--set ITERATIONS=999999 "
            "--set EVAL_STRIDE=64"
        ),
    }
    write_json(candidate_dir / "candidate.json", metadata)

    readme = f"""# CUDA Candidate Sandbox

Source record: `{args.source}`

This folder is a scratch space for CUDA screening runs. Edit only this local `train_gpt.py`, not the source record.

## Suggested screen run

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/mlx_autoresearch.py \\
  --target cuda \\
  --script {repo_rel(candidate_dir / 'train_gpt.py')} \\
  --preset recordish_local \\
  --set MAX_WALLCLOCK_SECONDS=300 \\
  --set ITERATIONS=999999 \\
  --set EVAL_STRIDE=64
```

## Suggested confirm run

```bash
cd "$(git rev-parse --show-toplevel)"
python tools/mlx_autoresearch.py \\
  --target cuda \\
  --script {repo_rel(candidate_dir / 'train_gpt.py')} \\
  --preset recordish_local \\
  --set MAX_WALLCLOCK_SECONDS=600 \\
  --set ITERATIONS=999999 \\
  --set EVAL_STRIDE=64
```

## Promotion rule

1. Screen at 300s.
2. Keep only clear improvements on the parsed final metric.
3. Confirm at 600s.
4. Only then package into a fresh `/records/.../` submission folder.
"""
    (candidate_dir / "README.md").write_text(readme, encoding="utf-8")

    print(candidate_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
