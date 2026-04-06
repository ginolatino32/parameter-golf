#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "mlx_autoresearch.py"


def resolve_default_python() -> str:
    venv_python = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    if sys.executable:
        return sys.executable
    return shutil.which("python3") or "python3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a batch of CUDA screening experiments from a JSON manifest.")
    parser.add_argument("manifest", help="Path to batch JSON manifest")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument("--only", nargs="*", default=None, help="Only run named experiments")
    parser.add_argument(
        "--python",
        default=resolve_default_python(),
        help="Python interpreter used to invoke mlx_autoresearch.py",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_candidate_script(manifest_path: Path, manifest: dict) -> str:
    candidate_script = Path(manifest["candidate_script"])
    if not candidate_script.is_absolute():
        candidate_script = (manifest_path.parent / candidate_script).resolve()
    return str(candidate_script)


def build_command(python: str, manifest_path: Path, manifest: dict, exp: dict) -> list[str]:
    command = [
        python,
        str(RUNNER),
        "--target",
        manifest.get("target", "cuda"),
        "--script",
        resolve_candidate_script(manifest_path, manifest),
        "--preset",
        manifest.get("preset", "recordish_local"),
        "--name",
        exp["name"],
    ]
    notes = exp.get("notes")
    if notes:
        command.extend(["--notes", notes])
    for key, value in exp.get("set", {}).items():
        command.extend(["--set", f"{key}={value}"])
    return command


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    experiments = manifest.get("experiments", [])
    if args.only:
        wanted = set(args.only)
        experiments = [exp for exp in experiments if exp["name"] in wanted]

    if not experiments:
        print("No experiments selected.", file=sys.stderr)
        return 1

    for exp in experiments:
        command = build_command(args.python, manifest_path, manifest, exp)
        print(" ".join(command))
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=str(REPO_ROOT))
        if result.returncode != 0:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
