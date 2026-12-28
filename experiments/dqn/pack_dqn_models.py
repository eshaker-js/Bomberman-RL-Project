"""Pack the ten final DQN models into one zip for a GitHub release.

Run from the repository root. It only reads the run folders:

    python experiments/dqn/pack_dqn_models.py --runs-dir <the unpacked runs folder>

Takes the D22 run of every seed from ``docs/figures/data/dqn/runs.csv``, checks
that its ``model.pt`` has the SHA-256 listed there, and writes
``dqn_final_10seeds.zip``. The zip unpacks into ``runs/`` with the same layout
as the PPO models: ``dqn_final/seed<N>/`` with ``model.pt``, ``config.json``,
``meta.json`` and ``eval_curve.csv``, plus ``SHA256SUMS.txt`` and
``SOURCES.txt``. At the end it prints the text for the release page.
The published config and metadata use portable paths. Checkpoint and
evaluation-curve bytes are preserved.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

INDEX = Path("docs/figures/data/dqn/runs.csv")
FILES = ("model.pt", "config.json", "meta.json", "eval_curve.csv")
RELEASE_TEXT = """\
The ten final DQN models of the project, seeds 0 to 9, about 29M training steps each, trained with the danger map and the safety filter. On the evaluation maps they win 77.5% of the games against 3 rule bots on average (95% CI 71.8 to 83.2).

Download, verification and usage instructions are in [docs/MODELS.md](https://github.com/eshaker-js/Bomberman-RL-Project/blob/main/docs/MODELS.md). Training details are in [docs/DQN.md](https://github.com/eshaker-js/Bomberman-RL-Project/blob/main/docs/DQN.md).

The archive preserves the published checkpoint hashes and uses portable paths in the accompanying config and metadata.

SHA-256

```text
{digest}  {name}
```"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def portable_paths(value):
    """Keep repository-relative provenance without distributing local absolute paths."""
    if isinstance(value, dict):
        return {key: portable_paths(item) for key, item in value.items()
                if key != "absolute_path"}
    if isinstance(value, list):
        return [portable_paths(item) for item in value]
    if not isinstance(value, str):
        return value
    normalized = value.replace("\\", "/")
    parts = normalized.split("/")
    if not re.match(r"^(?:[A-Za-z]:)?/", normalized):
        return normalized if parts[0] == "runs" else value
    if parts[-1] in {"python", "python.exe"}:
        return "python"
    if parts[-2:] == ["rl", "train_dqn.py"]:
        return "rl/train_dqn.py"
    if len(parts) >= 3 and parts[-3] == "runs" and parts[-1] == "model.pt":
        return "/".join(parts[-3:])
    if len(parts) >= 2 and parts[-2] == "runs":
        return "/".join(parts[-2:])
    raise ValueError("Unrecognized absolute path in release metadata")


def payload(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix == ".json":
        cleaned = portable_paths(json.loads(data))
        return (json.dumps(cleaned, indent=2) + "\n").encode("utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("dqn_final_10seeds.zip"))
    args = parser.parse_args()
    if not INDEX.is_file():
        sys.exit("Run this from the repository root (the folder with rl/ and docs/).")
    if args.out.exists():
        sys.exit(f"{args.out} already exists. Delete it or choose another name with --out.")

    with INDEX.open(encoding="utf-8", newline="") as handle:
        final = [row for row in csv.DictReader(handle) if row["phase"] == "d22"]
    final.sort(key=lambda row: int(row["seed"]))
    if [int(row["seed"]) for row in final] != list(range(10)):
        sys.exit(f"{INDEX} must contain one D22 run for each seed 0 through 9.")
    files, sums, sources = [], [], []
    for row in final:
        run = args.runs_dir / row["run"]
        if not (run / "model.pt").is_file():
            run = next((p for p in sorted(args.runs_dir.rglob(row["run"]))
                        if (p / "model.pt").is_file()), None)
        if run is None:
            sys.exit(f"Seed {row['seed']}: no {row['run']} (with model.pt) under {args.runs_dir}.")
        missing = [name for name in FILES if not (run / name).is_file()]
        if missing:
            sys.exit(f"Seed {row['seed']}: {run} has no {', '.join(missing)}.")
        for name in FILES:
            archive_name = f"seed{row['seed']}/{name}"
            data = payload(run / name)
            digest = sha256(data)
            if name == "model.pt" and digest != row["model_sha256"]:
                sys.exit(f"Seed {row['seed']}: {run / name} doesn't have the SHA-256 in {INDEX}.")
            files.append((archive_name, data))
            sums.append(f"{digest}  {archive_name}\n")
        sources.append(f"seed{row['seed']}  runs/{row['run']}\n")

    with zipfile.ZipFile(args.out, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files + [
            ("SHA256SUMS.txt", "".join(sums).encode("utf-8")),
            ("SOURCES.txt", "".join(sources).encode("utf-8")),
        ]:
            entry = zipfile.ZipInfo(f"dqn_final/{name}")
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    print(f"{args.out}: {len(final)} models, {args.out.stat().st_size / 1e6:.0f} MB, "
          f"every model.pt matches {INDEX}\n")
    print("Text for the release page:\n")
    print(RELEASE_TEXT.format(name=args.out.name, digest=sha256(args.out.read_bytes())))


if __name__ == "__main__":
    main()
