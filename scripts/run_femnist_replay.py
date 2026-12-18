"""Prepare or execute one prospective FEMNIST replay run."""

import argparse
import hashlib
import json
import platform
import re
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from divroute_fl.config import get_femnist_divroute_config
from divroute_fl.logger import write_json_atomic
from divroute_fl.main import run
from divroute_fl.replay import ReplayRun, prospective_schedule


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read_json(path):
    return json.loads(path.read_bytes())


def _environment():
    packages = {}
    for name in ("torch", "torchvision", "numpy", "datasets", "pyarrow", "pillow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _base_manifest(config, revision):
    files = sorted((ROOT / "divroute_fl").glob("*.py")) + [Path(__file__).resolve()]
    return {
        "protocol": "femnist-reference-replay-v1",
        "dataset_revision": revision,
        "config": asdict(config),
        "environment": _environment(),
        "source": {path.relative_to(ROOT).as_posix(): _file_hash(path) for path in files},
    }


def _read_complete(directory, config, manifest):
    marker = _read_json(directory / "complete.json")
    data = (directory / "run.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if marker["log_sha256"] != digest:
        raise ValueError("Completed log checksum mismatch")
    log = json.loads(data)
    if log["metadata"]["replay_identity"] != _identity(manifest):
        raise ValueError("Completed log belongs to a different run")
    schedule = prospective_schedule(log["history"], config.num_rounds, config.clients_per_round)
    initial = log["metadata"]["initial_model_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", initial):
        raise ValueError("Invalid initial model checksum")
    return schedule, digest, initial


def _reference(directory, base, config):
    manifest = _read_json(directory / "manifest.json")
    if manifest != {"base": base, "mode": "reference", "reference_sha256": None}:
        raise ValueError("Reference run has a different protocol, config or environment.")
    return _read_complete(directory, config, manifest)


def _prepare(args):
    config = get_femnist_divroute_config(
        seed=args.seed, num_rounds=args.rounds, run_label="journal",
        skip_plot_prompt=True, gamma=1.0, use_layerwise_topk=False,
        use_divergence_weighting=False, k_ratio_tier1=0.20 * 0.1, k_ratio_tier2=0.05 * 0.1,
    )
    base = _base_manifest(config, args.dataset_revision)
    schedule, reference_sha, initial = (), None, None
    if args.reference_dir:
        schedule, reference_sha, initial = _reference(args.reference_dir, base, config)
    manifest = {"base": base, "mode": args.mode, "reference_sha256": reference_sha}
    identity = _identity(manifest)
    directory = args.output / f"{args.mode}-s{args.seed}-{identity[:16]}"
    config.log_path = str(directory / "run.json")
    config.checkpoint_dir = str(directory / "checkpoints")
    config.resume, config.fresh = args.resume, not args.resume
    replay = ReplayRun(
        args.mode, identity, args.dataset_revision, schedule, args.stop_after_round, initial
    )
    return config, replay, directory, manifest


def _execute(config, replay, directory, manifest):
    checkpoint = (
        Path(config.checkpoint_dir) / f"{config.run_label}_femnist_seed{config.seed}" / "latest.pt"
    )
    if config.resume or (directory / "complete.json").exists():
        if _read_json(directory / "manifest.json") != manifest:
            raise ValueError("Run manifest mismatch")
    if (directory / "complete.json").exists():
        _read_complete(directory, config, manifest)
        if _file_hash(checkpoint) != _read_json(directory / "complete.json")["checkpoint_sha256"]:
            raise ValueError("Completed checkpoint checksum mismatch")
        print(f"Verified completed run: {directory}")
        return
    if config.resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing resume checkpoint: {checkpoint}")
    else:
        directory.mkdir(parents=True)
        write_json_atomic(directory / "manifest.json", manifest)

    run(config, replay=replay)
    log_path = directory / "run.json"
    history = _read_json(log_path)["history"]
    if len(history) == config.num_rounds:
        prospective_schedule(history, config.num_rounds, config.clients_per_round)
        write_json_atomic(directory / "complete.json", {
            "log_sha256": _file_hash(log_path),
            "checkpoint_sha256": _file_hash(checkpoint),
        })
    else:
        print(f"Stopped after round {len(history)}. Keep this run directory for resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reference", "flat", "random"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--stop-after-round", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Run on a CUDA GPU. Default is dry-run.")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.dataset_revision):
        parser.error("--dataset-revision must be a full Hugging Face commit hash")
    if args.rounds < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use a positive round horizon and an unsigned 32-bit seed")
    if (args.mode == "reference") == bool(args.reference_dir):
        parser.error("Flat and random modes require --reference-dir")
    stop = args.stop_after_round
    if stop is not None and not (0 < stop < args.rounds and stop % 5 == 0):
        parser.error("--stop-after-round must be a checkpoint round before the horizon")
    if args.execute and not torch.cuda.is_available():
        parser.error("Execution requires a Kaggle session with CUDA available")

    config, replay, directory, manifest = _prepare(args)
    print(f"{'Executing' if args.execute else 'Dry-run'}: {directory}", flush=True)
    if args.execute:
        _execute(config, replay, directory, manifest)


if __name__ == "__main__":
    main()
