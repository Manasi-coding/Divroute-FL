"""Validate a completed FEMNIST seed block directly from its evidence ZIP."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from divroute_fl.replay import prospective_schedule


def read_arm(archive, mode, seed):
    matches = [
        PurePosixPath(name).parent
        for name in archive.namelist()
        if PurePosixPath(name).name == "manifest.json"
        and PurePosixPath(name).parent.name.startswith(f"{mode}-s{seed}-")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {mode} manifest for seed {seed}")
    directory, = matches
    manifest = json.loads(archive.read(str(directory / "manifest.json")))
    marker = json.loads(archive.read(str(directory / "complete.json")))
    data = archive.read(str(directory / "run.json"))
    digest = hashlib.sha256(data).hexdigest()
    if digest != marker["log_sha256"]:
        raise ValueError(f"{mode}: log checksum mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", marker["checkpoint_sha256"]):
        raise ValueError(f"{mode}: invalid recorded checkpoint checksum")

    base = manifest["base"]
    config = base["config"]
    if (
        manifest["mode"] != mode or base["protocol"] != "femnist-reference-replay-v1"
        or config["seed"] != seed or config["dataset_name"] != "femnist"
        or config["num_rounds"] != 150 or config["clients_per_round"] != 15
        or base["dataset_revision"] != "df739a2b09df2b5cc1ec93107659b9a9a8566487"
    ):
        raise ValueError(f"{mode}: manifest does not match the FEMNIST protocol")

    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    log = json.loads(data)
    metadata = log["metadata"]
    if directory.name != f"{mode}-s{seed}-{identity[:16]}" or metadata["replay_identity"] != identity:
        raise ValueError(f"{mode}: run identity mismatch")
    initial = metadata["initial_model_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", initial):
        raise ValueError(f"{mode}: invalid initial model checksum")
    history = log["history"]
    schedule = prospective_schedule(history, 150, 15)
    accuracy = [row["test_accuracy"] for row in history]
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in accuracy):
        raise ValueError(f"{mode}: invalid test accuracy")
    return manifest, digest, initial, schedule, math.fsum(accuracy[-20:]) * 5


def validate(path, seed):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError("Archive contains duplicate or corrupt entries")
        reference, digest, initial, schedule, score = read_arm(archive, "reference", seed)
        if reference["reference_sha256"] is not None:
            raise ValueError("Reference unexpectedly depends on another run")
        scores = {"reference": score}
        for mode in ("flat", "random"):
            manifest, _, control_initial, control, score = read_arm(archive, mode, seed)
            if (
                manifest["base"] != reference["base"]
                or manifest["reference_sha256"] != digest or control_initial != initial
            ):
                raise ValueError(f"{mode}: reference dependency mismatch")
            for original, replayed in zip(schedule, control):
                expected = original.allocate(
                    mode, list(replayed.client_ids), model_numel=replayed.model_numel, seed=seed,
                )
                if tuple(expected.values()) != replayed.counts:
                    raise ValueError(f"{mode}: allocation mismatch at round {original.index + 1}")
            scores[mode] = score
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    scores = validate(args.archive, args.seed)
    print(f"PASS seed {args.seed}: three complete logs and exact round allocations verified")
    if args.seed != 3402:
        print(json.dumps(scores, sort_keys=True))


if __name__ == "__main__":
    main()
