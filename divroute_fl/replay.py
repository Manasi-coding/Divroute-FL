import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceRound:
    index: int
    model_numel: int
    client_ids: tuple[int, ...]
    counts: tuple[int, ...]

    @property
    def upload_bytes(self) -> int:
        return 8 * sum(self.counts)

    def allocate(
        self, mode: str, selected: list[int], *, model_numel: int, seed: int
    ) -> dict[int, int]:
        if tuple(selected) != self.client_ids or model_numel != self.model_numel:
            raise ValueError(
                f"Reference participant order or model size mismatch at round {self.index}"
            )

        # Keep allocation draws independent of training RNG.
        rng = random.Random(f"divroute-replay-v1:{mode}:{seed}:{self.index}")
        if mode == "flat":
            base, remainder = divmod(sum(self.counts), len(selected))
            extra = set(rng.sample(selected, remainder))
            return {cid: base + (cid in extra) for cid in selected}
        if mode == "random":
            counts = list(self.counts)
            rng.shuffle(counts)
            return dict(zip(selected, counts))
        raise ValueError(f"Unknown replay allocation: {mode}")


@dataclass(frozen=True)
class ReplayRun:
    mode: str
    identity: str
    dataset_revision: str
    schedule: tuple[ReferenceRound, ...] = ()
    stop_after_round: int | None = None
    initial_model_sha256: str | None = None

    def assign(self, index, selected, results, model_numel, seed):
        if [result["client_id"] for result in results] != selected:
            raise ValueError(f"Client update order changed at round {index}")
        for result in results:
            result["record_sparse_count"] = True
        if self.mode == "reference":
            return
        counts = self.schedule[index].allocate(
            self.mode, selected, model_numel=model_numel, seed=seed
        )
        for result in results:
            result["retained_count"] = counts[result["client_id"]]

    def record(self, index, selected, results, model_numel):
        counts = [result.get("actual_retained_count") for result in results]
        if any(
            type(count) is not int or not 1 <= count < model_numel
            or result["upload_bytes"] != 8 * count
            or (self.mode != "reference" and count != result["retained_count"])
            for count, result in zip(counts, results)
        ):
            raise ValueError(f"Invalid sparse FP32 payload at round {index}")
        total = 8 * sum(counts)
        if self.mode != "reference" and total != self.schedule[index].upload_bytes:
            raise ValueError(f"Replay upload total changed at round {index}")
        return {"client_ids": selected, "counts": counts}


def prospective_schedule(history, rounds, clients_per_round):
    if len(history) != rounds or not rounds:
        raise ValueError("Prospective log has an incomplete horizon")
    schedule = []
    for index, row in enumerate(history):
        reference = _parse_round(index, row, clients_per_round)
        if row.get("allocation") != {
            "client_ids": list(reference.client_ids), "counts": list(reference.counts),
        }:
            raise ValueError(f"Missing or inconsistent allocation record at round {index}")
        schedule.append(reference)
    if any(item.model_numel != schedule[0].model_numel for item in schedule):
        raise ValueError("Reference model size changed within the run")
    return tuple(schedule)


def load_reference_fixture(
    path: str | Path, *, sha256: str, rounds: int, clients_per_round: int
) -> tuple[ReferenceRound, ...]:
    """Load archived sparse FP32 budgets in log order for offline tests."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256.lower():
        raise ValueError("Reference fixture checksum mismatch")
    log = json.loads(data)
    history = log.get("history") if isinstance(log, dict) else None
    if not isinstance(history, list) or rounds < 1 or len(history) != rounds:
        raise ValueError("Reference fixture horizon mismatch")
    if clients_per_round < 1:
        raise ValueError("Reference fixture must contain participants")

    schedule = tuple(
        _parse_round(index, row, clients_per_round) for index, row in enumerate(history)
    )
    if any(reference.model_numel != schedule[0].model_numel for reference in schedule):
        raise ValueError("Reference model size changed within the fixture")
    return schedule


def _parse_round(index, row, clients_per_round):
    if type(row["round"]) is not int or row["round"] != index:
        raise ValueError(f"Reference fixture round index mismatch at round {index}")
    numel = row["delta_numel"]
    if type(numel) is not int or numel < 2:
        raise ValueError(f"Invalid reference model size at round {index}")

    ids = tuple(client["client_id"] for client in row["clients"])
    if (
        len(ids) != clients_per_round
        or any(type(cid) is not int or cid < 0 for cid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(f"Invalid reference participants at round {index}")

    uploads = tuple(client["upload_bytes"] for client in row["clients"])
    if any(type(size) is not int or size % 8 or not 0 < size < 8 * numel for size in uploads):
        raise ValueError(f"Invalid sparse FP32 upload at round {index}")
    reference = ReferenceRound(index, numel, ids, tuple(size // 8 for size in uploads))
    total = row["total_upload_bytes"]
    if type(total) is not int or total != reference.upload_bytes:
        raise ValueError(f"Reference upload total mismatch at round {index}")
    return reference
