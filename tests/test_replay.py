"""Offline replay fixtures. No dataset loading or optimizer steps."""

import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from divroute_fl.compression import compress_delta, reconstruct_delta
from divroute_fl.config import Config
from divroute_fl.replay import ReferenceRound, load_reference_fixture
from divroute_fl.server import FLServer
from scripts import run_femnist_replay as runner


ROOT = Path(__file__).resolve().parents[1]


class ReplayTests(unittest.TestCase):
    def test_runner_verifies_manifest_and_completed_log(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                seed=42, rounds=1, mode="reference", dataset_revision="a" * 40,
                output=Path(directory), reference_dir=None, resume=False, stop_after_round=None,
            )
            with patch.object(runner, "_environment", return_value={"device": "fixture"}):
                config, replay, path, manifest = runner._prepare(args)
                self.assertFalse(path.exists())

                def record_fixture(config, *, replay):
                    clients = [
                        {"client_id": cid, "upload_bytes": 8}
                        for cid in range(config.clients_per_round)
                    ]
                    log = {
                        "metadata": {
                            "replay_identity": replay.identity, "initial_model_sha256": "b" * 64,
                        },
                        "history": [{
                            "round": 0, "delta_numel": 4, "clients": clients,
                            "total_upload_bytes": 8 * len(clients),
                            "allocation": {
                                "client_ids": list(range(len(clients))), "counts": [1] * len(clients),
                            },
                        }],
                    }
                    Path(config.log_path).write_text(json.dumps(log))
                    checkpoint_dir = Path(config.checkpoint_dir) / "journal_femnist_seed42"
                    checkpoint_dir.mkdir(parents=True)
                    (checkpoint_dir / "latest.pt").write_bytes(b"checkpoint fixture")

                with patch.object(runner, "run", side_effect=record_fixture) as run:
                    runner._execute(config, replay, path, manifest)
                    runner._execute(config, replay, path, manifest)
                    run.assert_called_once()
                args.mode, args.reference_dir = "flat", path
                _, control, control_path, _ = runner._prepare(args)
                self.assertNotEqual(control_path, path)
                self.assertEqual(control.schedule[0].upload_bytes, 8 * config.clients_per_round)
                (path / "run.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    runner._prepare(args)

    def test_archived_reference_budgets(self):
        manifest = json.loads((ROOT / "results/completed_batch_manifest.json").read_bytes())
        references = [
            entry for entry in manifest
            if entry["dataset"] == "femnist" and entry["variant"] == "pure"
        ]
        self.assertEqual(len(references), 2)
        rng_state = random.getstate()
        for entry in references:
            schedule = load_reference_fixture(
                ROOT / entry["file"], sha256=entry["sha256"], rounds=150, clients_per_round=15
            )
            for reference in schedule:
                selected = list(reference.client_ids)
                options = dict(model_numel=reference.model_numel, seed=entry["seed"])
                flat = reference.allocate("flat", selected, **options)
                shuffled = reference.allocate("random", selected, **options)
                for allocation in (flat, shuffled):
                    self.assertEqual(list(allocation), selected)
                    self.assertEqual(sum(allocation.values()) * 8, reference.upload_bytes)
                self.assertLessEqual(max(flat.values()) - min(flat.values()), 1)
                self.assertCountEqual(shuffled.values(), reference.counts)
                self.assertEqual(shuffled, reference.allocate("random", selected, **options))
            with self.assertRaisesRegex(ValueError, "participant order"):
                reference.allocate("flat", selected[::-1], **options)
        self.assertEqual(random.getstate(), rng_state)

    def test_bad_reference_rejected(self):
        fixture = {
            "history": [{
                "round": 0, "delta_numel": 4, "total_upload_bytes": 24,
                "clients": [{"client_id": 1, "upload_bytes": 8}],
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            data = json.dumps(fixture).encode()
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_reference_fixture(path, sha256="0" * 64, rounds=1, clients_per_round=1)
            with self.assertRaisesRegex(ValueError, "upload total"):
                load_reference_fixture(
                    path, sha256=hashlib.sha256(data).hexdigest(), rounds=1, clients_per_round=1
                )

    def test_exact_count_through_server_and_error_feedback(self):
        reference = ReferenceRound(0, 6, (0, 1), (1, 4))
        for mode in ("flat", "random"):
            counts = reference.allocate(mode, [0, 1], model_numel=6, seed=42)
            model = nn.Linear(6, 1, bias=False)
            with torch.no_grad():
                model.weight.zero_()
            config = Config(
                num_clients=2, include_tier3_in_aggregation=True, use_error_feedback=True,
                use_divergence_weighting=False, use_server_momentum=False, gamma=1.0,
            )
            server = FLServer(model, config, torch.device("cpu"))
            update = torch.arange(1.0, 7.0)
            results = [
                {
                    "client_id": cid, "tier": 3, "num_samples": 1,
                    "retained_count": count, "state_dict": {"weight": update.view(1, 6)},
                }
                for cid, count in counts.items()
            ]
            residuals = {cid: torch.ones_like(update) for cid in counts}
            server.aggregate(results, residuals)
            self.assertEqual(sum(row["upload_bytes"] for row in results), reference.upload_bytes)
            effective = update + config.error_feedback_momentum
            for row in results:
                count = row["retained_count"]
                self.assertEqual(row["upload_bytes"], 8 * count)
                expected = effective.clone()
                expected[-count:] = 0
                torch.testing.assert_close(residuals[row["client_id"]], expected)
            config.use_fp16_upload = True
            with self.assertRaisesRegex(ValueError, "Unsupported aggregation"):
                server.aggregate(results, residuals)

    def test_exact_count_bypasses_ratio_rounding(self):
        delta = torch.arange(1.0, 7.0)
        for count in (0, 6, True, 2.0):
            with self.assertRaises(ValueError):
                compress_delta(delta, 0.5, retained_count=count)
        exact = compress_delta(delta, 0.01, retained_count=3)
        self.assertEqual(exact["bytes_transmitted"], 24)
        torch.testing.assert_close(
            reconstruct_delta(exact), reconstruct_delta(compress_delta(delta, 0.5))
        )
        self.assertEqual(compress_delta(delta, 0.01)["bytes_transmitted"], 8)
