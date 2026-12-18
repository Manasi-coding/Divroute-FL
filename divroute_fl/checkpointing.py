import hashlib
import json
import os
import random

import numpy as np
import torch


_SCHEMA_VERSION = 1


def _checkpoint_config_digest(config, *, protocol_identity=None):
    operational = {"checkpoint_dir", "fresh", "resume", "log_path", "skip_plot_prompt"}
    settings = {key: value for key, value in vars(config).items() if key not in operational}
    if protocol_identity is not None:
        settings["protocol_identity"] = protocol_identity
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_checkpoint(checkpoint, config, method_name, config_digest):
    version = checkpoint.get("schema_version")
    if version is not None:
        if version != _SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint schema: {version}")
        if checkpoint["num_rounds"] != config.num_rounds:
            raise ValueError("Incompatible checkpoint: planned round horizon changed.")
        if checkpoint["config_digest"] != config_digest:
            raise ValueError("Incompatible checkpoint: resolved config changed.")

    expected = {
        "method_name": method_name,
        "dataset_name": config.dataset_name,
        "model_name": config.model_name,
        "seed": config.seed,
    }
    for field, value in expected.items():
        _check_match(field, checkpoint[field], value)

    saved_config = checkpoint["config"]
    for field in ("num_clients", "clients_per_round", "local_lr", "alpha"):
        _check_match(field, getattr(saved_config, field, None), getattr(config, field, None))


def _check_match(field, saved, expected):
    if saved != expected:
        raise ValueError(
            f"Incompatible checkpoint: {field} mismatch. "
            f"Checkpoint={saved}, Expected={expected}"
        )


def _restore_checkpoint(
    config, device, latest_load_path, method_name, server, clients, logger, config_digest,
    *, require_versioned=False,
):
    checkpoint = torch.load(latest_load_path, map_location=device, weights_only=False)
    _validate_checkpoint(checkpoint, config, method_name, config_digest)

    versioned = checkpoint.get("schema_version") is not None
    legacy_resume = not versioned or checkpoint.get("legacy_resume", False)
    if require_versioned and legacy_resume:
        raise ValueError("Prospective runs require a checkpoint with complete routing state.")
    if legacy_resume:
        print("[resume] Warning: run history includes an incomplete legacy checkpoint.")

    state = checkpoint["main_loop_state"]
    routing_state = state["routing_state"] if versioned else None
    _restore_rng_state(checkpoint["rng_state"], strict=versioned)
    _restore_training_state(checkpoint, config, server, clients)

    logger.history = checkpoint["logger_history"]
    logger._flush()

    start_round = checkpoint["round_num"] + 1
    print(f"[checkpoint] Loaded {latest_load_path}. Resuming round {start_round}/{config.num_rounds}")
    return (
        start_round,
        state["ema_scores"],
        state.get("_pg_last_round", {}),
        state["error_buffers"],
        state.get("error_buffer_tiers", {}),
        state["_baseline_bpr"],
        state["cumulative_divroute_download"],
        state["cumulative_baseline_download"],
        state["cumulative_upload"],
        state["cumulative_baseline_upload"],
        state.get("_previous_global_delta"),
        state.get("_tau_score_history", []),
        routing_state,
        legacy_resume,
    )


def _restore_training_state(checkpoint, config, server, clients):
    saved_config = checkpoint["config"]
    for field in ("tau_low", "tau_high", "k_ratio_tier1", "k_ratio_tier2"):
        setattr(config, field, getattr(saved_config, field))

    server.global_model.load_state_dict(checkpoint["global_model_state_dict"])
    state = checkpoint["server_state"]
    server.selection_weights = state["selection_weights"]
    server.global_delta = state["global_delta"]
    server._rng.bit_generator.state = state["_rng_state"]
    server._momentum_buf = state["_momentum_buf"]

    norms = checkpoint["client_states"]["irw_norms"]
    for client in clients:
        if client.client_id in norms:
            client._irw_norms = norms[client.client_id]


def _restore_rng_state(state, *, strict):
    for key, setter in (
        ("python", random.setstate),
        ("numpy", np.random.set_state),
        ("torch_cpu", _restore_cpu_rng),
        ("torch_cuda", _restore_cuda_rng),
    ):
        try:
            if key == "torch_cuda":
                setter(state.get(key, []), strict)
            else:
                setter(state[key])
        except Exception as exc:
            if strict:
                raise
            print(f"[resume] Warning: could not restore {key} RNG ({exc})")


def _restore_cpu_rng(state):
    torch.set_rng_state(_cpu_rng_tensor(state))


def _restore_cuda_rng(states, strict):
    device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if strict and len(states) != device_count:
        raise ValueError("Incompatible checkpoint: CUDA RNG device count changed.")
    if device_count and states:
        torch.cuda.set_rng_state_all([_cpu_rng_tensor(state) for state in states])


def _cpu_rng_tensor(state):
    # Checkpoint tensors load on the training device; RNG setters need CPU bytes.
    return torch.as_tensor(state, dtype=torch.uint8, device="cpu")


def _save_checkpoint(
    config,
    server,
    clients,
    logger,
    rnd,
    method_name,
    save_checkpoint_dir,
    latest_save_path,
    main_loop_state,
    config_digest,
    legacy_resume,
):
    os.makedirs(save_checkpoint_dir, exist_ok=True)
    completed_round = rnd + 1

    client_irw_norms = {client.client_id: client._irw_norms for client in clients}

    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }

    checkpoint = {
        "schema_version": _SCHEMA_VERSION,
        "config_digest": config_digest,
        "legacy_resume": legacy_resume,
        "round_num": rnd,
        "num_rounds": config.num_rounds,
        "seed": config.seed,
        "config": config,
        "method_name": method_name,
        "dataset_name": config.dataset_name,
        "model_name": config.model_name,
        "global_model_state_dict": {
            k: v.cpu() for k, v in server.global_model.state_dict().items()
        },
        "server_state": {
            "selection_weights": server.selection_weights.copy(),
            "global_delta": server.global_delta.cpu()
            if server.global_delta is not None
            else None,
            "_rng_state": server._rng.bit_generator.state,
            "_momentum_buf": server._momentum_buf.cpu()
            if server._momentum_buf is not None
            else None,
        },
        "client_states": {
            "irw_norms": client_irw_norms,
        },
        "main_loop_state": main_loop_state,
        "logger_history": logger.history.copy(),
        "rng_state": rng_state,
    }

    tmp_path = latest_save_path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, latest_save_path)
    print(f"[checkpoint] Saved checkpoint Round {completed_round}")

    if completed_round % 50 == 0:
        milestone_path = os.path.join(
            save_checkpoint_dir, f"round_{completed_round:03d}.pt"
        )
        torch.save(checkpoint, milestone_path)
