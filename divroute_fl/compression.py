import torch


def compress_layerwise_independent(
    delta_flat: torch.Tensor, layer_slices: list, k_ratio: float, use_fp16: bool = False
) -> dict:
    """
    Selects k = max(1, int(numel * k_ratio)) elements independently for every layer
    using magnitude-based Top-k.
    """
    numel = delta_flat.numel()

    if k_ratio >= 1.0:
        values = delta_flat.clone()
        if use_fp16:
            values = values.half()
        return {
            "indices": None,
            "values": values,
            "bytes_transmitted": numel * 2 if use_fp16 else numel * 4,
            "total_params": numel,
        }

    all_indices = []
    all_values = []

    for name, offset, size in layer_slices:
        k = max(1, int(size * k_ratio))
        k = min(k, size)  # cap at layer size
        if k == 0:
            continue

        layer_chunk = delta_flat[offset : offset + size]
        if k >= size:
            all_indices.append(
                torch.arange(
                    offset, offset + size, dtype=torch.int32, device=delta_flat.device
                )
            )
            all_values.append(layer_chunk)
        else:
            _, local_idx = torch.topk(layer_chunk.abs(), k)
            all_indices.append(local_idx.to(torch.int32) + offset)
            all_values.append(layer_chunk[local_idx.long()])

    if not all_indices:
        values = delta_flat.clone()
        if use_fp16:
            values = values.half()
        return {
            "indices": None,
            "values": values,
            "bytes_transmitted": numel * 2 if use_fp16 else numel * 4,
            "total_params": numel,
        }

    indices = torch.cat(all_indices)
    values = torch.cat(all_values)

    if use_fp16:
        values = values.half()

    return {
        "indices": indices,
        "values": values,
        "bytes_transmitted": len(indices) * 6 if use_fp16 else len(indices) * 8,
        "total_params": numel,
    }


def compress_delta(
    delta: torch.Tensor,
    k_ratio: float,
    use_fp16: bool = False,
    *,
    retained_count: int | None = None,
) -> dict:
    """Encode global Top-k with int32 indices and FP32 or FP16 values."""
    numel = delta.numel()
    if retained_count is None:
        k = max(1, int(k_ratio * numel))
    else:
        if type(retained_count) is not int or not 1 <= retained_count < numel:
            raise ValueError("Retained count must be an integer in [1, numel).")
        if use_fp16 or delta.dtype != torch.float32:
            raise ValueError("Exact retained counts require sparse FP32 uploads.")
        k = retained_count

    if k >= numel:
        # Full model — send as plain float32, no index overhead
        values = delta.clone()
        if use_fp16:
            values = values.half()
        return {
            "indices": None,
            "values": values,
            "bytes_transmitted": numel * (2 if use_fp16 else 4),
            "total_params": numel,
        }

    _, indices = torch.topk(delta.abs(), k)
    indices = indices.to(torch.int32)
    values = delta[indices.long()]
    if use_fp16:
        values = values.half()

    return {
        "indices": indices,
        "values": values,
        "bytes_transmitted": k * (6 if use_fp16 else 8),
        "total_params": numel,
    }


def reconstruct_delta(payload: dict) -> torch.Tensor:
    if payload["values"] is None:
        return torch.zeros(payload["total_params"])

    values = payload["values"].float()

    if payload["indices"] is None:
        # Full-model payload (k=1.0) — values IS the full delta, no scatter needed
        return values
    device = values.device  # infer device from payload — no CPU/GPU mismatch
    delta = torch.zeros(payload["total_params"], device=device)
    delta[payload["indices"].long()] = values
    return delta


def apply_tiered_compression(
    delta: torch.Tensor,
    tier: int,
    config,
    error_buffers: dict = None,
    client_id: int = None,
    layer_slices: list = None,
    error_buffer_tiers: dict = None,
    k_ratio_override: float = None,
    *,
    retained_count: int | None = None,
) -> dict:
    """Compress an update and carry its reconstruction error when enabled."""
    excluded = tier == 3 and not getattr(config, "include_tier3_in_aggregation", False)
    layerwise = getattr(config, "use_layerwise_topk", False)
    tier_aware = getattr(config, "error_feedback_tier_aware", False)
    if retained_count is not None and (
        excluded or k_ratio_override is not None or layerwise or tier_aware
    ):
        raise ValueError("Exact retained counts require global Top-k and plain error feedback.")
    if excluded:
        if error_buffers is not None and client_id is not None:
            error_buffers[client_id] = torch.zeros_like(delta)
        return {
            "indices": None,
            "values": None,
            "bytes_transmitted": 0,
            "total_params": delta.numel(),
        }

    k1 = getattr(config, "active_k_ratio_tier1", config.k_ratio_tier1)
    k2 = getattr(config, "active_k_ratio_tier2", config.k_ratio_tier2)
    k_ratio = k1 if tier == 1 else k2
    if k_ratio_override is not None:
        k_ratio = k_ratio_override

    feedback = config.use_error_feedback and error_buffers is not None and client_id is not None
    effective_delta = delta
    if feedback:
        previous_tier = error_buffer_tiers.get(client_id) if error_buffer_tiers is not None else None
        buffer = error_buffers.get(client_id)
        if buffer is None or (tier_aware and previous_tier not in (None, tier)):
            buffer = torch.zeros_like(delta)
        effective_delta = delta + getattr(config, "error_feedback_momentum", 0.9) * buffer

    use_fp16 = getattr(config, "use_fp16_upload", False)
    if layerwise and layer_slices is not None:
        payload = compress_layerwise_independent(effective_delta, layer_slices, k_ratio, use_fp16)
    else:
        payload = compress_delta(effective_delta, k_ratio, use_fp16, retained_count=retained_count)

    if feedback:
        error_buffers[client_id] = effective_delta - reconstruct_delta(payload)
        if tier_aware and error_buffer_tiers is not None:
            error_buffer_tiers[client_id] = tier
    return payload


def get_adaptive_k_ratios(config, rnd: int) -> tuple:
    """Shrink k_ratios linearly over training, optionally applying an early warm-up."""
    # Determine base k_ratios for this round
    if getattr(config, "use_k_warmup", False) and rnd < getattr(
        config, "k_warmup_rounds", 30
    ):
        base_k1 = config.k_warmup_tier1
        base_k2 = config.k_warmup_tier2
    else:
        base_k1 = config.k_ratio_tier1
        base_k2 = config.k_ratio_tier2

    if not config.use_adaptive_k:
        return base_k1, base_k2

    decay = 1.0 - 0.5 * (rnd / max(config.num_rounds - 1, 1))
    return (
        max(0.05, base_k1 * decay),
        max(0.01, base_k2 * decay),
    )
