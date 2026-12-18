from collections import OrderedDict
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from .mechanism import (
    assign_tier,
    update_selection_weights,
    compute_divergence_weight,
    compute_softmax_weights,
)
from .compression import apply_tiered_compression, reconstruct_delta
import divroute_fl.client as _fl_client  # read DEBUG_BN live at call-time


class FLServer:
    def __init__(self, global_model: nn.Module, config: Config, device: torch.device):
        self.global_model = global_model.to(device)
        self.config = config
        self.device = device
        self.selection_weights = np.ones(config.num_clients, dtype=np.float64)
        self.global_delta: torch.Tensor | None = None
        self._rng = np.random.default_rng(config.seed)
        self._momentum_buf: torch.Tensor | None = None
        self._layer_slices = None

    def _get_layer_slices(self) -> list:
        if self._layer_slices is not None:
            return self._layer_slices
        param_names = {n for n, _ in self.global_model.named_parameters()}
        slices = []
        offset = 0
        for k, v in self.global_model.state_dict().items():
            if k in param_names:
                numel = v.numel()
                slices.append((k, offset, numel))
                offset += numel
        self._layer_slices = slices
        return slices

    def select_clients(self, all_ids: List[int]) -> List[int]:
        weights = self.selection_weights[all_ids].copy()
        prob = weights / weights.sum()
        return self._rng.choice(
            all_ids, size=self.config.clients_per_round, replace=False, p=prob
        ).tolist()

    _DEBUG_ROUNDS = frozenset({1, 20, 40, 60, 80, 100})

    def _aggregation_weights(self, agg_clients, client_results):
        total_samples = sum(r["num_samples"] for r in agg_clients)

        use_softmax = (
            self.config.use_divergence_weighting
            and self.config.divergence_weight_mode == "softmax"
            and all(r.get("divergence_score") is not None for r in agg_clients)
        )

        if use_softmax:
            d_scores = [r["divergence_score"] for r in agg_clients]
            div_weights = compute_softmax_weights(d_scores)
            weights = [
                dw * (r["num_samples"] / total_samples)
                for dw, r in zip(div_weights, agg_clients)
            ]
        else:
            weights = []
            for r in agg_clients:
                sample_w = r["num_samples"] / total_samples
                if (
                    self.config.use_divergence_weighting
                    and r.get("divergence_score") is not None
                ):
                    div_w = compute_divergence_weight(
                        r["divergence_score"], self.config.divergence_weight_mode
                    )
                    weights.append(sample_w * div_w)
                else:
                    weights.append(sample_w)

        # normalise
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]

        for r in client_results:
            r["aggregation_weight"] = 0.0

        for r, w in zip(agg_clients, weights):
            r["aggregation_weight"] = w
        return weights

    def _log_client_delta(self, r, raw_delta, round_num):
        if (
            r["client_id"] == 0
            and round_num is not None
            and round_num in self._DEBUG_ROUNDS
        ):
            with torch.no_grad():
                _d = raw_delta.float().cpu()
                _n = _d.numel()
                _l2 = float(_d.norm(p=2))
                _l1 = float(_d.norm(p=1))
                _nnz = int((_d.abs() > 1e-12).sum())
                _lr_lam = self.config.local_lr * self.config.fedsparse_lambda
                _gt_eps = int((_d.abs() > 1e-4).sum())
                _gt_1e12 = int((_d.abs() > 1e-12).sum())
                _gt_lrlam = int((_d.abs() > _lr_lam).sum()) if _lr_lam > 0 else -1
                print(
                    f"  [DEBUG-delta] round={round_num} client=0 "
                    f"n={_n} "
                    f"L2={_l2:.6e} L1={_l1:.6e} "
                    f"nnz={_nnz} ({100 * _nnz / _n:.2f}%) "
                    f">1e-12={_gt_1e12} "
                    f">1e-4={_gt_eps} "
                    f">lr*lam({_lr_lam:.2e})="
                    f"{_gt_lrlam if _gt_lrlam >= 0 else 'N/A (lam=0)'}"
                )

    def _load_aggregated_state(self, new_flat, clean):
        param_names = {n for n, _ in self.global_model.named_parameters()}
        new_sd = OrderedDict()

        offset = 0
        for k, v in self.global_model.state_dict().items():
            if k in param_names:
                numel = v.numel()
                new_sd[k] = (
                    new_flat[offset : offset + numel].reshape(v.shape).to(v.dtype)
                )
                offset += numel
            else:
                # BN Buffers
                if clean and getattr(self.config, "bn_mode", "default") != "local_bn":
                    total_clean_samples = sum(r["num_samples"] for r in clean)
                    buf_sum = sum(
                        (r["num_samples"] / total_clean_samples)
                        * r["state_dict"][k].to(self.device)
                        for r in clean
                    )
                    new_sd[k] = buf_sum.to(v.dtype)
                else:
                    new_sd[k] = v

        self.global_model.load_state_dict(new_sd)

    def _accumulate_client_update(
        self,
        r,
        w,
        raw_delta,
        error_buffers,
        error_buffer_tiers,
        agg_delta,
        active_mask,
        model_numel,
    ):
        if getattr(self.config, "fedzip_actual_mode", False):
            from baselines.fedzip_actual import fedzip_compress_delta

            compressed_delta, bytes_received = fedzip_compress_delta(
                raw_delta,
                z_ratio=self.config.fedzip_z_ratio,
                k_clusters=self.config.fedzip_k_clusters,
                random_state=self.config.seed,
            )
            r["bytes_received"] = bytes_received
            r["upload_bytes"] = bytes_received
            r["download_bytes"] = model_numel * (
                2 if getattr(self.config, "use_fp16_download", False) else 4
            )
            compressed_delta = compressed_delta.to(self.device)
        else:
            if self.config.fedsparse_sparsify_upload:
                mask = raw_delta.abs() > 1e-12
                sparse_delta = raw_delta * mask
                nnz = int(mask.sum().item())
                bytes_received = nnz * 8
                r["bytes_received"] = bytes_received
                r["upload_bytes"] = bytes_received
                r["download_bytes"] = model_numel * 4
                payload = {
                    "values": sparse_delta,
                    "indices": None,
                    "bytes_transmitted": bytes_received,
                }
            else:
                layer_slices = self._get_layer_slices()

                payload = apply_tiered_compression(
                    raw_delta,
                    r["tier"],
                    self.config,
                    error_buffers,
                    r["client_id"],
                    layer_slices=layer_slices,
                    error_buffer_tiers=error_buffer_tiers,
                    k_ratio_override=r.get("k_override"),
                    retained_count=r.get("retained_count"),
                )
                if r.get("record_sparse_count"):
                    indices = payload["indices"]
                    if indices is None or payload["values"].dtype != torch.float32:
                        raise ValueError("Replay requires sparse FP32 payloads.")
                    r["actual_retained_count"] = indices.numel()
                r["bytes_received"] = payload["bytes_transmitted"]
                r["upload_bytes"] = payload["bytes_transmitted"]
                r["download_bytes"] = model_numel * (
                    2 if getattr(self.config, "use_fp16_download", False) else 4
                )

            compressed_delta = reconstruct_delta(payload).to(self.device)

        agg_delta += w * compressed_delta

        if getattr(self.config, "fedzip_actual_mode", False):
            active_mask.fill_(True)
        else:
            if payload.get("indices") is not None:
                active_mask[payload["indices"].long()] = True
            elif payload.get("values") is not None:
                active_mask.fill_(True)
        return agg_delta

    def _validate_retained_counts(self, results, model_numel, dropped):
        counts = [result.get("retained_count") for result in results]
        if all(count is None for count in counts):
            return
        if dropped or any(
            type(count) is not int or not 1 <= count < model_numel for count in counts
        ):
            raise ValueError("Exact allocation requires a valid retained count for every client.")

        config = self.config
        if (
            not config.include_tier3_in_aggregation
            or config.use_tier3_sync
            or config.use_fp16_upload
            or config.use_layerwise_topk
            or config.error_feedback_tier_aware
            or config.fedzip_actual_mode
            or config.fedsparse_sparsify_upload
            or any(result.get("k_override") is not None for result in results)
        ):
            raise ValueError("Unsupported aggregation settings for exact allocation.")

    def aggregate(
        self,
        client_results: List[dict],
        error_buffers: dict,
        round_num: int | None = None,
        error_buffer_tiers: dict = None,
    ) -> None:
        param_names = {name for name, _ in self.global_model.named_parameters()}
        old_flat = self._flatten_params(self.global_model.state_dict(), param_names)
        model_numel = old_flat.numel()

        # NaN guard
        clean = [
            r
            for r in client_results
            if not any(
                torch.isnan(v).any() or torch.isinf(v).any()
                for v in r["state_dict"].values()
            )
        ]
        dropped = len(client_results) - len(clean)
        self._validate_retained_counts(client_results, model_numel, dropped)
        if dropped > 0:
            print(f"  [warn] dropped {dropped} client(s) with NaN/Inf updates")
        if not clean:
            print("  [warn] all clients NaN/Inf — skipping aggregation")
            self.global_delta = torch.zeros_like(old_flat)
            return

        agg_clients = []
        for r in clean:
            if getattr(self.config, "fedzip_actual_mode", False):
                agg_clients.append(r)
            elif self.config.fedsparse_sparsify_upload:
                agg_clients.append(r)
            else:
                if r["tier"] != 3 or getattr(
                    self.config, "include_tier3_in_aggregation", False
                ):
                    agg_clients.append(r)

        if not agg_clients:
            print("  [warn] all clients Tier 3 — skipping aggregation")
            self.global_delta = torch.zeros_like(old_flat)
            return

        weights = self._aggregation_weights(agg_clients, client_results)

        agg_delta = torch.zeros_like(old_flat)
        active_mask = torch.zeros_like(old_flat, dtype=torch.bool)

        for r, w in zip(agg_clients, weights):
            cf = self._flatten_params(r["state_dict"], param_names)
            raw_delta = cf - old_flat

            self._log_client_delta(r, raw_delta, round_num)

            if getattr(self.config, "server_clip_updates", False):
                norm = torch.norm(raw_delta)
                if norm > self.config.grad_clip_norm:
                    raw_delta = raw_delta * (self.config.grad_clip_norm / norm)

            agg_delta = self._accumulate_client_update(
                r,
                w,
                raw_delta,
                error_buffers,
                error_buffer_tiers,
                agg_delta,
                active_mask,
                model_numel,
            )

        # server momentum
        if self.config.use_server_momentum:
            if self._momentum_buf is None:
                self._momentum_buf = torch.zeros_like(agg_delta)
            self._momentum_buf = (
                self.config.server_momentum * self._momentum_buf + agg_delta
            )
            agg_delta = self.config.server_lr * self._momentum_buf * active_mask.float()

        new_flat = old_flat + agg_delta

        if _fl_client.DEBUG_BN:
            _pre_agg_sd = {
                k: v.cpu() for k, v in self.global_model.state_dict().items()
            }
            print(
                f"\n[DEBUG_BN] SERVER round={round_num}  "
                f"GLOBAL MODEL BEFORE aggregation ({_fl_client._DEBUG_BN_LAYER}):"
            )
            print(_fl_client._bn_snapshot(_pre_agg_sd, _fl_client._DEBUG_BN_LAYER))

            # show what client _DEBUG_BN_CLIENT uploaded (if it participated)
            _matching = [
                r for r in agg_clients if r["client_id"] == _fl_client._DEBUG_BN_CLIENT
            ]
            if _matching:
                _cr = _matching[0]
                print(
                    f"\n[DEBUG_BN] SERVER: uploaded state_dict from client "
                    f"{_fl_client._DEBUG_BN_CLIENT} ({_fl_client._DEBUG_BN_LAYER}):"
                )
                print(
                    _fl_client._bn_snapshot(
                        {k: v.cpu() for k, v in _cr["state_dict"].items()},
                        _fl_client._DEBUG_BN_LAYER,
                    )
                )
            else:
                print(
                    f"[DEBUG_BN] SERVER: client {_fl_client._DEBUG_BN_CLIENT} "
                    f"not in agg_clients this round."
                )

        # Reconstruct full state_dict: parameters get the clipped/compressed update,
        # buffers get a simple sample-weighted average.
        self._load_aggregated_state(new_flat, clean)
        self.global_delta = agg_delta

        if _fl_client.DEBUG_BN:
            _post_agg_sd = {
                k: v.cpu() for k, v in self.global_model.state_dict().items()
            }
            print(
                f"\n[DEBUG_BN] SERVER round={round_num}  "
                f"GLOBAL MODEL AFTER aggregation ({_fl_client._DEBUG_BN_LAYER}):"
            )
            print(_fl_client._bn_snapshot(_post_agg_sd, _fl_client._DEBUG_BN_LAYER))

            # Check whether BN buffers actually changed
            _pre = _pre_agg_sd  # captured in the block above
            _bn_buf_keys = [
                k
                for k in _post_agg_sd
                if any(
                    s in k
                    for s in ("running_mean", "running_var", "num_batches_tracked")
                )
            ]
            _changed = [
                k
                for k in _bn_buf_keys
                if not torch.allclose(
                    _post_agg_sd[k].float(), _pre[k].float(), atol=1e-7
                )
            ]
            print(
                f"[DEBUG_BN] BN buffers changed by aggregation: "
                f"{len(_changed)} / {len(_bn_buf_keys)}"
            )
            if _changed:
                print(
                    f"[DEBUG_BN] Changed: {_changed[:5]}{'...' if len(_changed) > 5 else ''}"
                )

    def evaluate(self, test_loader: DataLoader) -> float:
        self.global_model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                preds = self.global_model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return correct / total if total > 0 else 0.0

    def assign_tier(self, d: float) -> int:
        return assign_tier(
            d,
            self.config.tau_low,
            self.config.tau_high,
            getattr(self.config, "invert_tier_polarity", False),
        )

    def update_selection_weights(self, results: list) -> None:
        update_selection_weights(self.selection_weights, results, self.config.gamma)

    def tier3_heartbeat_payload(self) -> dict:
        """Compress the current global delta at the Tier-2 ratio without upload error feedback."""
        if self.global_delta is None:
            return {
                "indices": None,
                "values": None,
                "bytes_transmitted": 0,
                "total_params": 0,
            }

        payload = apply_tiered_compression(
            self.global_delta,
            tier=2,
            config=self.config,
            error_buffers=None,
            client_id=None,
        )
        return payload

    def _flatten_params(
        self, state_dict: OrderedDict, param_names=None
    ) -> torch.Tensor:
        if param_names is None:
            param_names = {n for n, _ in self.global_model.named_parameters()}
        return torch.cat(
            [
                v.flatten().float().to(self.device)
                for k, v in state_dict.items()
                if k in param_names
            ]
        )
