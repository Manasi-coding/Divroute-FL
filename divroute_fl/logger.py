import json
import os
import tempfile
from typing import Any, Dict, List, Optional


class FLLogger:
    def __init__(self, log_path: str, metadata: Optional[Dict[str, Any]] = None):
        self.log_path = log_path
        self.metadata = metadata or {}
        self.history: List[dict] = []
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def log(
        self,
        round_idx: int,
        test_accuracy: float,
        client_results: List[dict],
        delta_numel: int = 0,
        grad_diagnostics: Optional[Dict[int, Dict[str, float]]] = None,
        agg_update_norm: Optional[float] = None,
        global_update_norm: Optional[float] = None,
        routing_correlations: Optional[Dict[str, float]] = None,
        tier_contributions: Optional[Dict[str, Any]] = None,
        compression_analysis: Optional[List[Dict[str, Any]]] = None,
        tau_diagnostics: Optional[Dict[str, Any]] = None,
        detailed_routing_diagnostics: Optional[Dict[str, Any]] = None,
        upload_mb: Optional[float] = None,
        download_mb: Optional[float] = None,
        total_mb: Optional[float] = None,
        cumulative_total_mb: Optional[float] = None,
        communication_savings: Optional[float] = None,
        allocation: Optional[dict] = None,
    ) -> None:
        """Append round metrics and per-client communication counts, then flush the log."""
        total_upload = sum(r.get("upload_bytes", 0) or 0 for r in client_results)
        total_download = sum(r.get("download_bytes", 0) or 0 for r in client_results)

        entry = {
            "round": round_idx,
            "test_accuracy": round(test_accuracy, 4),
            # Legacy parser alias.
            "total_bytes_transmitted": total_upload,
            "total_upload_bytes": total_upload,
            "total_download_bytes": total_download,
            "delta_numel": delta_numel,
            "clients": [
                {
                    "client_id": r["client_id"],
                    "divergence_score": r.get("divergence_score"),
                    "tier": r.get("tier"),
                    "upload_bytes": r.get("upload_bytes"),
                    "download_bytes": r.get("download_bytes"),
                    # Legacy parser field.
                    "bytes_received": r.get("bytes_received"),
                    "aggregation_weight": r.get("aggregation_weight"),
                    "local_train_acc": r.get("local_train_acc"),
                    "local_val_acc": r.get("local_val_acc"),
                    "grad_diag": (
                        grad_diagnostics.get(r["client_id"])
                        if grad_diagnostics is not None
                        else None
                    ),
                }
                for r in client_results
            ],
        }
        if allocation is not None:
            entry["allocation"] = allocation

        if agg_update_norm is not None:
            entry["agg_update_norm"] = agg_update_norm
        if global_update_norm is not None:
            entry["global_update_norm"] = global_update_norm
        if routing_correlations:
            entry["routing_correlations"] = routing_correlations
        if tier_contributions:
            entry["tier_contributions"] = tier_contributions
        if compression_analysis:
            entry["compression_analysis"] = compression_analysis
        if tau_diagnostics:
            entry["tau_diagnostics"] = tau_diagnostics

        if detailed_routing_diagnostics:
            entry["detailed_routing_diagnostics"] = detailed_routing_diagnostics
        if upload_mb is not None:
            entry["upload_mb"] = upload_mb
        if download_mb is not None:
            entry["download_mb"] = download_mb
        if total_mb is not None:
            entry["total_mb"] = total_mb
        if cumulative_total_mb is not None:
            entry["cumulative_total_mb"] = cumulative_total_mb
        if communication_savings is not None:
            entry["communication_savings"] = communication_savings

        self.history.append(entry)
        self._flush()

    def _flush(self) -> None:
        payload = (
            {"metadata": self.metadata, "history": self.history}
            if self.metadata
            else self.history
        )
        write_json_atomic(self.log_path, payload)


def write_json_atomic(path, payload):
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(path) or ".",
            delete=False,
        ) as pending:
            temp_path = pending.name
            json.dump(payload, pending, indent=2)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            os.unlink(temp_path)
