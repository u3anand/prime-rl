"""B1 telemetry helpers for the prime-rl trainer + orchestrator (Q3/Q4/Q5).

The B1 benchmark attributes async-MoE-RL cost across streams (see code/b1/TRACK_A.md → A3
and code/b1/src/b1tel/telemetry.py for the contract). This module holds the *pure,
unit-testable* pieces — the weight-broadcast router/expert split and batch-staleness math —
plus a thin factory that hands off to ``b1tel.TelemetryLogger`` when it is installed (on the
cluster) and a no-op logger otherwise, so importing prime-rl never hard-depends on b1tel.

The seam call sites in ``trainer/rl/train.py`` and ``orchestrator/orchestrator.py`` keep
their logic to one defensive call each; the substance lives here where it can be tested on a
laptop without the GPU/async loop (validated standalone in tests/utils/test_b1_telemetry.py).
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Protocol

# Param-name classification for the broadcast split (Q4). OLMoE/Qwen2-MoE state-dict keys:
#   router (the MoE gate linear):  model.layers.N.mlp.gate.{weight,bias}
#   experts (fused expert MLPs):   model.layers.N.mlp.experts...  (incl. expert gate_proj)
# Expert is matched FIRST so an expert's own ``gate_proj`` is not mistaken for the router.
_EXPERT_RE = re.compile(r"experts?\b")
_ROUTER_RE = re.compile(r"(router|(^|\.)gate\.(weight|bias)$)")


def classify_param(name: str) -> str:
    """Classify a weight name as ``"router"``, ``"expert"``, or ``"other"`` (Q4 split)."""
    if _EXPERT_RE.search(name):
        return "expert"
    if _ROUTER_RE.search(name):
        return "router"
    return "other"


def _nbytes(tensor: Any) -> int:
    """Byte size of a tensor (duck-typed: works on torch.Tensor or any numel/element_size)."""
    nbytes = getattr(tensor, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    return int(tensor.numel()) * int(tensor.element_size())


def split_state_dict_bytes(named_tensors: Iterable[tuple[str, Any]]) -> dict[str, int]:
    """Sum broadcast bytes per category over ``(name, tensor)`` pairs (Q4).

    Returns ``{router_bytes, expert_bytes, other_bytes}``. Deterministic and cheap — this is
    the exact part of the broadcast split; per-group wall time is attributed separately.
    """
    out = {"router_bytes": 0, "expert_bytes": 0, "other_bytes": 0}
    for name, tensor in named_tensors:
        out[f"{classify_param(name)}_bytes"] += _nbytes(tensor)
    return out


def attribute_time_by_bytes(total_s: float, bytes_by_cat: dict[str, int]) -> dict[str, float]:
    """First-order split of a measured broadcast wall time across categories by byte share.

    Q4 ultimately wants per-NCCL-group timing; until the broadcast is physically split into
    timed router/expert groups (a cluster-side change — Track B4), we report the exact byte
    split and apportion the single measured ``total_s`` proportionally. Documented as an
    estimate so it is not mistaken for independently measured per-group latency.
    """
    router_b = bytes_by_cat.get("router_bytes", 0)
    expert_b = bytes_by_cat.get("expert_bytes", 0)
    total_b = router_b + expert_b + bytes_by_cat.get("other_bytes", 0)
    if total_b <= 0:
        return {"router_s": 0.0, "expert_s": 0.0}
    return {
        "router_s": total_s * router_b / total_b,
        "expert_s": total_s * expert_b / total_b,
    }


def broadcast_record(named_tensors: Iterable[tuple[str, Any]], total_s: float) -> dict[str, Any]:
    """Build the STEP_FIELDS ``broadcast`` sub-record (router/expert bytes + apportioned s)."""
    by_bytes = split_state_dict_bytes(named_tensors)
    timing = attribute_time_by_bytes(total_s, by_bytes)
    return {
        "router_bytes": by_bytes["router_bytes"],
        "router_s": timing["router_s"],
        "expert_bytes": by_bytes["expert_bytes"],
        "expert_s": timing["expert_s"],
    }


def compute_batch_staleness(current_step: int, sample_versions: Iterable[int]) -> list[int]:
    """Per-sample staleness (Q5): ``current_step - policy_version`` the sample was made at.

    Clamped at 0 so a sample generated at the current step reads as 0, not negative.
    """
    return [max(0, current_step - int(v)) for v in sample_versions]


# ---- telemetry logger handoff ----------------------------------------------


class _LoggerLike(Protocol):
    def episode(self, **fields: Any) -> None: ...
    def step(self, **fields: Any) -> None: ...
    def system(self, **fields: Any) -> None: ...
    def close(self) -> None: ...


class NoOpTelemetryLogger:
    """Stand-in when b1tel is not installed (e.g. a laptop import) or run_dir is unset."""

    def episode(self, **fields: Any) -> None: ...
    def step(self, **fields: Any) -> None: ...
    def system(self, **fields: Any) -> None: ...
    def close(self) -> None: ...


def get_telemetry_logger(run_dir: str | None) -> _LoggerLike:
    """Return a ``b1tel.TelemetryLogger`` for ``run_dir`` (cluster) or a no-op (else)."""
    if not run_dir:
        return NoOpTelemetryLogger()
    try:
        from b1tel.telemetry import TelemetryLogger
    except ModuleNotFoundError:
        return NoOpTelemetryLogger()
    return TelemetryLogger(run_dir)
