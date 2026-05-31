"""Unit tests for the B1 telemetry helpers (Q3/Q4/Q5).

Pure-logic tests for ``prime_rl.utils.b1_telemetry``: the broadcast router/expert split and
batch-staleness math. No torch / GPU / async loop needed — tensors are duck-typed by a tiny
fake — so these run on a laptop (the full async run is validated on the cluster, Track B4/B5).
The module is loaded by file path so the suite runs without installing prime-rl.

Run standalone:  python tests/unit/utils/test_b1_telemetry.py
"""

import importlib.util
from pathlib import Path

_MOD_PATH = (
    Path(__file__).resolve().parents[3] / "src/prime_rl/utils/b1_telemetry.py"
)
_spec = importlib.util.spec_from_file_location("b1_telemetry", _MOD_PATH)
b1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b1)


class FakeTensor:
    """Duck-typed stand-in for a torch.Tensor (numel * element_size)."""

    def __init__(self, numel: int, elem_size: int = 4):
        self._numel = numel
        self._elem = elem_size

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._elem


# ---- classify_param: router vs expert vs other -----------------------------

def test_classify_router_gate():
    assert b1.classify_param("model.layers.0.mlp.gate.weight") == "router"
    assert b1.classify_param("model.layers.3.mlp.gate.bias") == "router"
    assert b1.classify_param("model.layers.5.mlp.router.weight") == "router"


def test_classify_expert():
    assert b1.classify_param("model.layers.0.mlp.experts.0.w1.weight") == "expert"
    assert b1.classify_param("model.layers.0.mlp.experts.w13_weight") == "expert"
    # an expert's OWN gate_proj must classify as expert, not router
    assert b1.classify_param("model.layers.0.mlp.experts.2.gate_proj.weight") == "expert"


def test_classify_other():
    assert b1.classify_param("model.layers.0.self_attn.q_proj.weight") == "other"
    assert b1.classify_param("model.embed_tokens.weight") == "other"
    assert b1.classify_param("lm_head.weight") == "other"


# ---- split_state_dict_bytes ------------------------------------------------

def test_split_bytes_sums_by_category():
    sd = [
        ("model.layers.0.mlp.gate.weight", FakeTensor(100)),          # router: 400 B
        ("model.layers.0.mlp.experts.0.w1.weight", FakeTensor(1000)),  # expert: 4000 B
        ("model.layers.0.mlp.experts.1.w1.weight", FakeTensor(500)),   # expert: 2000 B
        ("model.layers.0.self_attn.q_proj.weight", FakeTensor(50)),    # other: 200 B
    ]
    out = b1.split_state_dict_bytes(sd)
    assert out == {"router_bytes": 400, "expert_bytes": 6000, "other_bytes": 200}


def test_nbytes_prefers_nbytes_attr():
    class T:
        nbytes = 123

        def numel(self):  # should be ignored in favor of .nbytes
            raise AssertionError("should not be called")

    out = b1.split_state_dict_bytes([("model.layers.0.mlp.gate.weight", T())])
    assert out["router_bytes"] == 123


# ---- attribute_time_by_bytes + broadcast_record ----------------------------

def test_attribute_time_proportional():
    by = {"router_bytes": 400, "expert_bytes": 6000, "other_bytes": 200}
    t = b1.attribute_time_by_bytes(6.6, by)  # total 6600 B -> 1 ms/100 B
    assert round(t["router_s"], 6) == round(6.6 * 400 / 6600, 6)
    assert round(t["expert_s"], 6) == round(6.6 * 6000 / 6600, 6)


def test_attribute_time_zero_bytes_safe():
    assert b1.attribute_time_by_bytes(3.0, {"router_bytes": 0, "expert_bytes": 0}) == {
        "router_s": 0.0,
        "expert_s": 0.0,
    }


def test_broadcast_record_shape_matches_contract():
    sd = [
        ("model.layers.0.mlp.gate.weight", FakeTensor(100)),
        ("model.layers.0.mlp.experts.0.w1.weight", FakeTensor(900)),
    ]
    rec = b1.broadcast_record(sd, total_s=4.0)
    assert set(rec) == {"router_bytes", "router_s", "expert_bytes", "expert_s"}
    assert rec["router_bytes"] == 400 and rec["expert_bytes"] == 3600
    # 4000 B total, router share 10%
    assert round(rec["router_s"], 6) == round(4.0 * 0.1, 6)


# ---- compute_batch_staleness -----------------------------------------------

def test_staleness_basic():
    assert b1.compute_batch_staleness(10, [10, 9, 8, 5]) == [0, 1, 2, 5]


def test_staleness_clamped_non_negative():
    # a sample tagged with a future version (shouldn't happen) clamps to 0
    assert b1.compute_batch_staleness(7, [7, 8]) == [0, 0]


# ---- logger handoff --------------------------------------------------------

def test_noop_logger_when_run_dir_none():
    log = b1.get_telemetry_logger(None)
    assert isinstance(log, b1.NoOpTelemetryLogger)
    log.step(step_id=1, t_train=0.1)  # must not raise
    log.episode(episode_id="e")
    log.close()


if __name__ == "__main__":  # standalone runner
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"\n{passed}/{len(tests)} passed")
    raise SystemExit(0 if passed == len(tests) else 1)
