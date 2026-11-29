"""Contract tests for convex-method-picker (no API needed).

Run:  PYTHONPATH=. python -m pytest tests/test_evaluator_contract.py -q
"""

import math
import numpy as np
import pytest

import evaluator as ev
from problems import get_public_problems, get_private_problems, view_for_decider
import initial_program as ip


def test_evolve_markers_present():
    src = open("initial_program.py", encoding="utf-8").read()
    assert "EVOLVE-BLOCK-START" in src and "EVOLVE-BLOCK-END" in src


def test_starter_decide_contract():
    problems = get_public_problems()
    for bucket, prob in problems[:6]:
        d = ip.decide(view_for_decider(prob))
        assert d["method"] in ev.METHODS_WHITELIST
        assert isinstance(d.get("params"), dict)
        assert 0 <= int(d["x0_index"]) < len(prob["x0_candidates"])
        assert isinstance(d.get("claims"), list) and d["claims"]


def test_invalid_method_penalized_not_crashed():
    problems = get_public_problems()
    prob = problems[0][1]
    res = ev.run_decision(prob, {"method": "magic_solver"})
    assert res.get("diverged") is True and not res["converged"]
    res2 = ev.run_decision(prob, {"method": "gd_fixed", "params": {"alpha": -1}})
    assert res2.get("diverged") is True


def test_decider_exception_penalized_not_crashed():
    def bad(view):
        raise RuntimeError("boom")
    out = ev.evaluate(bad, problems=get_public_problems()[:3])
    assert out["metrics"]["delivery_rate"] == 0.0


def test_problem_sets_sizes():
    assert len(get_public_problems()) == 70
    assert len(get_private_problems()) == 30


def test_bucket_labels_hidden_from_decider():
    view = view_for_decider(get_public_problems()[0][1])
    assert "bucket" not in view and "name" not in view and "f_star" not in view


def test_baseline_is_pre_registered():
    problems = get_public_problems()
    prob = problems[0][1]
    res = ev.run_baseline(prob)
    assert res["converged"]
    # steepest descent on a well-conditioned quadratic needs many steps,
    # Newton needs ~1: sanity-check the gap exists
    skill = ev.run_decision(prob, ip.decide(view_for_decider(prob)))
    assert skill["iters"] < res["iters"]


def test_claim_verification_logic():
    ok = {"converged": True, "iters": 10}
    base = {"converged": True, "iters": 40}
    assert ev.verify_claim({"pred_iters": 9}, ok, base) is True
    assert ev.verify_claim({"pred_iters": 30}, ok, base) is False   # >1.5x
    assert ev.verify_claim({"pred_beats_baseline": True}, ok, base) is True
    worse = {"converged": True, "iters": 50}
    assert ev.verify_claim({"pred_beats_baseline": True}, worse, base) is False
    assert ev.verify_claim({"pred_beats_baseline": True},
                           {"converged": False, "iters": 100}, base) is False


def test_solver_output_shape():
    problems = get_public_problems()
    prob = problems[0][1]
    for method, params in [
        ("gd_fixed", {"alpha": 0.01}), ("steepest_descent", {}),
        ("newton", {"lm": 0.0}), ("cg", {"variant": "PR"}),
        ("bfgs", {}), ("dfp", {}),
    ]:
        res = ev.run_decision(prob, {"method": method, "params": params,
                                     "x0_index": 1})
        assert {"f_val", "iters", "converged", "diverged"} <= set(res)


def test_starter_score_range():
    out = ev.evaluate(ip.decide, problems=get_public_problems())
    s = out["metrics"]["combined_score"]
    # v1 decision-tree starter: calibrated claims, near-full delivery.
    # Evolution headroom now lives in private-set generalization and
    # per-bucket parameter tuning, not in claim calibration.
    assert 85 < s <= 100, f"v1 starter score {s} outside expected range"
    assert out["metrics"]["claim_hit_rate"] >= 0.5
    assert out["metrics"]["delivery_rate"] >= 0.95