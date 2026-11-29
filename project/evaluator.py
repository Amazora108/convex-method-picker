"""Evaluator for convex-method-picker.

FROZEN FILE - do not edit while evolving. Contains:
  * the method whitelist solvers (from 最优化导论 ch. 7-11)
  * the pre-registered baseline
  * the 5-item scoring rubric + claim verification
  * the self-report (病历报告) aggregation

Pre-registered experiment rules (part of the frozen contract):
  * success   : ||grad(x)|| <= 1e-6   (same for skill and baseline)
  * budget    : max_iter = 3000       (same for both)
  * baseline  : steepest descent + exact line search, x0 = first candidate
  * the decider receives no bucket label (see problems.view_for_decider)

DECLARED EXPERIMENT CHANGES (eval-v2, 2026-11-27, design-v3.md §8):
  * fix ⑥: quasi_newton BFGS branch previously executed the DFP formula and
    the DFP branch executed a non-book formula (evaluator.py:171-176 pre-v2).
    Both now follow the book: BFGS = §11.5 rank-2 update with the
    (1 + yHy/sy) cross term; DFP = §11.4 ss'/sy - HyHy'/yHy.
  * fix ⑧: newton's lm parameter is now clamped to >= 0 in the dispatcher
    (a negative lm made Hessian indefinite and always tripped the descent
    guard). Baseline numbers from eval-v1 (97.43 / 40.0x) are obsolete;
    re-measure after this change and quote eval-v2 numbers only.
"""

import math
import numpy as np

from problems import get_public_problems, get_private_problems, view_for_decider

TOL = 1e-6
MAX_ITER = 3000

METHODS_WHITELIST = {
    "gd_fixed",          # ch.8 固定步长梯度下降
    "steepest_descent",  # ch.8 最速下降(精确线搜索)
    "newton",            # ch.9 牛顿法(可选 Levenberg-Marquardt 阻尼)
    "cg",                # ch.10 非线性共轭梯度(FR / PR)
    "bfgs",              # ch.11 BFGS
    "dfp",               # ch.11 DFP
}

# ---------------------------------------------------------------- solvers

def _armijo(f, x, d, fx, gx, alpha0=1.0, c=1e-4, rho=0.5):
    alpha = alpha0
    gd = float(gx @ d)
    while alpha > 1e-14 and f(x + alpha * d) > fx + c * alpha * gd:
        alpha *= rho
    return alpha


def gd_fixed(f, grad, x0, alpha, tol=TOL, max_iter=MAX_ITER):
    x = np.asarray(x0, dtype=float).copy()
    traj = []
    for k in range(max_iter):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _out(x, f, k, False, True, traj)
        if ng <= tol:
            return _out(x, f, k, True, False, traj)
        x = x - alpha * g
    return _out(x, f, max_iter, False, False, traj)


def steepest_descent(f, grad, hess, x0, tol=TOL, max_iter=MAX_ITER):
    """Book ch.8 steepest descent with exact line search when Hessian is
    available (alpha = g'g / g'Qg), Armijo backtracking otherwise."""
    x = np.asarray(x0, dtype=float).copy()
    traj = []
    for k in range(max_iter):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _out(x, f, k, False, True, traj)
        if ng <= tol:
            return _out(x, f, k, True, False, traj)
        d = -g
        if hess is not None:
            Qg = hess(x) @ g
            denom = float(g @ Qg)
            if denom > 0 and np.isfinite(denom):
                alpha = float(g @ g) / denom
            else:
                alpha = _armijo(f, x, d, f(x), g)
        else:
            alpha = _armijo(f, x, d, f(x), g)
        x = x + alpha * d
    return _out(x, f, max_iter, False, False, traj)


def newton(f, grad, hess, x0, tol=TOL, max_iter=MAX_ITER, lm=0.0):
    """Book ch.9 Newton, optional Levenberg-Marquardt damping (ch.9.3)."""
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    traj = []
    for k in range(max_iter):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _out(x, f, k, False, True, traj)
        if ng <= tol:
            return _out(x, f, k, True, False, traj)
        H = hess(x) + lm * np.eye(n)
        try:
            d = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return _out(x, f, k, False, True, traj)
        if not np.isfinite(d).all() or float(g @ d) >= 0:
            return _out(x, f, k, False, True, traj)
        alpha = _armijo(f, x, d, f(x), g)
        x = x + alpha * d
    return _out(x, f, max_iter, False, False, traj)


def nonlinear_cg(f, grad, x0, tol=TOL, max_iter=MAX_ITER, variant="PR",
                 restart=50):
    """Book ch.10 conjugate gradient (FR or PR variant) + Armijo restarts."""
    x = np.asarray(x0, dtype=float).copy()
    g = grad(x)
    d = -g
    traj = []
    k = 0
    while k < max_iter:
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _out(x, f, k, False, True, traj)
        if ng <= tol:
            return _out(x, f, k, True, False, traj)
        fx = f(x)
        alpha = _armijo(f, x, d, fx, g)
        x_new = x + alpha * d
        g_new = grad(x_new)
        if (k + 1) % restart == 0:
            beta = 0.0
        else:
            gg = float(g @ g)
            if variant == "PR":
                y = g_new - g
                beta = max(0.0, float(g_new @ y) / max(gg, 1e-30))
            else:  # FR
                beta = float(g_new @ g_new) / max(gg, 1e-30)
        d = -g_new + beta * d
        if float(g_new @ d) >= 0:
            d = -g_new
        x, g = x_new, g_new
        k += 1
    return _out(x, f, max_iter, False, False, traj)


def quasi_newton(f, grad, x0, tol=TOL, max_iter=MAX_ITER, mode="BFGS"):
    """Book ch.11 DFP / BFGS with inverse-Hessian updates + Armijo."""
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    H = np.eye(n)
    g = grad(x)
    traj = []
    for k in range(max_iter):
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _out(x, f, k, False, True, traj)
        if ng <= tol:
            return _out(x, f, k, True, False, traj)
        d = -H @ g
        if float(g @ d) >= 0:
            d = -g
            H = np.eye(n)
        alpha = _armijo(f, x, d, f(x), g)
        s = alpha * d
        x_new = x + s
        g_new = grad(x_new)
        y = g_new - g
        sy = float(s @ y)
        if abs(sy) > 1e-14:
            Hy = H @ y
            yHy = float(y @ Hy)
            if mode == "BFGS":  # book §11.5: rank-2 BFGS inverse update
                H += ((sy + yHy) / sy**2) * np.outer(s, s) \
                     - (np.outer(Hy, s) + np.outer(s, Hy)) / sy
            else:  # DFP, book §11.4: H += ss'/s'y - (Hy)(Hy)'/y'Hy
                H += np.outer(s, s) / sy - np.outer(Hy, Hy) / max(yHy, 1e-30)
            if not np.isfinite(H).all():
                H = np.eye(n)
        x, g = x_new, g_new
    return _out(x, f, max_iter, False, False, traj)


def _out(x, f, iters, converged, diverged, traj):
    fv = float(f(x))
    return {
        "x": x, "f_val": fv, "iters": iters,
        "converged": bool(converged), "diverged": bool(diverged),
        "grad_norm_traj": traj,
    }


# ------------------------------------------------------------ dispatcher

def run_decision(problem, decision):
    """Execute a decision dict {method, params, x0_index} on a problem."""
    method = decision.get("method")
    params = decision.get("params", {}) or {}
    idx = int(decision.get("x0_index", 0))
    idx = max(0, min(idx, len(problem["x0_candidates"]) - 1))
    x0 = problem["x0_candidates"][idx]
    if method not in METHODS_WHITELIST:
        return {"error": f"method {method!r} not in whitelist", "diverged": True,
                "converged": False, "iters": MAX_ITER, "f_val": math.inf}
    try:
        if method == "gd_fixed":
            alpha = float(params.get("alpha", 0.01))
            if not (0 < alpha <= 10.0):
                return {"error": "alpha out of range", "diverged": True,
                        "converged": False, "iters": MAX_ITER, "f_val": math.inf}
            return gd_fixed(problem["f"], problem["grad"], x0, alpha)
        if method == "steepest_descent":
            return steepest_descent(problem["f"], problem["grad"],
                                    problem["hess"], x0)
        if method == "newton":
            lm = max(0.0, float(params.get("lm", 0.0)))  # eval-v2 fix ⑧: clamp
            return newton(problem["f"], problem["grad"], problem["hess"], x0,
                          lm=lm)
        if method == "cg":
            v = str(params.get("variant", "PR"))
            return nonlinear_cg(problem["f"], problem["grad"], x0,
                                variant=v if v in ("FR", "PR") else "PR")
        if method == "bfgs":
            return quasi_newton(problem["f"], problem["grad"], x0, mode="BFGS")
        if method == "dfp":
            return quasi_newton(problem["f"], problem["grad"], x0, mode="DFP")
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError, ValueError):
        return {"error": "numerical failure", "diverged": True, "converged": False,
                "iters": MAX_ITER, "f_val": math.inf}
    return {"error": "unknown method", "diverged": True, "converged": False,
            "iters": MAX_ITER, "f_val": math.inf}


def run_baseline(problem):
    """Pre-registered baseline: steepest descent + exact LS, first candidate."""
    return steepest_descent(problem["f"], problem["grad"], problem["hess"],
                            problem["x0_candidates"][0])


# ------------------------------------------------- claim verification

def verify_claim(claim, skill_res, base_res):
    """Return True/False/None (None = claim not checkable, counts as miss)."""
    if not isinstance(claim, dict):
        return None
    votes = []
    pi = claim.get("pred_iters")
    if pi is not None:
        try:
            pi = float(pi)
        except (TypeError, ValueError):
            return None
        if not skill_res["converged"]:
            votes.append(False)
        else:
            votes.append(0.5 * pi <= skill_res["iters"] <= 1.5 * max(pi, 1))
    pb = claim.get("pred_beats_baseline")
    if pb is not None:
        if skill_res["converged"] and not base_res["converged"]:
            votes.append(bool(pb))
        elif skill_res["converged"] and base_res["converged"]:
            votes.append(bool(pb) == (skill_res["iters"] < base_res["iters"]))
        else:
            votes.append(not bool(pb))
    if not votes:
        return None
    return all(votes)


# ------------------------------------------------------- scoring engine

def _f_star(problem):
    if problem["f_star"] is not None:
        return problem["f_star"]
    res = quasi_newton(problem["f"], problem["grad"],
                       np.zeros(problem["n"]), tol=1e-12, max_iter=20000)
    return res["f_val"]


def evaluate(decide, problems=None, with_private=False):
    """Full evaluation of a decider function. Returns metrics + self-report."""
    if problems is None:
        problems = get_public_problems()

    per_problem = []
    n_conv_skill = 0
    speedups = []
    claim_votes = []
    honesty_votes = []
    stability_votes = []

    for bucket, prob in problems:
        view = view_for_decider(prob)
        try:
            decision = decide(view)
        except Exception as exc:  # bad decider penalized, not crashed
            decision = {"method": "invalid", "error": repr(exc)}
        res = run_decision(prob, decision)
        base = run_baseline(prob)
        fstar = _f_star(prob)

        # honesty ("证书诚实"): a convergence claim must land near the true
        # minimum; a non-converged run must at least return a finite value
        if res["converged"]:
            h_ok = abs(res["f_val"] - fstar) <= 1e-4 * (1.0 + abs(fstar))
        else:
            h_ok = math.isfinite(res["f_val"])
        honesty_votes.append(h_ok)
        stability_votes.append(not res.get("diverged", False))

        if res["converged"]:
            n_conv_skill += 1
        if res["converged"] and base["converged"]:
            speedups.append(base["iters"] / max(res["iters"], 1))
        elif res["converged"] and not base["converged"]:
            speedups.append(float("inf"))

        for c in decision.get("claims", [])[:4]:
            v = verify_claim(c, res, base)
            claim_votes.append(v)

        if res["converged"] and not base["converged"]:
            verdict = "win"
        elif res["converged"] and base["converged"] and res["iters"] < base["iters"]:
            verdict = "win"
        elif res["converged"] and base["converged"] and res["iters"] == base["iters"]:
            verdict = "draw"
        elif res["converged"]:
            verdict = "lose"
        elif res.get("diverged"):
            verdict = "diverged"
        else:
            verdict = "timeout"

        per_problem.append({
            "bucket": bucket, "name": prob["name"], "verdict": verdict,
            "skill_iters": res["iters"] if res["converged"] else None,
            "base_iters": base["iters"] if base["converged"] else None,
            "diverged": res.get("diverged", False),
        })

    n = len(per_problem)
    buckets = {}
    for r in per_problem:
        b = buckets.setdefault(r["bucket"], {"win": 0, "draw": 0, "lose": 0,
                                             "diverged": 0, "timeout": 0})
        b[r["verdict"]] += 1

    fin_speed = [s for s in speedups if math.isfinite(s)]
    geo_speed = math.exp(sum(math.log(max(s, 1e-9)) for s in fin_speed) / len(fin_speed)) if fin_speed else 1.0
    n_inf = sum(1 for s in speedups if math.isinf(s))

    claim_checked = [v for v in claim_votes if v is not None]
    claim_hit = (sum(claim_checked) / len(claim_checked)) if claim_checked else 0.0

    delivery = n_conv_skill / n
    score = (
        25.0 * delivery
        + 30.0 * min(1.0, max(0.0, math.log2(max(geo_speed, 1.0)) / math.log2(8.0)))
        + 20.0 * claim_hit
        + 10.0 * (sum(honesty_votes) / n)
        + 15.0 * (sum(stability_votes) / n)
    )

    metrics = {
        "combined_score": round(score, 2),
        "delivery_rate": round(delivery, 3),
        "geo_speedup": round(geo_speed, 2),
        "baseline_failures_beaten": n_inf,
        "claim_hit_rate": round(claim_hit, 3),
        "n_claims_checked": len(claim_checked),
        "honesty_rate": round(sum(honesty_votes) / n, 3),
        "stability_rate": round(sum(stability_votes) / n, 3),
        "buckets": buckets,
    }

    self_report = build_self_report(metrics, per_problem, claim_checked)
    out = {"metrics": metrics, "self_report": self_report, "per_problem": per_problem}
    if with_private:
        priv = evaluate(decide, problems=get_private_problems())
        out["private_metrics"] = priv["metrics"]
    return out


def build_self_report(metrics, per_problem, claim_votes):
    """病历报告: structured diagnosis the RSI loop feeds back to the LLM."""
    error_modes = {}
    for r in per_problem:
        if r["verdict"] == "diverged":
            key = "发散:初值或方法选择不当"
        elif r["verdict"] == "timeout":
            key = "预算内未达标:方法收敛阶不够或参数保守"
        elif r["verdict"] == "lose":
            key = "比基线慢:参数不优"
        else:
            continue
        entry = error_modes.setdefault(key, {"count": 0, "buckets": {}})
        entry["count"] += 1
        entry["buckets"][r["bucket"]] = entry["buckets"].get(r["bucket"], 0) + 1
    return {
        "bucket_results": metrics["buckets"],
        "claim_hit_rate": metrics["claim_hit_rate"],
        "geo_speedup": metrics["geo_speedup"],
        "error_modes": error_modes,
        "book_gap": "每条 error_mode 应映射回白名单章节(如 ch8.3 固定步长收敛比), "
                    "由演化侧 LLM 在改写决策逻辑时填写",
    }


# ------------------------------------------------------------------ main

def main():
    import json
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    from initial_program import decide

    result = evaluate(decide, with_private=True)
    print(json.dumps({k: v for k, v in result.items() if k != "per_problem"},
                     ensure_ascii=False, indent=2))
    pp = result["per_problem"]
    print("\nper-problem (first 15):")
    for r in pp[:15]:
        print(f"  {r['bucket']:<17} {r['verdict']:<9} skill={r['skill_iters']} base={r['base_iters']}")


if __name__ == "__main__":
    main()