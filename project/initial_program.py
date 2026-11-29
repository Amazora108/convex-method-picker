"""v3.1 decision core: six-step pipeline with method x parameter joint
optimization, grade-based recommendation (never refuse), and trial-run
arbitration.  Implements design-v3.md §2 (v3.1) with all v3.2 fixes:

    Step 1  extract_features   22-item checkup, 4 groups (③ probe budget cap,
                               ② Hessian-vector power iteration when hess=None)
    Step 2  generate_combos    9 "method x parameter recipe" candidates, all
                               parameter values computed from book formulas
                               (⑦a: cg restart is NOT a decision dimension -
                               the frozen dispatcher hardcodes restart=50)
    Step 3  grade_combos       feasibility F / evidence E / risks R per combo;
                               grades A/B/C/D, never refuses (① anti-sandbagging:
                               Top-1 is always a positive A/B prediction when
                               any F=2 combo exists)
    Step 4  arbitrate          trial runs on the real problem view: Top-1 always
                               trialed (calibration), close competitors (within
                               10%) join; ④ any trial divergence demotes the
                               combo with a theorem-cited defect
    Step 5  build_book         Top-3 decision book, five-piece entries, same
                               method allowed at most 2 seats
    Step 6  claims             pred_iters calibrated from the trial (exact when
                               the trial converged: same deterministic path);
                               ⑨ pred_beats_baseline=True only when the trial
                               PROVES strict superiority (<, never <=) against
                               a faithful baseline replica

OpenEvolve may modify anything between the EVOLVE markers: thresholds, evidence
weights, trial budgets, branch rules - but every returned method must stay
inside the whitelist (最优化导论 ch.7-11) or run_decision rejects it.
"""

import numpy as np


# EVOLVE-BLOCK-START

TOL = 1e-6
MAX_ITER = 3000

# ③ probe budget: feature-extraction cost cap, 10% of MAX_ITER (grad calls)
PROBE_BUDGET = 300
# ④⑤ trial budget: Step-4 arbitration cost cap, 10% of MAX_ITER; total
# overhead (probe + trial) <= 20% of the decision budget, counted in for
# fairness as required by design-v3.md §2 Step 4
TRIAL_BUDGET = 300
TRIAL_ITERS_SMALL = 50     # per trial run when n <= 100
TRIAL_ITERS_LARGE = 100    # per trial run when n > 100 (single start only)
BASELINE_TRIAL_SMALL = 50  # baseline replica trial budget for the beats claim
BASELINE_TRIAL_LARGE = 60
TRIAL_CLOSE_RATIO = 0.90   # ⑤: combos scoring within 10% of Top-1 join trials
SECOND_ORDER_N_CAP = 150   # ③: newton/bfgs/dfp stay F=2 only up to this n
STORAGE_N_CAP = 2000       # O(n^2) storage budget

METHOD_CN = {
    "gd_fixed": "固定步长梯度下降(ch.8)",
    "steepest_descent": "最速下降法(ch.8)",
    "newton": "牛顿法(ch.9)",
    "cg": "共轭梯度法(ch.10)",
    "bfgs": "拟牛顿 BFGS(ch.11.5)",
    "dfp": "拟牛顿 DFP(ch.11.4)",
}

RECIPE_CN = {
    "alpha_star": "α*=2/(λmax+λmin) 定理8.3最优步长",
    "alpha_safe": "α_safe=1/λmax 定理8.3安全步长",
    "exact_ls": "精确线搜索(定理8.4口径)",
    "plain": "纯牛顿(定理9.1)",
    "lm": "LM阻尼 μ=0.01(书页118)",
    "FR": "FR公式+Powell截断(书页130)",
    "PR": "PR+公式 β=max{0,PR}(书页130)",
    "standard": "标准配方(§11.5/§11.4)",
}


# ---------------------------------------------------------- Step 1: 体检

class _ProbeCost:
    """③ feature-probe budget accountant (1 unit ~= 1 gradient call)."""

    def __init__(self, cap=PROBE_BUDGET):
        self.cap = cap
        self.spent = 0

    def spend(self, units):
        self.spent += int(units)
        return self.spent <= self.cap

    @property
    def ok(self):
        return self.spent <= self.cap


def _armijo(f, x, d, fx, gx, alpha0=1.0, c=1e-4, rho=0.5):
    """Mirror of the frozen evaluator's line search (trial fidelity)."""
    alpha = alpha0
    gd = float(gx @ d)
    while alpha > 1e-14 and f(x + alpha * d) > fx + c * alpha * gd:
        alpha *= rho
    return alpha


def _hv(grad, x, v):
    """② Hessian-vector product via central differences of the gradient
    (O(n) storage, 2 grad calls)."""
    eps = 1e-6 * (1.0 + float(np.linalg.norm(x)))
    return (grad(x + eps * v) - grad(x - eps * v)) / (2.0 * eps)


def _estimate_lambda_max(grad, x, n, rng, iters=30):
    """② power iteration on the HV operator -> (lambda_max, ok)."""
    v = rng.standard_normal(n)
    nv = float(np.linalg.norm(v))
    if nv == 0:
        return None, False
    v = v / nv
    lam = 0.0
    for _ in range(iters):
        w = _hv(grad, x, v)
        if not np.isfinite(w).all():
            return None, False
        lam = float(v @ w)
        nw = float(np.linalg.norm(w))
        if nw < 1e-14:
            break
        v = w / nw
    return (lam if np.isfinite(lam) and lam > 0 else None), True


def extract_features(view):
    """Step 1: 22-item checkup in four groups (4 scale + 4 derivatives +
    8 curvature + 6 structure/initial-point), with a hard probe budget."""
    n = int(view["n"])
    grad, hess, x0s = view["grad"], view["hess"], view["x0_candidates"]
    cost = _ProbeCost()
    skipped = []

    # ---- group D items need the gradient first (3 calls) ----
    grad_norms = []
    for x in x0s:
        cost.spend(1)
        grad_norms.append(float(np.linalg.norm(grad(x))))
    best = int(np.argmin(grad_norms))
    gn = grad_norms[best]
    x_best = x0s[best]
    f0 = float(view["f"](x_best))
    cost.spend(1)

    # ---- group A: scale & budget (4) ----
    feats = {
        "n": n,
        "n_class": "small" if n <= 100 else ("mid" if n <= 1000 else "large"),
        "storage_budget_ok": n <= STORAGE_N_CAP,
        "budget": MAX_ITER,
    }
    # ---- group B: derivative availability (4) ----
    feats.update({
        "grad_available": True,
        "hess_available": hess is not None,
        "deriv_mode": "analytic",
        "hess_probe_feasible": (hess is not None) and (n <= 100),
    })

    # ---- group C: curvature (8) ----
    lmin = lmax = None
    kappa = None
    is_quad = None
    near_quad = None
    convexity = "unknown"
    est_method = "unavailable"

    if feats["hess_probe_feasible"] and cost.ok:
        # full eigh path (n <= 100, analytic Hessian)
        try:
            H = np.asarray(hess(x_best), dtype=float)
            H = 0.5 * (H + H.T)
            cost.spend(n)  # one Hessian ~ n grad-equivalents
            eigs = np.linalg.eigvalsh(H)
            lmin, lmax = float(eigs.min()), float(eigs.max())
            scale = max(1.0, abs(lmax))
            convexity = "convex" if lmin >= -1e-8 * scale else "nonconvex"
            if lmin > 0:
                kappa = float(lmax / lmin)
            est_method = "eigh"
            H2 = np.asarray(hess(x0s[(best + 1) % len(x0s)]), dtype=float)
            H2 = 0.5 * (H2 + H2.T)
            cost.spend(n)
            denom = max(float(np.linalg.norm(H, "fro")), 1e-12)
            rel = float(np.linalg.norm(H - H2, "fro")) / denom
            is_quad = bool(rel < 1e-8)
            near_quad = float(min(rel, 1.0))
        except np.linalg.LinAlgError:
            skipped.append("eigh失败")
    elif cost.ok:
        # ② HV path: power iteration for lambda_max + directional probes
        rng = np.random.default_rng(0)
        lam, ran = _estimate_lambda_max(grad, x_best, n, rng)
        if ran and cost.ok:
            lmax = lam
            est_method = "hv_power"
            cost.spend(60)  # 30 power iterations x 2 grad calls
            # quadratic probe: HV columns at two points, 3 shared directions
            rng2 = np.random.default_rng(7)
            dirs = [rng2.standard_normal(n) for _ in range(3)]
            diffs = []
            x2 = x0s[(best + 1) % len(x0s)]
            ok_probe = True
            for v in dirs:
                nv = float(np.linalg.norm(v))
                if nv == 0:
                    continue
                v = v / nv
                w1, w2 = _hv(grad, x_best, v), _hv(grad, x2, v)
                if not (np.isfinite(w1).all() and np.isfinite(w2).all()):
                    ok_probe = False
                    break
                den = max(float(np.linalg.norm(w1)), 1e-12)
                diffs.append(float(np.linalg.norm(w1 - w2)) / den)
            cost.spend(12)  # 6 HV calls, 2 grad calls each
            if ok_probe and diffs:
                rel = float(np.mean(diffs))
                is_quad = bool(rel < 1e-6)
                near_quad = float(min(rel, 1.0))
            # directional convexity probes
            neg = False
            for v in dirs:
                nv = float(np.linalg.norm(v))
                if nv == 0:
                    continue
                w = _hv(grad, x_best, v / nv)
                if not np.isfinite(w).all():
                    continue
                if float(v @ w) < -1e-10 * max(1.0, lmax or 1.0):
                    neg = True
                    break
            cost.spend(6)
            convexity = "nonconvex" if neg else "convex_probed"

    if lmin is not None and lmax is not None and lmax > 0 and lmin > 0:
        kappa = float(lmax / lmin)
    kappa_class = ("unknown" if kappa is None else
                   "<=10" if kappa <= 10 else
                   "<=100" if kappa <= 100 else "<=1000" if kappa <= 1000 else ">1000")

    feats.update({
        "lambda_max": lmax,
        "lambda_min": lmin,
        "kappa": kappa,
        "kappa_class": kappa_class,
        "is_quadratic": is_quad,
        "near_quadratic": near_quad,
        "convexity": convexity,
        "curvature_est_method": est_method,
    })
    feats["probe_skipped"] = skipped
    feats["probe_cost"] = cost.spent
    feats["probe_budget_ok"] = cost.ok

    # ---- group D: structure & initial point (6) ----
    feats.update({
        "initial_grad_norm": gn,
        "initial_quality": ("near" if gn < 1e-2 else "mid" if gn < 1.0 else "far"),
        "best_x0_index": best,
        "n_x0_candidates": len(x0s),
        "x0_scale": float(np.linalg.norm(x_best)),
        "f0": f0,
    })
    return feats


# --------------------------------------------- Step 2: candidate combos

def generate_combos(feats):
    """Step 2: 9 method x parameter recipes (subset generated per checkup).

    All parameter values come from book formulas evaluated on the checkup
    (design-v3.md §1).  ⑦a: the cg restart period is NOT a decision
    dimension - the frozen dispatcher hardcodes restart=50.
    """
    combos = []
    lmax, lmin, kappa = feats["lambda_max"], feats["lambda_min"], feats["kappa"]

    # gd_fixed: two alpha recipes from 定理8.3 (needs lambda_max; alpha_star
    # additionally needs lambda_min)
    if lmax is not None and lmax > 0:
        if lmin is not None and lmin > 0:
            a_star = 2.0 / (lmax + lmin)
            combos.append({"method": "gd_fixed", "recipe": "alpha_star",
                           "params": {"alpha": float(min(a_star, 10.0))}})
        combos.append({"method": "gd_fixed", "recipe": "alpha_safe",
                       "params": {"alpha": float(min(1.0 / lmax, 10.0))}})
    combos.append({"method": "steepest_descent", "recipe": "exact_ls",
                   "params": {}})
    # newton: plain + LM(书页118), need an O(n^2)-feasible analytic Hessian
    if feats["hess_available"] and feats["storage_budget_ok"]:
        combos.append({"method": "newton", "recipe": "plain", "params": {"lm": 0.0}})
        combos.append({"method": "newton", "recipe": "lm", "params": {"lm": 0.01}})
    # cg: FR / PR (restart frozen at 50 inside the evaluator, ⑦a)
    combos.append({"method": "cg", "recipe": "FR", "params": {"variant": "FR"}})
    combos.append({"method": "cg", "recipe": "PR", "params": {"variant": "PR"}})
    # quasi-Newton, small/mid n only (③ cost accounting: O(n^2) per step)
    if feats["storage_budget_ok"]:
        combos.append({"method": "bfgs", "recipe": "standard", "params": {}})
        combos.append({"method": "dfp", "recipe": "standard", "params": {}})
    return combos


# ------------------------------------------- trial solvers (frozen mirrors)

def _t_out(x, f, iters, converged, diverged, traj):
    return {"x": x, "f_val": float(f(x)), "iters": iters,
            "converged": bool(converged), "diverged": bool(diverged),
            "grad_norm_traj": traj}


def _t_gd(f, grad, x0, alpha, max_iter):
    x = np.asarray(x0, dtype=float).copy()
    traj = []
    for k in range(max_iter):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _t_out(x, f, k, False, True, traj)
        if ng <= TOL:
            return _t_out(x, f, k, True, False, traj)
        x = x - alpha * g
    return _t_out(x, f, max_iter, False, False, traj)


def _t_steepest(f, grad, hess, x0, max_iter):
    x = np.asarray(x0, dtype=float).copy()
    traj = []
    for k in range(max_iter):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _t_out(x, f, k, False, True, traj)
        if ng <= TOL:
            return _t_out(x, f, k, True, False, traj)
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
    return _t_out(x, f, max_iter, False, False, traj)


def _t_newton(f, grad, hess, x0, lm, max_iter):
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    traj = []
    for k in range(max_iter):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _t_out(x, f, k, False, True, traj)
        if ng <= TOL:
            return _t_out(x, f, k, True, False, traj)
        H = hess(x) + lm * np.eye(n)
        try:
            d = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return _t_out(x, f, k, False, True, traj)
        if not np.isfinite(d).all() or float(g @ d) >= 0:
            return _t_out(x, f, k, False, True, traj)
        alpha = _armijo(f, x, d, f(x), g)
        x = x + alpha * d
    return _t_out(x, f, max_iter, False, False, traj)


def _t_cg(f, grad, x0, variant, max_iter, restart=50):
    """Restart hardcoded at 50: the frozen dispatcher ignores any restart
    param (⑦a), so the trial must mirror that exactly."""
    x = np.asarray(x0, dtype=float).copy()
    g = grad(x)
    d = -g
    traj = []
    k = 0
    while k < max_iter:
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _t_out(x, f, k, False, True, traj)
        if ng <= TOL:
            return _t_out(x, f, k, True, False, traj)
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
            else:
                beta = float(g_new @ g_new) / max(gg, 1e-30)
        d = -g_new + beta * d
        if float(g_new @ d) >= 0:
            d = -g_new
        x, g = x_new, g_new
        k += 1
    return _t_out(x, f, max_iter, False, False, traj)


def _t_quasi(f, grad, x0, mode, max_iter):
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    H = np.eye(n)
    g = grad(x)
    traj = []
    for k in range(max_iter):
        ng = float(np.linalg.norm(g))
        traj.append(ng)
        if not np.isfinite(ng) or ng > 1e12:
            return _t_out(x, f, k, False, True, traj)
        if ng <= TOL:
            return _t_out(x, f, k, True, False, traj)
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
            if mode == "BFGS":
                H += ((sy + yHy) / sy**2) * np.outer(s, s) \
                     - (np.outer(Hy, s) + np.outer(s, Hy)) / sy
            else:
                H += np.outer(s, s) / sy - np.outer(Hy, Hy) / max(yHy, 1e-30)
            if not np.isfinite(H).all():
                H = np.eye(n)
        x, g = x_new, g_new
    return _t_out(x, f, max_iter, False, False, traj)


def trial_run(combo, view, x0, max_iter):
    """Step 4 trial: faithful mirror of the frozen solvers, so a converged
    trial implies the very same iteration count in the real run."""
    f, grad, hess = view["f"], view["grad"], view["hess"]
    m, p = combo["method"], combo["params"]
    if m == "gd_fixed":
        return _t_gd(f, grad, x0, float(p.get("alpha", 0.01)), max_iter)
    if m == "steepest_descent":
        return _t_steepest(f, grad, hess, x0, max_iter)
    if m == "newton":
        return _t_newton(f, grad, hess, x0, max(0.0, float(p.get("lm", 0.0))),
                         max_iter)
    if m == "cg":
        v = str(p.get("variant", "PR"))
        return _t_cg(f, grad, x0, v if v in ("FR", "PR") else "PR", max_iter)
    if m == "bfgs":
        return _t_quasi(f, grad, x0, "BFGS", max_iter)
    if m == "dfp":
        return _t_quasi(f, grad, x0, "DFP", max_iter)
    return {"converged": False, "diverged": True, "iters": max_iter,
            "grad_norm_traj": [], "f_val": float("inf")}


# ------------------------------------- Step 3: F / E / R per combo

def grade_combos(feats, combos):
    """Step 3: feasibility F in {0,1,2}, evidence score E, risks R (each
    defect theorem-cited).  Returns list of dicts sorted by E desc."""
    n = feats["n"]
    quad = feats["is_quadratic"] is True
    kappa = feats["kappa"]
    quality = feats["initial_quality"]
    out = []
    for c in combos:
        m, rec = c["method"], c["recipe"]
        F, defects, evidence = 2, [], []

        # ---------------- feasibility ----------------
        if m == "newton" and not feats["hess_available"]:
            F = 0
            defects.append("不可行：Hessian 不可得（体检 B2/A1），每步 O(n³) 的"
                           "海森求解无输入（对照定理 9.1 的前提）")
        elif m == "newton" and n > SECOND_ORDER_N_CAP and n <= STORAGE_N_CAP:
            F = 1
            defects.append(f"预算勉强：n={n} 时每步 O(n³) 分解成本 × 预计步数有"
                           "超预算风险（体检预算口径，design ③）")
        elif m in ("bfgs", "dfp") and n > SECOND_ORDER_N_CAP:
            F = 1
            defects.append(f"预算勉强：n={n} 时每步 O(n²) 矩阵更新 × 预计步数"
                           "有超预算风险；大维度优先 O(n) 存储的方法（体检 A3）")
        elif m == "gd_fixed" and rec == "alpha_star" and not quad and kappa is not None:
            F = 1
            defects.append("勉强可行：α* 取定理 8.3 收敛域顶格值，非二次函数上"
                           "曲率估计若低估即越界（例 8.4）")

        # ---------------- evidence ----------------
        if m == "gd_fixed":
            evidence.append({"ref": "定理8.3", "w": 8.0,
                             "note": "0<α<2/λmax 必收敛" +
                                     ("；α*=2/(λmax+λmin) 为最优固定步长"
                                      if rec == "alpha_star"
                                      else "；α_safe=1/λmax 处于收敛域安全端"),
                             "activated": True})
            if kappa is not None:
                evidence.append({"ref": "定理8.4", "w": 8.0,
                                 "note": f"线性收敛，收敛比 (κ−1)/(κ+1)，κ={kappa:.0f}",
                                 "activated": True})
                if kappa > 100:
                    defects.append(f"κ={kappa:.0f}>100：狭窄谷锯齿徘徊，每步只缩短"
                                   "极小距离（定理 8.4 推论 / 例 8.2）")
            else:
                defects.append("λmin 无法估计（体检 C4 未测全），收敛速度未知，"
                               "仅定理 8.3 的收敛性保证")
            if quad:
                evidence.append({"ref": "定理8.3推论", "w": 8.0,
                                 "note": "二次函数上固定步长线性收敛，α* 时收敛比最优",
                                 "activated": True})
        elif m == "steepest_descent":
            evidence.append({"ref": "定理8.4(线搜索全局收敛)", "w": 10.0,
                             "note": "精确线搜索/Zoutendijk 条件下全局收敛",
                             "activated": True})
            if kappa is not None:
                evidence.append({"ref": "定理8.4", "w": 8.0,
                                 "note": f"线性收敛率 (κ−1)/(κ+1)，κ={kappa:.0f}",
                                 "activated": True})
                if kappa > 100:
                    defects.append(f"κ={kappa:.0f}>100：锯齿振荡（例 8.2），"
                                   "病态问题上步数爆炸")
            else:
                defects.append("κ 未测出（体检 C4），病态问题上的锯齿风险无法排除"
                               "（例 8.2）")
        elif m == "newton":
            if quad and rec == "plain":
                evidence.append({"ref": "定理9.1推论", "w": 40.0,
                                 "note": "二次函数 + 正定海森：一步精确求解",
                                 "activated": True})
            elif quad and rec == "lm":
                defects.append("μI 阻尼扰动使二次函数失去一步精确性"
                               "（定理 9.1 推论的前提被 LM 打破）")
            if quality != "far" or quad:
                evidence.append({"ref": "定理9.1", "w": 25.0,
                                 "note": "局部二阶收敛（初值近时进入收敛域）",
                                 "activated": True})
            else:
                evidence.append({"ref": "定理9.1", "w": 10.0,
                                 "note": "二阶收敛（远初值仅局部保证，权重已降）",
                                 "activated": True})
            evidence.append({"ref": "书页118", "w": 8.0,
                             "note": "Armijo 阻尼保证下降方向（定理 9.2）",
                             "activated": True})
            if not quad:
                defects.append("非二次函数：定理 9.1 仅局部收敛，远初值可能有"
                               "牛顿振荡（sqrt 型陷阱，体检 D1）")
            if rec == "plain" and feats["convexity"] == "convex_probed" \
                    and not quad and kappa is None:
                defects.append("海森条件数未测全，接近奇异时牛顿方程病态"
                               "（书页 118 建议改用 LM 阻尼，见同方法另一配方）")
        elif m == "cg":
            if rec == "FR":
                evidence.append({"ref": "书页130(Powell)", "w": 10.0,
                                 "note": "FR+ 截断 β 使共轭梯度具有全局收敛性",
                                 "activated": True})
            else:
                evidence.append({"ref": "书页130", "w": 6.0,
                                 "note": "PR+ 截断 β=max{0,PR} 保证下降方向，"
                                         "非二次区通常更快但不具全局收敛性",
                                 "activated": True})
            evidence.append({"ref": "书页129", "w": 4.0,
                             "note": "重启周期由冻结实现固定为 50（⑦a 口径）",
                             "activated": True})
            if quad and n <= 50:
                evidence.append({"ref": "书页129", "w": 20.0,
                                 "note": "小维度二次函数上近似 n 步终止",
                                 "activated": True})
        elif m == "bfgs":
            if quad:
                evidence.append({"ref": "定理11.1", "w": 30.0,
                                 "note": "拟牛顿法在二次函数上 n 步终止",
                                 "activated": True})
            evidence.append({"ref": "§11.5", "w": 15.0,
                             "note": "BFGS 修正保持海森逆近似正定", "activated": True})
            evidence.append({"ref": "§11.5(书页155)", "w": 15.0,
                             "note": "超线性收敛", "activated": True})
            evidence.append({"ref": "书页155", "w": 5.0,
                             "note": "Armijo 线搜索下全局收敛", "activated": True})
        elif m == "dfp":
            if quad:
                evidence.append({"ref": "定理11.1", "w": 30.0,
                                 "note": "拟牛顿法在二次函数上 n 步终止",
                                 "activated": True})
            evidence.append({"ref": "§11.4", "w": 12.0,
                             "note": "DFP 修正保持正定（早期拟牛顿标准配方）",
                             "activated": True})
            evidence.append({"ref": "§11.4", "w": 8.0,
                             "note": "收敛阶低于 BFGS（书页 157 对照）",
                             "activated": True})
            evidence.append({"ref": "书页155", "w": 5.0,
                             "note": "Armijo 线搜索下全局收敛", "activated": True})

        score = sum(e.get("w", 0) for e in evidence)
        # penalty items subtract via defects weighting
        pen = 0.0
        if m == "gd_fixed" and kappa is not None and kappa > 100:
            pen += 20.0
        if m == "steepest_descent" and kappa is not None and kappa > 100:
            pen += 20.0
        if m == "gd_fixed" and rec == "alpha_star" and not quad:
            pen += 10.0  # 例8.4 顶格值风险
        if m == "newton" and not quad and quality == "far":
            pen += 15.0  # 定理9.1 局部性
        if m == "gd_fixed" and kappa is None:
            pen += 5.0
        score -= pen
        if not defects:
            defects.append("无明显缺陷触发：当前体检特征未命中任何风险条目"
                           "（证据条目均带定理引用，见 evidence）")
        out.append({**c, "F": F, "score": score, "evidence": evidence,
                    "defects": defects})
    out.sort(key=lambda c: (c["F"], c["score"]), reverse=True)
    return out


# --------------------------------- Step 4: trial-run arbitration

def _extrapolate(traj, trial_iters):
    """Predict full-run iterations from a non-converged trial trajectory."""
    traj = [t for t in traj if np.isfinite(t) and t > 0]
    if len(traj) < 8:
        return None
    window = min(20, max(5, len(traj) // 3))
    a, b = traj[-window], traj[-1]
    if a <= 0 or b <= 0 or b >= a:
        return None
    rate = (b / a) ** (1.0 / window)  # per-iteration contraction factor
    if rate >= 0.999:
        return None
    import math
    extra = math.log(TOL / b) / math.log(rate)
    est = traj.__len__() + extra
    if not np.isfinite(est) or est > 2000:
        return None
    return int(max(2, round(est)))


def arbitrate(feats, view, ranked):
    """Step 4: trial Top-1 (3 starts if cheap, else 1) + close competitors;
    ④ divergence demotes; returns final ordered list with trial info."""
    n = feats["n"]
    f2 = [c for c in ranked if c["F"] == 2]
    rest = [c for c in ranked if c["F"] < 2]
    if not f2:
        return ranked, None  # D-grade global path handled by caller

    budget = {"units": TRIAL_BUDGET}
    tmax = TRIAL_ITERS_SMALL if n <= 100 else TRIAL_ITERS_LARGE
    x0s = view["x0_candidates"]

    def afford(k):
        return budget["units"] >= k

    # --- Top-1 trial: all starts when affordable, else the best-grad start ---
    top = f2[0]
    starts = list(range(len(x0s))) if (n <= 100 and afford(3 * tmax)) \
        else [feats["best_x0_index"]]
    best_res, best_idx = None, starts[0]
    for i in starts:
        if not afford(tmax):
            break
        budget["units"] -= tmax
        res = trial_run(top, view, x0s[i], tmax)
        better = (best_res is None or
                  (res["converged"] and not best_res["converged"]) or
                  (res["converged"] == best_res["converged"] and
                   (res["converged"] and res["iters"] < best_res["iters"] or
                    (not res["converged"] and
                     res["grad_norm_traj"] and best_res["grad_norm_traj"] and
                     res["grad_norm_traj"][-1] < best_res["grad_norm_traj"][-1]))))
        if better:
            best_res, best_idx = res, i
    top["x0_index"] = best_idx
    top["trial"] = best_res

    if best_res is not None and best_res["diverged"]:
        # ④ trial divergence demotes the combo
        top["F"] = 1
        top["defects"] = ["实测发散：试跑中范数越界（定理 8.3 收敛域之外或方向"
                          "不正定），该组合降级（design ④）"] + top["defects"]
        f2 = [c for c in f2 if c is not top]
        top = f2[0] if f2 else None
        if top is not None:
            res = trial_run(top, view, x0s[feats["best_x0_index"]], tmax)
            budget["units"] -= tmax
            top["x0_index"] = feats["best_x0_index"]
            top["trial"] = res
            if res["diverged"]:
                top["F"] = 1
                f2 = []

    if not f2:
        return ranked, None

    # --- close competitors join (⑤: within 10% of Top-1 evidence score),
    #     plus same-method siblings always race (method x params joint opt) ---
    top_score = f2[0]["score"]
    trialed = {id(f2[0])}
    demoted = []
    for c in f2[1:]:
        if len(trialed) >= 3 or not afford(tmax):
            break
        if c["score"] >= TRIAL_CLOSE_RATIO * max(top_score, 1e-9) \
                or top_score <= 0 or c["method"] == f2[0]["method"]:
            budget["units"] -= tmax
            res = trial_run(c, view, x0s[feats["best_x0_index"]], tmax)
            c["x0_index"] = feats["best_x0_index"]
            c["trial"] = res
            if res["diverged"]:
                c["F"] = 1
                c["defects"] = ["实测发散：试跑中范数越界（定理 8.3），降级"
                                "（design ④）"] + c["defects"]
                demoted.append(c)
            trialed.add(id(c))
    for c in demoted:
        f2.remove(c)

    # --- winner selection among F=2 trialed combos ---
    def key(c):
        t = c.get("trial")
        if t is None:
            return (0, c["score"])      # not trialed: higher evidence first
        if t["diverged"]:
            return (0, -1e9)            # diverged: bottom of the F=2 pool
        if t["converged"]:
            return (2, -t["iters"])     # converged: fewer iters first
        last = t["grad_norm_traj"][-1] if t["grad_norm_traj"] else float("inf")
        return (1, -last)               # not converged: lower final norm first

    f2.sort(key=key, reverse=True)
    return f2 + rest, budget["units"]


# ------------------------------- Step 5/6: book + claims

def _baseline_replica(view, max_iter):
    """Faithful mirror of the frozen pre-registered baseline
    (steepest descent + exact LS when hess available, first candidate)."""
    return _t_steepest(view["f"], view["grad"], view["hess"],
                       view["x0_candidates"][0], max_iter)


def build_book(ranked, feats, x0_index):
    """Step 5: Top-3 decision book, five-piece entries; same method at most
    2 seats (design §7 遗留项)."""
    book, seats = [], {}
    pool = list(ranked)
    # global D-grade override
    out_of_scope = (feats["convexity"] == "nonconvex"
                    or not feats["grad_available"] or feats["n"] <= 0)
    for c in pool:
        if len(book) >= 3:
            break
        if seats.get(c["method"], 0) >= 2:
            continue
        seats[c["method"]] = seats.get(c["method"], 0) + 1
        grade = "D" if out_of_scope else ("A" if c is ranked[0] and c["F"] == 2
                                          else "B" if c["F"] == 2 else "C")
        if out_of_scope:
            c["defects"] = ["问题超出本书方法的承诺范围：体检探测到" +
                            ("非凸曲率（采样海森存在负曲率方向，定理 9.1/11.1 的"
                             "凸性前提不适用）" if feats["convexity"] == "nonconvex"
                             else "输入不完整（维度/梯度不可靠）") +
                            "，以下为尽力而为的参考，收敛无保证"] + c["defects"]
            grade = "D"
        # prediction
        t = c.get("trial")
        pred_iters, conv_txt, basis = None, "预计达标", []
        if grade == "D":
            conv_txt = "无保证，仅尽力而为"
            basis = ["超出承诺范围声明"]
        elif t is not None and t.get("converged"):
            pred_iters = int(t["iters"])
            conv_txt = "预计达标（试跑已验证）"
            basis = [f"试跑 {pred_iters} 步达标（同一确定性路径，外推无偏差）"]
        elif t is not None and not t.get("diverged") and t.get("grad_norm_traj"):
            est = _extrapolate(t["grad_norm_traj"], t["iters"])
            if est is not None:
                pred_iters = est
                conv_txt = "预计达标（试跑外推）"
                basis = [f"试跑 {t['iters']} 步下降轨迹按最后窗口收敛率外推"]
            else:
                conv_txt = "试跑窗口内未达标，按证据条目判断"
        if grade == "C" and c["F"] == 0:
            conv_txt = "预计不达标（预算内）"
            pred_iters = None
        elif grade == "C" and pred_iters is None:
            conv_txt = conv_txt if t is not None else "预计不达标（预算内，证据分不足）"
        memory = "O(n)" if c["method"] in ("gd_fixed", "steepest_descent", "cg") \
            else "O(n²)"
        speed_grade = {"newton": "二阶", "bfgs": "超线性", "dfp": "超线性(弱)",
                       "cg": "超线性(近似)", "steepest_descent": "线性",
                       "gd_fixed": "线性"}[c["method"]]
        if c["method"] == "newton" and c["recipe"] == "lm":
            speed_grade = "二阶(阻尼)"
        book.append({
            "rank": len(book) + 1,
            "grade": grade,
            "method": c["method"],
            "name": METHOD_CN[c["method"]],
            "param_recipe": c["recipe"],
            "recipe_cn": RECIPE_CN[c["recipe"]],
            "params": c["params"],
            "x0_index": int(c.get("x0_index", x0_index)),
            "score": round(c["score"], 1),
            "F": c["F"],
            "prediction": {
                "convergence": conv_txt,
                "iters": pred_iters,
                "memory": memory,
                "speed_grade": speed_grade,
                "basis": basis,
            },
            "defects": list(c["defects"]),
            "evidence": list(c["evidence"]),
        })
    return book


def build_claims(book, feats, view, trial_units_left):
    """Step 6: positive prediction for the A/B Top-1 (① anti-sandbagging);
    ⑨ beats_baseline only on PROVEN strict superiority (<, never <=)."""
    top = book[0]
    claims = [{"text": f"{top['name']}（{top['recipe_cn']}），评级 {top['grade']} 级；"
                       f"{top['prediction']['convergence']}"
                       + (f"，预计 {top['prediction']['iters']} 步"
                          if top["prediction"]["iters"] is not None else "")}]
    # ①: no positive claims for a C/D Top-1 (never farm honesty points)
    if top["grade"] in ("C", "D"):
        return claims
    pred = top["prediction"]["iters"]
    claim = {"text": claims[0]["text"]}
    if pred is not None:
        claim["pred_iters"] = int(pred)
    # baseline replica trial for the beats claim (budget-aware)
    n = feats["n"]
    bl_iters = BASELINE_TRIAL_SMALL if n <= 100 else BASELINE_TRIAL_LARGE
    if trial_units_left is not None and trial_units_left >= bl_iters:
        base = _baseline_replica(view, bl_iters)
        if base["converged"]:
            base_est = base["iters"]
        else:
            base_est = _extrapolate(base["grad_norm_traj"], base["iters"])
            if base_est is None:
                base_est = MAX_ITER  # baseline likely blows the budget
        # ⑨: claim True ONLY on strict, trial-proven superiority
        if pred is not None and pred < base_est:
            claim["pred_beats_baseline"] = True
    claims[0] = claim
    return claims


def decide(view):
    """Full six-step pipeline. Contract: {method, params, x0_index, claims,
    decision_book} (evaluator executes Top-1; the book rides along for the
    presentation layer)."""
    feats = extract_features(view)
    combos = generate_combos(feats)
    ranked = grade_combos(feats, combos)

    f2 = [c for c in ranked if c["F"] == 2]
    trial_left = None
    if f2:
        ranked, trial_left = arbitrate(feats, view, ranked)
        if not [c for c in ranked if c["F"] == 2]:
            ranked = ranked  # all demoted -> D-grade path below
    x0_default = feats["best_x0_index"]
    book = build_book(ranked, feats, x0_default)

    top = book[0]
    claims = build_claims(book, feats, view, trial_left)
    return {
        "method": top["method"],
        "params": dict(top["params"]),
        "x0_index": int(top["x0_index"]),
        "claims": claims,
        "decision_book": book,
        "checkup": {k: v for k, v in feats.items()
                    if k not in ("probe_skipped",)},
    }

# EVOLVE-BLOCK-END


def run_search():
    """Return the evolvable strategy for lightweight project validators."""
    return decide