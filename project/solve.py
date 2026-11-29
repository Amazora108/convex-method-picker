"""solve.py - one-stop entry for the convex method picker (design-v3 §6).

User input : a multivariate function as an expression string, e.g.
             "0.5*(x-1)**2 + 3*(y+2)**2"  or  "x**4 + 2*y**2 + x*y"
Output     : checkup (22 features) -> Top-3 decision book (grades/defects/
             theorem evidence) -> Top-1 executed for real -> reconciliation
             against the pre-registered baseline.

Safety: the expression is parsed with `ast` and restricted to a whitelist of
arithmetic nodes and math functions - no attribute access, no names beyond
the user's variables and the safe table.  Derivatives are numerical
(central differences), so `deriv_mode` in the checkup reads "numeric".

Run:
    python solve.py "0.5*(x-1)**2 + 3*(y+2)**2"
    python solve.py "x**4/4 + 2*y**2 + x*y" --x0 "[2, 2]"
    python solve.py --demo
"""

import argparse
import ast
import io
import json
import math
import sys

import numpy as np

import evaluator as ev
import initial_program as ip

# ------------------------------------------------------------ safe parser

SAFE_FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "log": math.log, "log1p": math.log1p, "log2": math.log2,
    "log10": math.log10, "sqrt": math.sqrt, "hypot": math.hypot,
    "abs": abs, "fabs": math.fabs, "pow": pow, "min": min, "max": max,
}
SAFE_CONSTS = {"pi": math.pi, "e": math.e}
MAX_VARS = 8

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
    ast.Load,
)


def parse_expression(expr):
    """Parse an expression string -> (vars, scalar fn of dict). Raises
    ValueError on anything outside the whitelist."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误: {exc}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"表达式包含不允许的成分: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCS:
                raise ValueError(f"不支持的函数调用: {getattr(node.func, 'id', '?')}")
            if node.keywords:
                raise ValueError("不允许关键字参数")
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ValueError("只允许数字常量")
        if isinstance(node, ast.Name) and node.id not in SAFE_FUNCS \
                and node.id not in SAFE_CONSTS:
            if len(node.id) > 3 or not node.id.isalpha():
                raise ValueError(f"可疑变量名: {node.id}")
    vars_found = sorted({n.id for n in ast.walk(tree)
                         if isinstance(n, ast.Name)
                         and n.id not in SAFE_FUNCS and n.id not in SAFE_CONSTS})
    if not vars_found:
        raise ValueError("表达式中没有找到变量")
    if len(vars_found) > MAX_VARS:
        raise ValueError(f"变量数超过上限 {MAX_VARS}: {vars_found}")
    code = compile(tree, "<expr>", "eval")
    env = dict(SAFE_FUNCS)
    env.update(SAFE_CONSTS)

    def f(x):
        vals = {v: float(x[i]) for i, v in enumerate(vars_found)}
        env.update(vals)
        return float(eval(code, {"__builtins__": {}}, env))

    return vars_found, f


def numeric_grad(f, x, eps=1e-6):
    g = np.zeros(len(x))
    for i in range(len(x)):
        dx = eps * (1.0 + abs(float(x[i])))
        xp, xm = x.copy(), x.copy()
        xp[i] += dx
        xm[i] -= dx
        g[i] = (f(xp) - f(xm)) / (2.0 * dx)
    return g


def numeric_hess(f, x, eps=1e-4):
    """Central-difference Hessian: O(n^2) gradient calls (small n only)."""
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        dxi = eps * (1.0 + abs(float(x[i])))
        xp, xm = x.copy(), x.copy()
        xp[i] += dxi
        xm[i] -= dxi
        gp, gm = numeric_grad(f, xp, eps), numeric_grad(f, xm, eps)
        H[:, i] = (gp - gm) / (2.0 * dxi)
    return 0.5 * (H + H.T)


# ------------------------------------------------------------------ main

def solve(expr, x0=None, quiet=False):
    vars_found, f = parse_expression(expr)
    n = len(vars_found)
    if x0 is None:
        x0 = [1.0] * n
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (n,):
        raise ValueError(f"初值维度 {x0.shape} 与变量数 {n} 不符")

    def grad(x):
        return numeric_grad(f, x)

    def hess(x):
        return numeric_hess(f, x)

    # three initial-point candidates: given, perturbed+, perturbed-
    scale = max(1.0, float(np.linalg.norm(x0)))
    rng = np.random.default_rng(0)
    x0_candidates = [x0, x0 + 0.5 * scale * rng.standard_normal(n),
                     x0 - 0.1 * scale * rng.standard_normal(n)]

    problem = {"name": f"user_expr(n={n})", "n": n, "f": f, "grad": grad,
               "hess": hess, "x0_candidates": x0_candidates, "f_star": None,
               "x_star": None}
    view = ev.view_for_decider(problem)
    view["grad"] = grad  # numeric derivatives explicitly marked
    decision = ip.decide(view)
    # mark numeric derivation in the checkup for honesty
    decision["checkup"]["deriv_mode"] = "numeric"

    res = ev.run_decision(problem, decision)
    base = ev.run_baseline(problem)

    report = {
        "expr": expr,
        "variables": vars_found,
        "x0": x0.tolist(),
        "method": decision["method"],
        "params": decision["params"],
        "x0_index": decision["x0_index"],
        "decision_book": decision["decision_book"],
        "checkup": decision["checkup"],
        "claims": decision["claims"],
        "run": {"converged": res["converged"], "iters": res["iters"],
                "f_val": res["f_val"], "diverged": res["diverged"]},
        "baseline": {"converged": base["converged"], "iters": base["iters"],
                     "f_val": base["f_val"]},
    }
    if not quiet:
        print(format_report(report))
    return report


def format_report(r):
    out = io.StringIO()
    w = out.write
    w("=" * 64 + "\n  无约束优化方法选型器 · v3.1 六步流水线\n")
    w("=" * 64 + "\n")
    w(f"输入函数 : f({','.join(r['variables'])}) = {r['expr']}\n")
    w(f"初值     : {r['x0']}\n\n")

    c = r["checkup"]
    w("【Step 1 · 体检单】22 项特征（节选）\n")
    w(f"  规模: n={c['n']} ({c['n_class']}), 存储预算{'可行' if c['storage_budget_ok'] else '超限'}\n")
    w(f"  导数: 梯度{'可得' if c['grad_available'] else '不可得'}(数值差分), "
      f"海森{'可得' if c['hess_available'] else '不可得'}\n")
    w(f"  曲率: λmax={c['lambda_max'] and round(c['lambda_max'], 4)}, "
      f"λmin={c['lambda_min'] and round(c['lambda_min'], 4)}, "
      f"κ={c['kappa'] and round(c['kappa'], 1)} ({c['kappa_class']}), "
      f"二次性={c['is_quadratic']}, 凸性={c['convexity']}\n")
    w(f"  初值: ||grad||={c['initial_grad_norm']:.2e} ({c['initial_quality']}), "
      f"体检成本 {c['probe_cost']}/{ip.PROBE_BUDGET} 单位\n\n")

    w("【Step 2-4 · 组合竞技场 → Top-3 决策书】\n")
    for b in r["decision_book"]:
        w(f"\n  #{b['rank']} [{b['grade']} 级] {b['name']} · {b['recipe_cn']}")
        w(f"\n      params={b['params']}  x0_index={b['x0_index']}  证据分={b['score']}  可行性 F={b['F']}")
        p = b["prediction"]
        w(f"\n      预测: {p['convergence']}"
          + (f", ~{p['iters']} 步" if p["iters"] is not None else "")
          + f", 存储 {p['memory']}, 速度等级 {p['speed_grade']}")
        for basis in p["basis"]:
            w(f"\n        · {basis}")
        w("\n      缺陷声明:")
        for d in b["defects"]:
            w(f"\n        ! {d}")
        ev_ = [e for e in b["evidence"] if e.get("activated")]
        if ev_:
            w("\n      定理证据:")
            for e in ev_:
                w(f"\n        ✓ [{e['ref']}] {e['note']}")
    w("\n\n" + "=" * 64 + "\n【Step 6 · 执行 Top-1 + 对账】\n")
    run, base = r["run"], r["baseline"]
    w(f"  实跑: {'收敛' if run['converged'] else '未收敛'}，{run['iters']} 步，"
      f"f(x)={run['f_val']:.6e}\n")
    if base["converged"]:
        w(f"  基线(最速下降+精确线搜索): 收敛，{base['iters']} 步 "
          f"→ 加速 {base['iters'] / max(run['iters'], 1):.1f}×\n")
    else:
        w(f"  基线: 预算内未达标 → Top-1 反超（基线失败题）\n")
    for cl in r["claims"]:
        w(f"  claim: {cl.get('text','')}")
        checks = []
        if cl.get("pred_iters") is not None:
            ok = run["converged"] and 0.5 * cl["pred_iters"] <= run["iters"] \
                <= 1.5 * max(cl["pred_iters"], 1)
            checks.append(f"步数预测 {'兑现' if ok else '未兑现'}"
                          f"(预测 {cl['pred_iters']}, 实际 {run['iters']})")
        if "pred_beats_baseline" in cl:
            if run["converged"] and not base["converged"]:
                ok = cl["pred_beats_baseline"]
            elif run["converged"] and base["converged"]:
                ok = cl["pred_beats_baseline"] == (run["iters"] < base["iters"])
            else:
                ok = not cl["pred_beats_baseline"]
            checks.append(f"超基线预测 {'兑现' if ok else '未兑现'}")
        for ck in checks:
            w(f"    · {ck}")
    w("=" * 64)
    return out.getvalue()


def _demo():
    print(">>> 示例 1：病态二次函数（κ=1000）")
    solve("0.5*(x-1)**2 + 1000*(y+2)**2", x0=[5, 5])
    print()
    print(">>> 示例 2：sqrt 型陷阱（牛顿远初值振荡风险）")
    solve("sqrt(1 + (x-1)**2 + (y-1)**2) + 0.1*((x-1)**2 + (y-1)**2)",
          x0=[30, 30])


if __name__ == "__main__":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    ap = argparse.ArgumentParser(description="无约束优化方法选型 · 一站式入口")
    ap.add_argument("expr", nargs="?", help="函数表达式，如 \"0.5*(x-1)**2 + (y+2)**2\"")
    ap.add_argument("--x0", default=None, help='初值 JSON，如 "[2, 2]"')
    ap.add_argument("--demo", action="store_true", help="运行内置示例")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    a = ap.parse_args()
    if a.demo:
        _demo()
    elif a.expr:
        x0 = json.loads(a.x0) if a.x0 else None
        rep = solve(a.expr, x0=x0, quiet=a.json)
        if a.json:
            def _clean(o):
                if isinstance(o, dict):
                    return {k: _clean(v) for k, v in o.items()}
                if isinstance(o, list):
                    return [_clean(v) for v in o]
                if isinstance(o, float) and not math.isfinite(o):
                    return None
                if isinstance(o, (np.floating, np.integer)):
                    return o.item()
                return o
            print(json.dumps(_clean(rep), ensure_ascii=False, indent=2,
                             default=str))
    else:
        ap.print_help()