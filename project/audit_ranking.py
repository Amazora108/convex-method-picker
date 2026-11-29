"""audit_ranking.py - ranking audit (design-v3 §4, RSI new target).

For every public problem: take the Top-3 decision book, actually run the
feasible (F=2) entries with the frozen solvers, and check whether the
Top-1 recommendation was truly the best of the book.  Two error classes:

  * recipe_error : a sibling combo of the SAME method was actually faster
                   -> the method was right, the parameter recipe was wrong
  * method_error : a DIFFERENT method was actually faster

The recipe/method split is only possible because v3 ranks method x parameter
combos, not bare methods.

Run:  python audit_ranking.py [--limit N]
"""

import argparse
import io
import sys

import numpy as np

import evaluator as ev
from problems import get_public_problems, view_for_decider
import initial_program as ip


def audit(limit=None):
    problems = get_public_problems()
    if limit:
        problems = problems[:limit]
    rows = []
    n_method_err = n_recipe_err = 0
    for bucket, prob in problems:
        view = view_for_decider(prob)
        d = ip.decide(view)
        book = d["decision_book"]
        entries = [b for b in book if b["F"] == 2]
        if len(entries) < 2:
            continue
        actual = []
        for b in entries:
            res = ev.run_decision(
                prob, {"method": b["method"], "params": b["params"],
                       "x0_index": b["x0_index"]})
            iters = res["iters"] if res["converged"] else 10**9
            actual.append((b, iters, res))
        actual.sort(key=lambda t: t[1])
        best = actual[0]
        top = actual[0][0]["rank"] == 1 and entries[0]["rank"] == 1 \
            and best[0]["rank"] == 1
        # Top-1 entry is `rank==1`; find its actual iters
        top_entry = next(t for t in actual if t[0]["rank"] == 1)
        if top_entry[1] <= best[1]:
            verdict = "correct"
        elif best[0]["method"] == top_entry[0]["method"]:
            verdict = "recipe_error"
            n_recipe_err += 1
        else:
            verdict = "method_error"
            n_method_err += 1
        rows.append({
            "bucket": bucket, "name": prob["name"], "n": prob["n"],
            "verdict": verdict,
            "top": f"{top_entry[0]['method']}/{top_entry[0]['param_recipe']}"
                   f"={top_entry[1] if top_entry[1] < 10**9 else 'nc'}",
            "best": f"{best[0]['method']}/{best[0]['param_recipe']}"
                    f"={best[1] if best[1] < 10**9 else 'nc'}",
        })

    n_total = len(rows)
    n_ok = sum(1 for r in rows if r["verdict"] == "correct")
    print("=" * 66)
    print("  错序率审计（Top-1 是否真是书内可行组合的实测最优）")
    print("=" * 66)
    for r in rows:
        flag = "OK " if r["verdict"] == "correct" else ">>> "
        print(f"  {flag}{r['bucket']:<17} n={r['n']:<4} top[{r['top']:<22}] "
              f"best[{r['best']:<22}] {r['verdict']}")
    print("-" * 66)
    print(f"  书内最优率: {n_ok}/{n_total} = {n_ok / max(n_total, 1):.1%}")
    print(f"  配方选错 (recipe_error): {n_recipe_err}")
    print(f"  方法选错 (method_error): {n_method_err}")
    print("  注：错序不影响五项评分（考官只执行 Top-1 并与基线比），")
    print("      但它是 RSI 演化的直接优化目标（design-v3 §4）。")
    return {"total": n_total, "correct": n_ok,
            "recipe_error": n_recipe_err, "method_error": n_method_err,
            "rows": rows}


if __name__ == "__main__":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    audit(limit=a.limit)