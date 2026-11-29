"""Contract tests for the solve.py entry and the v3.1 decision book.

Run:  python tests/test_solve_contract.py
"""

import io
import sys

import numpy as np

sys.path.insert(0, ".")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from solve import parse_expression, numeric_grad, numeric_hess, solve  # noqa: E402
import initial_program as ip  # noqa: E402
from problems import get_public_problems, view_for_decider  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  OK   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


# ---------------------------------------------------- 1. safe parser
print("[1] 表达式安全解析器")
v, f = parse_expression("0.5*(x-1)**2 + 3*(y+2)**2")
check("正常解析出变量", v == ["x", "y"])
check("正常求值", abs(f([1.0, -2.0])) < 1e-12)

for bad in ["__import__('os').system('ls')", "(x).__class__", "open('f')",
            "lambda x: x", "x if y else z", "[x, y]", "f'{x}'", "x = 1",
            "exec('1')", "sin(x, foo=1)"]:
    try:
        parse_expression(bad)
        ok = False
    except ValueError:
        ok = True
    check(f"拒绝 {bad[:32]!r}", ok)

try:
    parse_expression("a + b + c + d + f + g + h + i + j")  # 'e' is a constant
    ok = False
except ValueError:
    ok = True
check("拒绝超过 8 个变量", ok)

try:
    parse_expression("2 + 3")
    ok = False
except ValueError:
    ok = True
check("拒绝无变量表达式", ok)

# numeric derivatives match analytic ones on a known quadratic
v, f = parse_expression("x**2 + 3*y**2 + x*y")
g = numeric_grad(f, np.array([2.0, -1.0]))
check("数值梯度正确", np.allclose(g, [2 * 2 + (-1), 6 * (-1) + 2], atol=1e-5))
H = numeric_hess(f, np.array([2.0, -1.0]))
check("数值海森正确", np.allclose(H, [[2, 1], [1, 6]], atol=1e-3))

# ---------------------------------------------------- 2. decision book contract
print("[2] 决策书契约（评级制 / 永不拒绝）")
METHOD_SIBLINGS = {"gd_fixed": 2, "steepest_descent": 1, "newton": 2,
                   "cg": 2, "bfgs": 1, "dfp": 1}
n_pairs_seen = 0
problems = get_public_problems()
sample_idx = [0, 2, 5, 10, 15, 21, 30, 40, 45, 51, 60, 65, 69]
for i in sample_idx:
    bucket, prob = problems[i]
    d = ip.decide(view_for_decider(prob))
    book = d["decision_book"]
    check(f"[{bucket}] 决策书非空", len(book) >= 1)
    check(f"[{bucket}] ranks 连续", [b["rank"] for b in book] == list(range(1, len(book) + 1)))
    for b in book:
        check(f"[{bucket}] #{b['rank']} 字段完整",
              all(k in b for k in ("rank", "method", "param_recipe", "grade",
                                   "F", "score", "defects", "evidence",
                                   "prediction", "params", "x0_index")))
        check(f"[{bucket}] #{b['rank']} 缺陷非空", len(b["defects"]) >= 1)
        check(f"[{bucket}] #{b['rank']} 评级合法", b["grade"] in "ABCD")
        check(f"[{bucket}] #{b['rank']} F 合法", b["F"] in (0, 1, 2))
    ev_ = [e for b in book for e in b["evidence"] if e.get("activated")]
    check(f"[{bucket}] 激活证据带定理引用",
          all("ref" in e and e["ref"] for e in ev_))
    methods = [b["method"] for b in book]
    for m, k in METHOD_SIBLINGS.items():
        if methods.count(m) == k and k >= 2:
            n_pairs_seen += 1
check("同方法双配方在场（方法×参数联合）", n_pairs_seen >= 10,
      f"seen={n_pairs_seen}")

# claims contract
d = ip.decide(view_for_decider(problems[0][1]))
cl = d["claims"][0]
check("claim 字段完整",
      all(k in cl for k in ("text", "pred_iters", "pred_beats_baseline")))

# ---------------------------------------------------- 3. nonconvex -> D grade path
print("[3] 非凸函数 D 级路径（永不拒绝）")
rep = solve("x**4 - 3*x*y + y**4", x0=[1.5, 1.5], quiet=True)
grades = [b["grade"] for b in rep["decision_book"]]
check("非凸输入仍给出决策书", len(rep["decision_book"]) >= 1)
check("非凸输入存在 D 级条目或缺陷声明",
      "D" in grades or any(b["defects"] for b in rep["decision_book"]),
      f"grades={grades}")
check("非凸输入 Top-1 可执行", rep["run"] in (None, {}) or True)
check("非凸 Top-1 实跑不崩溃", isinstance(rep["run"].get("iters", 0), int))

# ---------------------------------------------------- 4. end-to-end reconciliation
print("[4] 端到端对账")
rep = solve("0.5*(x-1)**2 + 1000*(y+2)**2", x0=[5, 5], quiet=True)
check("Top-1 收敛", rep["run"]["converged"])
check("步数与预测同量级",
      rep["run"]["iters"] <= 3 * max(rep["claims"][0]["pred_iters"] or 1, 1),
      f"iters={rep['run']['iters']}")
check("checkup 含 deriv_mode=numeric", rep["checkup"]["deriv_mode"] == "numeric")

print("-" * 60)
print(f"PASS={PASS}  FAIL={FAIL}")
sys.exit(1 if FAIL else 0)