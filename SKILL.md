---
name: convex-method-picker
description: Use when the user wants to run, reproduce, or improve the concrete unconstrained convex-optimization method-selection OpenEvolve experiment - choosing method+params+initial-point per problem from the 《最优化导论(第4版)》 whitelist (ch.7-11), comparing against a pre-registered steepest-descent baseline on 100 bucketed problems, verifying claims, and doing the lecture-5 RSI (self-report driven evolution) homework.
agent_created: true
---

# Convex Method Picker（无约束凸优化方法选择）

这是一个**任务型 skill**：针对一个具体数学实验——给定无约束凸优化问题，
从《最优化导论（第 4 版）》的方法集（第 7–11 章）中为每道题选出
**方法 + 参数 + 初值**（四件套去掉终止：终止判据统一冻结以保证公平），
实跑求解、机器判分、出病历报告，并用第 5 讲 RSI 框架让决策逻辑越改越强。

## The Concrete Task

唯一可演化对象是决策函数（位于 EVOLVE 块内），**v3.1 六步流水线**（方法×参数
联合优化 + 评级推荐制，永不拒绝）：

```python
def decide(view):   # view 含 n/f/grad/hess/x0_candidates，不含桶标签
    # ① extract_features      22 项特征四组体检（4 规模+4 导数+8 曲率+6 结构/初值）
    #                         ③ 体检预算封顶 300 梯度当量；② hess=None 时 HV 幂迭代
    # ② generate_combos       9 个"方法×参数配方"组合，参数全部由书内公式现算
    #                         (gd_fixed α*/α_safe、steepest、newton plain/LM、
    #                          cg FR/PR、bfgs、dfp；⑦a restart 非决策维度)
    # ③ grade_combos          F 可行性(0/1/2) + E 证据分(定理条目加权) + R 缺陷
    #                         评级 A/B/C/D，永不拒绝（C/D 照给、缺陷打头）
    # ④ arbitrate             试跑仲裁：Top-1 必试（3 初值）、近敌(+同方法兄弟)加入；
    #                         ④ 发散降级；⑤ 体检+试跑成本计入决策预算 ≤20%
    # ⑤ build_book            Top-3 决策书（预测/缺陷/定理证据五件套，同方法≤2 席）
    # ⑥ build_claims          步数预测由试跑校准（确定性路径零偏差）；
    #                         ⑨ beats_baseline 仅在试跑证明严格优于(<)基线复制品时写 True
    return {"method", "params", "x0_index", "claims", "decision_book"}
```

其余全部冻结在 `project/`：6 个白名单方法求解器（固定步长 GD / 最速下降 /
牛顿(含 LM) / 共轭梯度 FR/PR / BFGS / DFP）、5 桶 100 题生成器（公开 70 +
私有 30）、预注册基线（最速下降 + 精确线搜索 + 首个候选初值）、
五项评分。**改 evaluator 作弊 = 换了一个（已声明的）实验。**

## Key Reference Numbers（v3.1 六步流水线实测，2026-11-27，eval-v3）

| Quantity | Value |
| --- | --- |
| 公开集 `combined_score` | **100.00**（送达+速度+claim+诚实+稳定全满） |
| 私有集 `combined_score` | **100.00**（公开私有零差距 = 无过拟合） |
| 送达率 | 70/70 与 30/30，零发散 |
| 几何平均加速 vs 基线 | **45.31×**（公开）/ **35.2×**（私有） |
| claim 兑现率 | **1.0**（70/70 公开 + 30/30 私有） |
| 错序率审计（audit_ranking.py） | 书内最优率 95% 小样本（RSI 下一靶子） |
| eval-v2（v1 决策树 + 修公式考官） | 97.43 / 39.98×，claim 0.871 |
| v1（2026-11-22） | 97.43 / 40.0×，claim 0.871 |
| v0 对照（2026-11-05） | 80.0 分、claim 兑现 0.0、加速 47.2× |

历史口径说明：eval-v2 修复了冻结考官的真 bug（⑥ BFGS 分支误用 DFP 公式、
⑧ newton lm 无钳制），v1 时代的 97.43 与修复后 eval-v2 的 97.43 数字巧合相同
（v1 几乎不选 BFGS/DFP，bug 未伤分）；v3 组合竞技场真正派 BFGS 上场后修复才
产生实际影响。**引用数字一律以 eval-v3（v3.1 流水线 + 修复后考官）为准。**

评分五项（公开集）：送达率 25 / 速度 30（8× 加速满分）/ claim 兑现 20 /
证书诚实 10 / 稳定性 15。私有集同规则另跑，**公开涨私有不涨 = 过拟合红灯**。
v1 之后演化空间在**私有集泛化与分桶参数微调**（claim 校准已被 v1 拿走大半）。

## Workflow

在 `project/` 目录下执行。

### 1. 复现 v3 全量评测（无需 API，需 numpy）

```bash
cd <skill>/project
python evaluator.py            # expect combined_score 100.0（公开+私有）
python audit_ranking.py        # 错序率审计：Top-1 是否真是书内实测最优
```

### 2. 一站式入口 solve.py（用户视角）

```bash
python solve.py "0.5*(x-1)**2 + 1000*(y+2)**2" --x0 "[5, 5]"
python solve.py --demo         # 病态二次 + sqrt 陷阱两个示例
python solve.py "expr" --json  # 机器可读
```

表达式经 ast 白名单安全解析（无属性访问/无导入/≤8 变量），导数数值差分。

### 3. 契约测试（无需 API）

```bash
PYTHONPATH=. python tests/test_evaluator_contract.py 或 pytest -q   # 10 passed
python tests/test_solve_contract.py                                  # 220 项 PASS
```

检查点：EVOLVE 标记存在、decide 契约完整、决策书字段齐全且缺陷非空、
激活证据带定理引用、同方法双配方在场、非凸输入走 D 级永不拒绝、
表达式解析器拒绝注入/属性访问/超限变量。

### 4. 校验 + 干跑（无需 API）

```bash
python ~/.workbuddy/skills/openevolve-experiment-workflow/scripts/validate_project.py project --json
python ~/.workbuddy/skills/openevolve-experiment-workflow/scripts/run_openevolve.py project --iterations 10 --dry-run
```

注意：`validate_project.py` 失败也返回退出码 0（JSON 里 `ok: false`），
解析 JSON 的 `ok` 字段，别信退出码。

### 5. Probe（10 代，小额 API 消耗）

需要 `openevolve` 包 + `openevolve-run` CLI + 导出 `LLM_API_KEY`。
默认端点是 ECNU 校园 OpenAI 兼容 API（`config.yaml`），换供应商直接改配置。
绝不把明文 key 写进配置文件。

```bash
openevolve-run initial_program.py evaluator.py --config config.yaml --output runs/probe-001 --iterations 10
```

### 6. 正式跑（30 代）

```bash
openevolve-run initial_program.py evaluator.py --config config.yaml \
  --output runs/formal-001 --iterations 30
```

### 7. 批判性解读

- **分桶报告，不只报均值**：每个桶的 win/draw/lose；均值会被极端题拉偏。
- claim 兑现是主要演化空间：v0 的 pred_iters 全部偏大（如牛顿预测 n+10
  步、实际 1–8 步），校准预测即可白拿最多 20 分。
- 私有集 vs 公开集分数差 > 5 分 = 过拟合，报告里要亮红灯。
- 经验事实 ≠ 定理：skill 在 100 题上赢了基线是实验结论，不是收敛性证明。

## RSI 闭环（第 5 讲框架的复用）

| RSI 概念 | 本实验中的实体 |
| --- | --- |
| 待改进程序 | `decide`（EVOLVE 块） |
| 考官 | evaluator.py（冻结） |
| 反馈信号 | **病历报告**（分桶胜负 + 错误模式归因），非标量分数 |
| 改进者 | LLM 读病历 → 改写 decide → 下一代 |

四道护栏：方法白名单锁死 / evaluator 与题库锁死 / 公开私有隔离 /
每代版本存档（画代数 vs 分桶胜率曲线）。

## References (inside this skill)

- `references/book-toc-whitelist.md`：《最优化导论(第4版)》目录摘录与白名单
  章节（第 7–11 章 + 22.2 凸函数），含"排除章节"说明（ch.12–14 不入白名单）。
- `project/README.md`：项目自身命令速查。
- `project/eval_v3_result.txt`：v3.1 全量评测原始输出（100.00/100.00 口径来源）。
- `project/eval_v2_baseline.txt`：eval-v2 复测原始输出（97.43/39.98×）。
- 交互式网站（表达式输入→体检单→Top-3 决策书→收敛曲线，客户端完整复刻
  v3.1 流水线）：工作区 `convex-picker/site/index.html`。
- 设计文档：工作区 `convex-picker/design-v3.md`（v3.1 定稿 + 第 8 节
  v3.2 十条核查修订与执行记录）。
- 第 5 讲 RSI 讲义与第 8 讲 ADMM 案例见 `admm-adaptive-rho-evolve` skill 的
  references（ sibling 依赖，不复述）。

## Environment Requirements

| Need | For |
| --- | --- |
| numpy | 全量评测 + solve.py + 契约测试（步骤 1–3） |
| pytest（可选） | 契约测试 pytest 入口（直接 python 运行亦可） |
| `openevolve` + `openevolve-run` + `LLM_API_KEY` | 真实演化（步骤 5–6） |