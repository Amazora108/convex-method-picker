"""5-bucket problem generator for unconstrained convex optimization.

100 problems total: public set (70, seeds 0..699) + private holdout (30,
seeds 1000+). All functions are convex and smooth on R^n. The evaluator
calls `get_public_problems()` / `get_private_problems()` and strips bucket
labels before handing anything to the evolvable decision function.

Buckets
-------
A_well_cond    well-conditioned quadratic, kappa in [1, 10]
B_ill_cond     ill-conditioned quadratic, kappa in {100, 1e3, 1e4}
C_large_dim    large dimension (n >= 200), no Hessian supplied
D_trap         convex with Newton oscillation from far starts
               (sqrt-type), smooth and convex everywhere
E_smooth_nonquad  smooth non-quadratic convex (log-sum-exp / cosh sums)
"""

import numpy as np

PUBLIC_SEEDS = list(range(700))
PRIVATE_SEEDS = list(range(1000, 1100))

BUCKET_PLAN = {
    # bucket: (n_public, n_private)
    "A_well_cond": (20, 10),
    "B_ill_cond": (20, 10),
    "C_large_dim": (10, 4),
    "D_trap": (10, 3),
    "E_smooth_nonquad": (10, 3),
}


def _rand_orthogonal(n, rng):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def _quad_problem(seed, lo, hi, n):
    """f(x) = 0.5 (x-c)^T Q (x-c), eigenvalues log/uniform in [lo, hi]."""
    rng = np.random.default_rng(seed)
    eigs = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    U = _rand_orthogonal(n, rng)
    Q = (U * eigs) @ U.T
    c = rng.uniform(-2.0, 2.0, n)

    def f(x):
        d = x - c
        return 0.5 * float(d @ Q @ d)

    def grad(x):
        return Q @ (x - c)

    def hess(x):
        return Q

    x0s = [c + rng.normal(0, s, n) for s in (8.0, 2.0, 0.5)]
    return {
        "name": f"quad_n{n}_k{eigs.max()/eigs.min():.0f}_s{seed}",
        "n": n,
        "f": f, "grad": grad, "hess": hess,
        "x0_candidates": x0s,
        "f_star": 0.0,
        "x_star": c,
    }


def _trap_problem(seed, n):
    """f(x) = a*sqrt(1 + ||x-c||^2) + b*0.5*||x-c||^2  (convex, smooth).

    Pure Newton from a far start oscillates between +-||x0|| (classic
    sqrt-type failure), so method AND initial-point choice both matter.
    """
    rng = np.random.default_rng(seed)
    a = float(rng.uniform(1.0, 3.0))
    b = float(rng.uniform(0.05, 0.3))
    c = rng.uniform(-1.0, 1.0, n)
    r2 = None  # closure scratch

    def f(x):
        d = x - c
        return a * float(np.sqrt(1.0 + float(d @ d))) + 0.5 * b * float(d @ d)

    def grad(x):
        d = x - c
        s = np.sqrt(1.0 + float(d @ d))
        return a * d / s + b * d

    def hess(x):
        d = x - c
        s = np.sqrt(1.0 + float(d @ d))
        r2v = 1.0 + float(d @ d)
        return a * (np.eye(n) / s - np.outer(d, d) / (r2v * s)) + b * np.eye(n)

    x0s = [c + rng.normal(0, s, n) for s in (60.0, 8.0, 0.3)]
    return {
        "name": f"trap_n{n}_s{seed}",
        "n": n,
        "f": f, "grad": grad, "hess": hess,
        "x0_candidates": x0s,
        "f_star": None,  # filled by evaluator (sqrt term minimizer != c)
        "x_star": None,
    }


def _logsumexp_problem(seed, n):
    """f(x) = log(sum_i exp(a_i . x + b_i)) + 0.01 ||x||^2, convex smooth."""
    rng = np.random.default_rng(seed)
    m = min(3 * n, 40)
    A = rng.normal(0, 1, (m, n))
    bvec = rng.uniform(-1, 1, m)

    def f(x):
        z = A @ x + bvec
        zmax = z.max()
        return float(zmax + np.log(np.exp(z - zmax).sum())) + 0.01 * float(x @ x)

    def grad(x):
        z = A @ x + bvec
        zmax = z.max()
        p = np.exp(z - zmax)
        p /= p.sum()
        return A.T @ p + 0.02 * x

    def hess(x):
        z = A @ x + bvec
        zmax = z.max()
        p = np.exp(z - zmax)
        p /= p.sum()
        return A.T @ (A * p[:, None]) - np.outer(A.T @ p, A.T @ p) + 0.02 * np.eye(n)

    x0s = [rng.normal(0, s, n) for s in (3.0, 1.0, 0.1)]
    return {
        "name": f"logsumexp_n{n}_s{seed}",
        "n": n,
        "f": f, "grad": grad, "hess": hess,
        "x0_candidates": x0s,
        "f_star": None,
        "x_star": None,
    }


def _cosh_problem(seed, n):
    """f(x) = sum_i ln(cosh(alpha_i x_i)) + 0.05 ||x||^2, separable convex."""
    rng = np.random.default_rng(seed)
    alphas = rng.uniform(0.5, 3.0, n)

    def f(x):
        ax = alphas * x
        return float(np.log(np.cosh(ax)).sum()) + 0.05 * float(x @ x)

    def grad(x):
        ax = alphas * x
        return alphas * np.tanh(ax) + 0.1 * x

    def hess(x):
        ax = alphas * x
        return np.diag(alphas * alphas / np.cosh(ax) ** 2) + 0.1 * np.eye(n)

    x0s = [rng.normal(0, s, n) for s in (4.0, 1.5, 0.2)]
    return {
        "name": f"cosh_n{n}_s{seed}",
        "n": n,
        "f": f, "grad": grad, "hess": hess,
        "x0_candidates": x0s,
        "f_star": None,
        "x_star": None,
    }


def make_problem(bucket, seed):
    """Build one problem dict. Bucket -> family parameters."""
    rng = np.random.default_rng(seed * 31 + 7)
    if bucket == "A_well_cond":
        n = int(rng.choice([2, 5, 10]))
        return _quad_problem(seed, 1.0, 10.0, n)
    if bucket == "B_ill_cond":
        n = int(rng.choice([5, 10, 20]))
        kappa = float(rng.choice([100.0, 1000.0, 10000.0]))
        return _quad_problem(seed, 1.0, kappa, n)
    if bucket == "C_large_dim":
        n = int(rng.choice([200, 500]))
        prob = _quad_problem(seed, 1.0, 100.0, n)
        prob["hess"] = None  # too big to store in this setting
        return prob
    if bucket == "D_trap":
        n = int(rng.choice([3, 10, 30]))
        return _trap_problem(seed, n)
    if bucket == "E_smooth_nonquad":
        n = int(rng.choice([5, 20]))
        return _logsumexp_problem(seed, n) if rng.random() < 0.5 else _cosh_problem(seed, n)
    raise ValueError(bucket)


def _build(seed_pool):
    """Deterministic assignment of buckets to seeds -> problem list."""
    problems = []
    idx = 0
    for bucket, (n_pub, n_priv) in BUCKET_PLAN.items():
        for _ in range(n_pub):
            problems.append((bucket, make_problem(bucket, seed_pool[idx % len(seed_pool)])))
            idx += 1
    return problems


def get_public_problems():
    """70 public problems; bucket order interleaved so no bucket clumps."""
    out = []
    per_bucket = {b: [] for b in BUCKET_PLAN}
    sid = 0
    for bucket in BUCKET_PLAN:
        for _ in range(BUCKET_PLAN[bucket][0]):
            per_bucket[bucket].append((bucket, make_problem(bucket, sid)))
            sid += 17  # decouple seed streams between buckets
    for i in range(max(BUCKET_PLAN[b][0] for b in BUCKET_PLAN)):
        for b in BUCKET_PLAN:
            if i < BUCKET_PLAN[b][0]:
                out.append(per_bucket[b][i])
    return out


def get_private_problems():
    """30 private holdout problems, disjoint seed stream."""
    out = []
    sid = 5000
    for bucket in BUCKET_PLAN:
        for _ in range(BUCKET_PLAN[bucket][1]):
            out.append((bucket, make_problem(bucket, sid)))
            sid += 23
    return out


def view_for_decider(problem):
    """Strip name/bucket/f_star so the evolvable logic cannot bucket-peek."""
    return {
        "n": problem["n"],
        "f": problem["f"],
        "grad": problem["grad"],
        "hess": problem["hess"],
        "x0_candidates": [x.copy() for x in problem["x0_candidates"]],
    }