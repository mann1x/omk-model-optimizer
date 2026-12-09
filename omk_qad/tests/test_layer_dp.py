"""layer_dp.solve == brute force on random small problems (with and without pair terms)."""
import itertools
import random

from omk_qad.layer_dp import solve


def brute(unary, size, budget, pair):
    """Exhaustive minimum over all assignments that fit the budget."""
    best = (float("inf"), None)
    for ch in itertools.product(*[range(len(u)) for u in unary]):
        if sum(size[li][k] for li, k in enumerate(ch)) > budget:
            continue
        c = sum(unary[li][k] for li, k in enumerate(ch))
        if pair is not None:
            c += sum(pair[li][ch[li - 1]][ch[li]] for li in range(1, len(ch)))
        best = min(best, (c, list(ch)))
    return best


def test_dp_matches_brute_force():
    """DP cost equals brute force; its choice fits the budget."""
    rng = random.Random(0)
    for trial in range(200):
        n_l, n_k = rng.randint(1, 5), rng.randint(1, 3)
        size = [[rng.randint(1, 4) for _ in range(n_k)] for _ in range(n_l)]
        unary = [[rng.uniform(0, 1) for _ in range(n_k)] for _ in range(n_l)]
        pair = None if trial % 2 else [[[rng.uniform(-0.3, 0.6) for _ in range(n_k)] for _ in range(n_k)]
                                        for _ in range(n_l)]
        budget = rng.randint(n_l, 4 * n_l)
        ref = brute(unary, size, budget, pair)
        if ref[1] is None:
            continue
        cost, ch = solve(unary, size, budget, pair)
        assert abs(cost - ref[0]) < 1e-9, (trial, cost, ref)
        assert sum(size[li][k] for li, k in enumerate(ch)) <= budget
