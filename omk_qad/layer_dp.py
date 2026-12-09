# SPDX-License-Identifier: Apache-2.0
"""bm-917 item 5: budgeted per-layer type choice with adjacent-layer interaction (TWLA ILA-AMP's DP, for weights).

Layers l = 0..L-1 each pick an option k (a quant type / tier lift) with storage ``size[l][k]`` (integer units, e.g.
MiB) and a measured unary cost ``unary[l][k]`` (e.g. held-out NLL increase with only layer l changed). Adjacent
layers interact: ``pair[l][k_prev][k]`` (l >= 1) is the extra cost of layer l-1 at k_prev AND layer l at k beyond the
two unary costs (positive = the errors amplify). Minimise

    sum_l unary[l][k_l] + sum_{l>=1} pair[l][k_{l-1}][k_l]   s.t.   sum_l size[l][k_l] <= budget

exactly by dynamic programming over (layer, option, used budget): O(L * K^2 * budget). With all pair terms zero this
is the plain knapsack the current lift plans approximate. TWLA measures every cost on its own calibration set; ours
must come from a held-out split (owner rule: keep an OOD held-out set).
"""

from __future__ import annotations

import math


def solve(unary: list[list[float]], size: list[list[int]], budget: int,
          pair: list[list[list[float]]] | None = None) -> tuple[float, list[int]]:
    """Return (min cost, option per layer); raises ValueError if no assignment fits the budget."""
    n_l = len(unary)
    inf = math.inf
    # best[k][b] = min cost of layers 0..l with layer l at option k and total size exactly b
    best = [[inf] * (budget + 1) for _ in unary[0]]
    for k, (c, s) in enumerate(zip(unary[0], size[0])):
        if s <= budget:
            best[k][s] = c
    back: list[list[list[int]]] = []
    for li in range(1, n_l):
        nk = len(unary[li])
        new = [[inf] * (budget + 1) for _ in range(nk)]
        arg = [[-1] * (budget + 1) for _ in range(nk)]
        for k in range(nk):
            s, c = size[li][k], unary[li][k]
            for kp, row in enumerate(best):
                pc = pair[li][kp][k] if pair is not None else 0.0
                for b in range(budget - s + 1):
                    v = row[b]
                    if v == inf:
                        continue
                    t = v + c + pc
                    if t < new[k][b + s]:
                        new[k][b + s] = t
                        arg[k][b + s] = kp
        back.append(arg)
        best = new
    cost, kb, bb = inf, -1, -1
    for k, row in enumerate(best):
        for b, v in enumerate(row):
            if v < cost:
                cost, kb, bb = v, k, b
    if kb < 0:
        raise ValueError("no assignment fits the budget")
    choice = [kb]
    for li in range(n_l - 1, 0, -1):
        kp = back[li - 1][kb][bb]
        bb -= size[li][kb]
        kb = kp
        choice.append(kb)
    return cost, choice[::-1]
