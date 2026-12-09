"""Exact rational checks of the electrical steps of the Green-function bound.

On random connected multigraphs with loops (at most 6 vertices), for several
rational lambda > 0 and z = 1/(1+lambda), the script checks
  (a) G_z(o,o) = (1+lambda) deg(o) R_lambda, where R_lambda is the effective
      resistance from o to a cemetery joined to each v by conductance
      lambda*deg(v) (unit conductance on every edge, loops counted twice in deg);
  (b) R_lambda <= E T_lambda, where T_lambda is first-passage percolation with
      Exp(1) edge times and Exp(lambda*deg v) killing times (Lyons-Pemantle-Peres);
  (c) E T_lambda <= E[tau_j] + E[1/(lambda D(tau_j))] for every j, where tau_j
      is the j-th infection time of FPP without killing and D(tau_j) is the
      total degree of the j+1 vertices infected by then.
Usage: python3 check_killed_fpp.py OUTFILE
"""
import random
import sys
from fractions import Fraction as F
from functools import lru_cache


def solve(matrix, rhs):
    rows = [[F(x) for x in row] + [F(y)] for row, y in zip(matrix, rhs)]
    n = len(rows)
    for i in range(n):
        pivot = next(j for j in range(i, n) if rows[j][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        inv = 1 / rows[i][i]
        rows[i] = [x * inv for x in rows[i]]
        for j in range(n):
            if j != i and rows[j][i]:
                f = rows[j][i]
                rows[j] = [a - f * b for a, b in zip(rows[j], rows[i])]
    return [row[-1] for row in rows]


def random_multigraph(rng, n):
    edges = [(i, rng.randrange(i)) for i in range(1, n)]          # spanning tree
    for _ in range(rng.randrange(0, 2 * n)):
        a, b = rng.randrange(n), rng.randrange(n)
        edges.append((a, b))                                         # may be a loop
    return edges


def check(n, edges, lam):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)              # a loop contributes twice
    deg = [len(x) for x in adj]
    cnt = [[adj[i].count(j) for j in range(n)] for i in range(n)]
    # (a)
    lap = [[(1 + lam) * deg[i] * (i == j) - cnt[i][j] for j in range(n)] for i in range(n)]
    e0 = [1] + [0] * (n - 1)
    R = solve(lap, e0)[0]
    z = 1 / (1 + lam)
    step = [[F(i == j) - z * F(cnt[i][j], deg[i]) for j in range(n)] for i in range(n)]
    G = solve(step, e0)[0]
    assert G == (1 + lam) * deg[0] * R
    # (b)
    crossing = lambda S: [v for u in S for v in adj[u] if v not in S]

    @lru_cache(None)
    def ET(S):
        out = crossing(S)
        rate = len(out) + lam * sum(deg[u] for u in S)
        return (1 + sum(ET(S | {v}) for v in out)) / rate

    et = ET(frozenset({0}))
    assert R <= et
    # (c)
    worst = None
    for j in range(0, n):
        @lru_cache(None)
        def tail(S):
            # E[tau_j - now] + E[1/(lam D(tau_j))] from state S (no killing)
            if len(S) == j + 1:
                return 1 / (lam * sum(deg[u] for u in S))
            out = crossing(S)
            return (1 + sum(tail(S | {v}) for v in out)) / len(out)
        b = tail(frozenset({0}))
        assert et <= b
        worst = b - et if worst is None else min(worst, b - et)
    return R, G, et, worst


def main(path):
    rng = random.Random(20261208)
    with open(path, 'w') as fh:
        fh.write('graph\tn\tedges\tlambda\tR_lambda\tG_z(o,o)\tE_T_lambda\tmin_j_slack_in_(c)\n')
        for g in range(40):
            n = rng.randrange(2, 7)
            edges = random_multigraph(rng, n)
            for lam in (F(1, 10), F(1, 2), F(3)):
                R, G, et, slack = check(n, edges, lam)
                fh.write(f'{g}\t{n}\t{edges}\t{lam}\t{R}\t{G}\t{et}\t{float(slack):.6f}\n')
    print('all checks passed:', path)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'killed-fpp.tsv')
