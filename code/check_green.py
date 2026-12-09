"""Exact graph and interval-arithmetic checks for the discounted Green bounds."""
from fractions import Fraction as F
from functools import lru_cache
from math import cos, pi, sin

from check_networks import solve


def check_graph(n, edges, lam):
    # The second copy of a loop accounts for its second incident half-edge.
    adjacency = [[] for _ in range(n)]
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)
    degree = list(map(len, adjacency))
    matrix = [[-adjacency[i].count(j) for j in range(n)] for i in range(n)]
    for i in range(n):
        matrix[i][i] += (1 + lam) * degree[i]
    source = [1] + [0] * (n - 1)
    resistance = solve(matrix, source)[0]
    z = 1 / (1 + lam)
    step = [[F(i == j) - z * adjacency[i].count(j) / degree[i]
             for j in range(n)] for i in range(n)]
    green = solve(step, source)[0]
    assert green == (1 + lam) * degree[0] * resistance

    @lru_cache(None)
    def time(state):
        hits = [v for u in state for v in adjacency[u] if v not in state]
        kill = lam * sum(degree[u] for u in state)
        return (1 + sum(time(state | {v}) for v in hits)) / (len(hits) + kill)

    expected = time(frozenset({0}))
    assert expected >= resistance
    return resistance, green, expected


def fourier_check(k):
    # Midpoint quadrature in theta/pi, with an explicit global Lipschitz error.
    # The DFT check below is numeric; the exact convolution enclosure is rational.
    bins = 16384
    integral = sum(cos((i + .5) * pi / bins)
                   * (1 - pi/2 * sin((i + .5) * pi / (2 * bins)))**k
                   for i in range(bins)) / bins
    quad_error = (1 + k*pi/4) * pi / (2*bins) + 1.e-10
    # Truncate the jump law to [-K,K]. Missing mass is exactly 1/(2K+1).
    K = 12
    jumps = {j: F(1, 4*j*j-1) for j in range(-K, K+1) if j}
    mass = {0: F(1)}
    for _ in range(k):
        new = {}
        for x, p in mass.items():
            for j, q in jumps.items():
                new[x+j] = new.get(x+j, F(0)) + p*q
        mass = new
    lower = mass.get(-1, F(0))
    # For a path ending at -1 with a jump beyond K, union bound over its
    # position. Given all other jumps there is only one value it could take.
    upper = lower + F(k, 4*(K+1)**2-1)
    assert float(lower) <= integral + quad_error and integral - quad_error <= float(upper)
    analytic_upper = 4/(pi*pi*(k+1)) + (pi/2-1)**k
    assert float(upper) < analytic_upper
    return integral, float(lower), float(upper), analytic_upper


if __name__ == '__main__':
    print('graph\tlambda\tresistance\tdiscounted_Green\tmean_passage')
    graphs = [('line', 3, [(0, 1), (1, 2)]),
              ('multigraph', 4, [(0, 0), (0, 1), (0, 1), (1, 2), (2, 3), (1, 3)])]
    for name, n, edges in graphs:
        for lam in [F(1, 7), F(1), F(5, 2)]:
            print(name, lam, *check_graph(n, edges, lam), sep='\t')
    print('k\tFourier_numeric\tconvolution_lower\tconvolution_upper\tanalytic_upper')
    for k in [1, 2, 3, 5, 8]:
        print(k, *(f'{v:.9f}' for v in fourier_check(k)), sep='\t')
    for m in [1, 2, 9, 38, 101]:
        harmonic = sum(F(1, j) for j in range(1, m+1))
        # Tail telescopes: sum_{k>m} m/[k(k+1)] = m/(m+1).
        assert sum(F(1, j+1) for j in range(1, m+1)) + F(m, m+1) == harmonic
