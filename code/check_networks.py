"""Exact checks for unit-resistance, rate-one multigraphs on at most five vertices."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import factorial


def solve(matrix, rhs):
    rows = [[F(x) for x in row] + [F(y)] for row, y in zip(matrix, rhs)]
    for i in range(len(rows)):
        pivot = next(j for j in range(i, len(rows)) if rows[j][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for j in range(len(rows)):
            if j != i:
                rows[j] = [a - rows[j][i] * b for a, b in zip(rows[j], rows[i])]
    return [row[-1] for row in rows]


def network_values(n, edges):
    sink = n - 1
    matrix = [[0] * sink for _ in range(sink)]
    for a, b in edges:
        for u, v in ((a, b), (b, a)):
            if u != sink:
                matrix[u][u] += 1
                if v != sink:
                    matrix[u][v] -= 1
    resistance = solve(matrix, [1] + [0] * (sink - 1))[0]

    @lru_cache(None)
    def mean(infected):
        if sink in infected:
            return F(0)
        destinations = [v for a, b in edges for u, v in ((a, b), (b, a))
                        if u in infected and v not in infected]
        return (1 + sum(mean(infected | {v}) for v in destinations)) / F(len(destinations))

    # Uniformization with one tick per edge on average per unit time.
    # After Poisson(m*t) ticks the infected set has exactly the FPP law.
    mass = {frozenset({0}): F(1)}
    m = len(edges)
    exp_lower = sum(F((-1)**j, factorial(j)) for j in range(20))
    exp_upper = exp_lower + F(1, factorial(20))
    cdf_sum = F(0)
    for k in range(25):
        success = 1 - sum(mass.values())
        cdf_sum += success / factorial(k)
        new = {}
        for state, prob in mass.items():
            for a, b in edges:
                after = state | {a, b} if a in state or b in state else state
                if sink not in after:
                    new[after] = new.get(after, F(0)) + prob / m
        mass = new
    expectation = mean(frozenset({0}))
    assert resistance <= expectation
    cdf_lower = exp_lower * cdf_sum
    # The remaining Poisson(1) mass is below 2/25!.
    cdf_upper = exp_upper * cdf_sum + F(2, factorial(25))
    assert expectation * cdf_upper <= F(1, m)
    return resistance, expectation, cdf_lower


if __name__ == '__main__':
    examples = {
        'path': (4, [(0, 1), (1, 2), (2, 3)]),
        'parallel': (2, [(0, 1)] * 4),
        'diamond': (4, [(0, 1), (1, 3), (0, 2), (2, 3)]),
        'bridge_multigraph': (5, [(0, 1), (1, 4), (0, 2), (2, 3), (3, 4), (1, 2), (1, 2)]),
        'complete': (5, list(combinations(range(5), 2))),
    }
    print('network\tR\tE_T\tP(T<=1/m)_lower_approx')
    for name, args in examples.items():
        r, et, lower = network_values(*args)
        print(f'{name}\t{r}\t{et}\t{float(lower):.9f}')
