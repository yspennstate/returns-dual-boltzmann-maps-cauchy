"""Endpoint weights and inverse perimeters for the explicit type-2 weights.

For nu(j) = 1/(4j^2-1), j != 0, this script
  1. checks the characteristic function phi(t) = 1 - (pi/2)|sin(t/2)| against
     the truncated Fourier series;
  2. computes w_k = P_0(S_k = -1) by Gauss-Legendre quadrature of
     (1/pi) int_0^pi cos(t) phi(t)^k dt, and for k <= 8 encloses it by exact
     rational convolution (as in check_green.py);
  3. checks w_k <= 4/(pi^2 (k+1)) + c0 * gamma^k with gamma = pi/2 - 1 and
     c0 = (2 - (4/pi) sqrt(1 - 4/pi^2))/pi, the inequality proved in the paper;
  4. compares E_1[1/P_n] computed directly from the h-transform (truncated at
     level L) with 2 sum_{k>n} w_k/k (Budd-Curien, Lemma 3.1);
  5. tabulates E[T_k] = sum_{j<=k} w_j + k sum_{j>k} w_j/j, the bound
     (4/pi^2) H_k + kappa, and n E[1/(2 P_n)].
Usage: python3 check_endpoint.py OUTDIR
"""
import sys
from fractions import Fraction as F
from math import comb, cos, pi, sin, sqrt, log

GAMMA = pi / 2 - 1
C0 = (2 - (4 / pi) * sqrt(1 - 4 / pi ** 2)) / pi
KAPPA = GAMMA / (3 * (1 - GAMMA))


def gauss_legendre(m):
    nodes, weights = [], []
    for i in range(1, m + 1):
        x = cos(pi * (i - 0.25) / (m + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, m + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = m * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        nodes.append(x)
        weights.append(2 / ((1 - x * x) * dp * dp))
    return nodes, weights


GL = gauss_legendre(30)


def integrate(f, a, b):
    nodes, weights = GL
    h = (b - a) / 2
    c = (a + b) / 2
    return h * sum(w * f(c + h * x) for x, w in zip(nodes, weights))


def phi(t):
    return 1 - pi / 2 * abs(sin(t / 2))


def w_quad(k):
    # Geometric grading towards t = 0, where the integrand concentrates.
    f = lambda t: cos(t) * phi(t) ** k
    total = 0.0
    hi = pi
    for _ in range(60):
        lo = hi / 2
        total += integrate(f, lo, hi)
        hi = lo
    total += integrate(f, 0.0, hi)
    return total / pi


def w_exact_enclosure(k, K=12):
    jumps = {j: F(1, 4 * j * j - 1) for j in range(-K, K + 1) if j}
    mass = {0: F(1)}
    for _ in range(k):
        new = {}
        for x, p in mass.items():
            for j, q in jumps.items():
                new[x + j] = new.get(x + j, F(0)) + p * q
        mass = new
    lower = mass.get(-1, F(0))
    upper = lower + F(k, 4 * (K + 1) ** 2 - 1)
    return lower, upper


def nu(j):
    return 0.0 if j == 0 else 1.0 / (4 * j * j - 1)


def hup(l):
    return 2 * l * comb(2 * l, l) / 4 ** l if l >= 1 else 0.0


def inverse_perimeter_direct(N, L):
    """E_1[1/P_n] for n <= N, walk killed above L (a lower bound)."""
    hu = [0.0] + [hup(l) for l in range(1, L + 1)]
    nuv = {d: nu(d) for d in range(-L, L + 1)}
    mass = [0.0] * (L + 1)
    mass[1] = 1.0
    out = []
    for n in range(N + 1):
        e = sum(mass[y] * hu[y] / y for y in range(1, L + 1)) / hu[1]
        hm = sum(mass[y] * hu[y] for y in range(1, L + 1)) / hu[1]
        out.append((n, e, 1 - hm))
        new = [0.0] * (L + 1)
        for x in range(1, L + 1):
            p = mass[x]
            if p == 0.0:
                continue
            for y in range(1, L + 1):
                if y != x:
                    new[y] += p * nuv[y - x]
        mass = new
    return out


def main(outdir):
    # 1. characteristic function
    rows = []
    for t in [0.1, 0.7, 1.3, 2.0, 2.9, pi]:
        series = 2 * sum(cos(j * t) / (4 * j * j - 1) for j in range(1, 200001))
        rows.append((t, series, phi(t)))
        assert abs(series - phi(t)) < 1e-5
    with open(f'{outdir}/charfun.tsv', 'w') as fh:
        fh.write('theta\tfourier_series_J=2e5\tphi_closed_form\n')
        for r in rows:
            fh.write('%.4f\t%.10f\t%.10f\n' % r)
    # 2-3. endpoint weights and the bound
    KMAX = 20000
    w = {k: w_quad(k) for k in range(1, KMAX + 1)}
    with open(f'{outdir}/endpoint-weights.tsv', 'w') as fh:
        fh.write('k\tw_k_quadrature\tconv_lower\tconv_upper\tbound\tbound_minus_w\tk3_times_margin\n')
        for k in range(1, KMAX + 1):
            bound = 4 / (pi * pi * (k + 1)) + C0 * GAMMA ** k
            assert w[k] < bound, k
            lo = up = ''
            if k <= 8:
                l, u = w_exact_enclosure(k)
                assert float(l) - 1e-12 <= w[k] <= float(u) + 1e-12
                lo, up = '%.9f' % float(l), '%.9f' % float(u)
            if k <= 40 or k % 1000 == 0 or k in (60, 100, 200, 500):
                fh.write('%d\t%.12f\t%s\t%s\t%.12f\t%.3e\t%.4f\n' % (
                    k, w[k], lo, up, bound, bound - w[k], k ** 3 * (bound - w[k])))
    # 4. inverse perimeter: identity check
    N, L = 12, 700
    direct = inverse_perimeter_direct(N, L)
    # tail sum_{k>KMAX} w_k/k: use the bound and w_k >= 0 for an enclosure
    tail_hi = sum(4 / (pi * pi * (k + 1) * k) for k in range(KMAX + 1, 10 ** 6)) + 4 / (pi * pi * 10 ** 6)
    with open(f'{outdir}/inverse-perimeter.tsv', 'w') as fh:
        fh.write('n\tE1[1/P_n]_direct_truncL700\tlost_h_mass\t2*sum_{k>n}w_k/k_lower\t2*sum_upper\n')
        for n, e, lost in direct:
            s = sum(w[k] / k for k in range(n + 1, KMAX + 1))
            fh.write('%d\t%.6f\t%.2e\t%.6f\t%.6f\n' % (n, e, lost, 2 * s, 2 * (s + tail_hi)))
            assert e <= 2 * (s + tail_hi) + 1e-9
            assert 2 * s - e <= lost + 1e-9
    # 5. E[T_k]
    tail = [0.0] * (KMAX + 2)   # tail[k] = sum_{j>k, j<=KMAX} w_j/j
    for k in range(KMAX - 1, -1, -1):
        tail[k] = tail[k + 1] + w[k + 1] / (k + 1)
    with open(f'{outdir}/mean-eden-times.tsv', 'w') as fh:
        fh.write('k\tkE[1/(2P_k)]_lower\tkE[1/(2P_k)]_upper\tE[T_k]_lower\tE[T_k]_upper\t(4/pi^2)H_k+kappa\t(4/pi^2)log_k\n')
        H = 0.0
        partial = 0.0
        for k in range(1, 2001):
            H += 1 / k
            partial += w[k]
            et_lo = partial + k * tail[k]
            et_hi = et_lo + k * tail_hi
            b = 4 / pi ** 2 * H + KAPPA
            assert et_hi <= b
            if k in (1, 2, 3, 5, 10, 20, 39, 50, 100, 200, 500, 1000, 2000):
                fh.write('%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n' % (
                    k, k * tail[k], k * (tail[k] + tail_hi), et_lo, et_hi, b, 4 / pi ** 2 * log(k)))
    print('c0 =', C0, ' gamma =', GAMMA, ' kappa =', KAPPA, ' 4/pi^2 =', 4 / pi ** 2)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
