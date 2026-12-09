"""Constants and the explicit type-2 weight sequence.

  1. A/B = (3 pi/sqrt 2)/((3/2) pi^2 p_q) = sqrt(2)/(pi p_q); value at p_q = 1/4.
  2. q_k = 6^(1-k)/((2k-1)(2k-3)) (k >= 2) agrees with Curien's formula
     c * c_q^(1-k) * Gamma(1/2-a+k)/Gamma(1/2+k) at a = 2 (c = 1/4, c_q = 6),
     and nu(k) = q_{k+1} c_q^k = 1/(4k^2-1) in exact arithmetic for k >= 1.
  3. nu has total mass 1 (exact telescoping) and h_up is nu-harmonic on N
     (numerically, truncated sums with tail estimate).
  4. Admissibility/criticality at Z = c_q/4 = 3/2: f_q(Z) = 1 - 1/Z and
     Z^2 f_q'(Z) = 1, where f_q(x) = sum_k binom(2k-1,k-1) q_k x^(k-1)
     (partial sums with an N^(-1/2) extrapolation of the tail).
  5. The explicit Green-function bound of the paper, for several n.
Usage: python3 check_constants.py OUTFILE
"""
import sys
from fractions import Fraction as F
from math import gamma, pi, sqrt, log, exp, comb


def main(path):
    lines = []
    pq = 0.25
    A = 3 * pi / sqrt(2)
    B = 1.5 * pi ** 2 * pq
    lines.append(('A', A))
    lines.append(('B(p_q=1/4)', B))
    lines.append(('A/B', A / B))
    lines.append(('4sqrt2/pi', 4 * sqrt(2) / pi))
    assert abs(A / B - 4 * sqrt(2) / pi) < 1e-12
    # 2. explicit weights
    for k in range(2, 12):
        qk = F(6) ** (1 - k) / ((2 * k - 1) * (2 * k - 3))
        curien = 0.25 * 6.0 ** (1 - k) * gamma(0.5 - 2 + k) / gamma(0.5 + k)
        assert abs(float(qk) - curien) < 1e-12 * abs(curien)
    for k in range(1, 50):
        qk1 = F(6) ** (-k) / ((2 * k + 1) * (2 * k - 1))
        assert qk1 * F(6) ** k == F(1, 4 * k * k - 1)
    lines.append(('q_k matches Curien (5.12) at a=2, k=2..11', 1))
    # 3. total mass: sum_{k>=1} 1/(4k^2-1) = (1/2) sum (1/(2k-1) - 1/(2k+1)) = 1/2
    M = 10 ** 6
    partial = sum(F(1, 4 * k * k - 1) for k in range(1, 200))
    assert partial == F(1, 2) * (1 - F(1, 2 * 199 + 1))
    lines.append(('sum_{k!=0} nu(k) (telescoping, exact)', 1.0))

    def hdown(l):
        return comb(2 * l, l) / 4 ** l if l >= 0 else 0.0

    def hup(l):
        return 2 * l * hdown(l) if l >= 1 else 0.0

    # nu-harmonicity of h_up at l: sum_k nu(k) h_up(l+k) = h_up(l).
    # Truncate at |k| <= K; the omitted positive tail is ~ sum_{k>K} 2 sqrt(k/pi)/(4k^2).
    hd = [1.0]
    for l in range(1, 400001):
        hd.append(hd[-1] * (2 * l - 1) / (2 * l))
    hu = lambda l: 2 * l * hd[l] if l >= 1 else 0.0
    for l in (1, 2, 5, 20):
        K = 400000 - l
        s = sum(hu(l + k) / (4 * k * k - 1) for k in range(-l + 1, K + 1) if k != 0)
        tail = 2 * sqrt(1 / pi) / 4 * 2 / sqrt(K)   # int_K^inf 2 sqrt(x/pi)/(4x^2) dx
        lines.append((f'harmonic h_up at l={l}: (sum+tail)/h_up(l)', (s + tail) / hu(l)))
        assert abs((s + tail) / hu(l) - 1) < 1e-5
    # 4. criticality via f_q at Z = 3/2
    Z = 1.5

    def partial_f(N):
        f = fp = 0.0
        # term_k = binom(2k-1,k-1) q_k Z^(k-1); ratio recursion in floats
        b = 1.0          # binom(2k-1,k-1) / 4^(k-1) at k = 1
        for k in range(2, N + 1):
            b *= (2 * k - 1) * (2 * k - 2) / ((k) * (k - 1)) / 4   # binom(2k-1,k-1)/4^(k-1)
            # q_k Z^(k-1) 4^(k-1) = 6^(1-k) 6^(k-1) / ((2k-1)(2k-3)) = 1/((2k-1)(2k-3))
            t = b / ((2 * k - 1) * (2 * k - 3))
            f += t
            fp += (k - 1) * t / Z
        return f, fp

    f1, g1 = partial_f(250000)
    f4, g4 = partial_f(1000000)
    f_ex = f4 + (f4 - f1) / 7   # error ~ c N^(-3/2): e(4N) = e(N)/8
    g_ex = g4 + (g4 - g1)  # error ~ c N^(-1/2): e(4N) = e(N)/2
    lines.append(('f_q(3/2) extrapolated', f_ex))
    lines.append(('1 - 1/Z', 1 - 1 / Z))
    lines.append(('Z^2 f_q\'(3/2) extrapolated', Z * Z * g_ex))
    assert abs(f_ex - (1 - 1 / Z)) < 1e-7
    assert abs(Z * Z * g_ex - 1) < 1e-4
    # 5. explicit Green bound: E U_n <= 2(1+lam)^{n+1} [ (4/pi^2) H_k + kappa + 1/(2 lam (k+1)) ]
    gam = pi / 2 - 1
    kappa = gam / (3 * (1 - gam))
    for n in (3, 10, 100, 10 ** 3, 10 ** 4, 10 ** 6, 10 ** 9):
        ell = log(n)
        lam = 1 / (n * ell)
        k = int(n * ell) + 1
        Hk = sum(1 / j for j in range(1, k + 1)) if k < 10 ** 7 else log(k) + 0.5772156649 + 1 / (2 * k)
        general = 2 * (1 + lam) ** (n + 1) * (4 / pi ** 2 * Hk + kappa + 1 / (2 * lam * (k + 1)))
        closed = 2 * exp(4 / (3 * ell)) * (4 / pi ** 2 * (ell + log(1 + ell) + 1) + 1)
        assert general <= closed
        lines.append((f'n={n}: general bound / closed form / (8/pi^2) log n',
                      f'{general:.4f} / {closed:.4f} / {8 / pi ** 2 * ell:.4f}'))
    with open(path, 'w') as fh:
        fh.write('quantity\tvalue\n')
        for a, b in lines:
            fh.write(f'{a}\t{b if isinstance(b, str) else format(b, ".12g")}\n')
    print(open(path).read())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'constants.tsv')
