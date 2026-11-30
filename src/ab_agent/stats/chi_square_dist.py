import math

EPSILON = 1e-15
TINY = 1e-300
MAX_ITERATIONS = 100_000


def _log_gamma_prefactor(a, x):
    return -x + a * math.log(x) - math.lgamma(a)


def _lower_incomplete_gamma_series(a, x):
    term = 1.0 / a
    total = term
    for n in range(1, MAX_ITERATIONS):
        term *= x / (a + n)
        total += term
        if term < total * EPSILON:
            break
    return total * math.exp(_log_gamma_prefactor(a, x))


def _upper_incomplete_gamma_continued_fraction(a, x):
    b = x + 1.0 - a
    c = 1.0 / TINY
    d = 1.0 / b
    h = d
    for n in range(1, MAX_ITERATIONS):
        an = -n * (n - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > TINY else TINY)
        c = b + an / c
        c = c if abs(c) > TINY else TINY
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPSILON:
            break
    return h * math.exp(_log_gamma_prefactor(a, x))


def regularized_upper_incomplete_gamma(a, x):
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    if x < a + 1.0:
        return 1.0 - _lower_incomplete_gamma_series(a, x)
    return _upper_incomplete_gamma_continued_fraction(a, x)


def chi_square_survival(statistic, degrees_of_freedom):
    return regularized_upper_incomplete_gamma(degrees_of_freedom / 2.0, statistic / 2.0)
