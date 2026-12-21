"""Scalar values and first derivatives shared by both AD representations."""
import math


def aux1(x: float) -> tuple[float, float]:
    """x / sinh(x), continued through zero."""
    a = abs(x)
    if a < 0.01:
        z = x*x
        value = 1 + z*(-1/6 + z*(7/360 - z*31/15120))
        slope = x*(-1/3 + z*(7/90 - z*31/2520))
        return value, slope

    # Split exp(-a) so that it cannot underflow before multiplication by a.
    half = math.exp(-a/2)
    den = -math.expm1(-2*a)
    value = (a*half*2)*half / den
    slope = value * (1/a - (1 + math.exp(-2*a))/den)
    return value, slope if x > 0 else -slope


def aux2(x: float) -> tuple[float, float]:
    """1 / (1 + exp(x)), with no large positive exponential."""
    t = math.exp(-abs(x))
    den = 1 + t
    return (t if x >= 0 else 1.) / den, -t / (den*den)
