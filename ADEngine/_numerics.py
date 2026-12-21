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
    # Round the value and slope separately, even for subnormal results.
    scaled = (a*half*2) / den
    value = scaled * half
    slope = scaled * (1/a - (1 + math.exp(-2*a))/den) * half
    return value, slope if x > 0 else -slope


def aux2(x: float) -> tuple[float, float]:
    """1 / (1 + exp(x)), with no large positive exponential."""
    t = math.exp(-abs(x))
    den = 1 + t
    return (t if x >= 0 else 1.) / den, -t / (den*den)


def bernoulli(x: float) -> tuple[float, float]:
    """x / expm1(x), continued through zero."""
    a = abs(x)
    if a < 0.01:
        z = x*x
        value = 1 - x/2 + z*(1/12 + z*(-1/720 + z/30240))
        slope = -0.5 + x*(1/6 + z*(-1/180 + z/5040))
        return value, slope

    half = math.exp(-a/2)
    den = -math.expm1(-a)
    scaled = (a*half) / den
    value = scaled * half
    slope = scaled * (1/a - 1/den) * half
    if x < 0:
        # Differentiate B(-a) = B(a) + a with respect to a.
        return value + a, -slope - 1
    return value, slope


def expm1(x: float) -> tuple[float, float]:
    """exp(x) - 1. For large negative x, the value can round to exactly -1."""
    return math.expm1(x), math.exp(x)
