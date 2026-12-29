"""Backend-agnostic convex nonlinear tensor-field stationary primitive.

Arrays have shape (sites, channels, components), with scalar/vector components
in a real orthogonal representation. No orbital integrals or determinants.
"""


def field_gradient(f, source, i, j, weight, strength, scatter):
    """Gradient of the strictly convex field functional (unit stiffness)."""
    delta = f[i] - f[j]
    flux = weight[:, None, None] * delta
    radial = (1 + (f * f).sum(-1)) ** 0.5
    return (f - source + strength * f / radial[..., None]
            + scatter(i, flux) - scatter(j, flux))


def field_energy(f, source, i, j, weight, strength):
    delta = f[i] - f[j]
    norm2 = (f * f).sum(-1)
    # Stable equivalent of sqrt(1+norm2)-1.
    nonlinear = norm2 / ((1 + norm2) ** 0.5 + 1)
    return (0.5 * norm2.sum() - (f * source).sum()
            + 0.5 * (weight[:, None, None] * delta * delta).sum()
            + (strength[..., 0] * nonlinear).sum())


def stationary_field(source, i, j, weight, strength, scatter, *, step, iterations):
    """Fixed-iteration solve; differentiable through every update.

    Caller guarantees nonnegative weights, strength, and 0 < step <= 1/L,
    where L = 1 + max(strength) + 2*max(weighted degree). With unit local
    stiffness the gradient iteration is a contraction of factor <=1-step.
    """
    if not 0 < step <= 1 or not isinstance(iterations, int) or iterations < 1:
        raise ValueError('invalid field iteration controls')
    f = source * 0
    for _ in range(iterations):
        f = f - step * field_gradient(f, source, i, j, weight, strength, scatter)
    return f, field_gradient(f, source, i, j, weight, strength, scatter)
