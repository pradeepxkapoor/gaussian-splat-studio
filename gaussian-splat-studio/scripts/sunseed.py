"""Sunseed, a folding brass nursery that keeps one warm light through the winter."""

import numpy as np
from builder import Studio, xyz, TAU, unit
from splats import Camera

BRASS = np.array([1.03, 0.726, 0.387])
BRONZE = np.array([0.83, 0.335, 0.13])
JADE = np.array([0.105, 0.625, 0.59])
ENAMEL = np.array([0.045, 0.24, 0.288])
IVORY = np.array([1.16, 0.98, 0.61])
UP = np.array([0.0, 1.0, 0.0])
BG = (0.029, 0.074, 0.102)


def build(density=53):
    s = Studio(density=density, seed=83)

    def spoke(theta):
        return xyz(np.cos(theta), 0.0, np.sin(theta))

    # A stepped, open clock case. Ellipsoids close the bottom and top.
    dial = s.joint((0, 0, 0), UP, turns=-1)
    s.sphere([0, -0.844, 0], [0.553, 0.099, 0.553], ENAMEL)
    for y, r, h, col in [
        (-0.86, 0.56, 0.12, ENAMEL),
        (-0.76, 0.51, 0.143, JADE),
        (-0.61, 0.44, 0.068, BRONZE),
        (-0.53, 0.29, 0.27, ENAMEL),
    ]:
        s.rod(y * UP, (y + h) * UP, r, col)
        s.ring(y * UP, UP, r, 0.023, BRASS)
        s.ring((y + h) * UP, UP, r, 0.015, BRASS)
    s.sphere(-0.58 * UP, [0.49, 0.086, 0.49], ENAMEL)
    for i in range(48):
        d = spoke(TAU * i / 48)
        s.rod(
            0.519 * d - 0.737 * UP,
            0.519 * d - (0.635 if i % 4 == 0 else 0.681) * UP,
            0.009,
            IVORY if i % 4 == 0 else BRASS,
            bind=dial,
        )
    for i in range(12):
        d = spoke(TAU * i / 12)
        s.rod(0.412 * d - 0.52 * UP, 0.29 * d - 0.223 * UP, 0.022, BRASS)
        s.sphere(0.407 * d - 0.50 * UP, 0.042, BRONZE)
        s.sphere(0.297 * d - 0.205 * UP, 0.024, BRASS)
        s.sphere(0.427 * d - 0.492 * UP, 0.026, IVORY, light=0.35)
    s.sphere(-0.21 * UP, [0.386, 0.154, 0.386], JADE)
    s.ring(-0.193 * UP, UP, 0.379, 0.02, BRASS)
    s.ring(-0.273 * UP, UP, 0.376, 0.014, BRONZE)
    s.rod(-0.18 * UP, 0.163 * UP, 0.105, BRASS)
    s.ring(0.097 * UP, UP, 0.121, 0.026, BRONZE)

    # Two hinges per petal. The contribution of the second grows toward the tip.
    for layer, count in enumerate([10, 7]):
        length, reach, half = (0.76, 0.43, 0.192) if layer == 0 else (0.55, 0.67, 0.198)
        for i in range(count):
            angle = TAU * (i + 0.42 * layer) / count
            r = spoke(angle)
            side = np.cross(r, UP)
            root = r * (0.205 - 0.04 * layer) - UP * (0.125 - 0.049 * layer)

            def spine(u):
                return (
                    root
                    + u[..., None] * (length * r + reach * UP)
                    + np.sin(u[..., None] * np.pi) * (0.09 * r - 0.145 * UP)
                )

            pivot = spine(np.array(0.53))
            first = s.joint(root, side, swing=16 + layer * 4, phase=0.22 * i, cycles=2)
            second = s.joint(pivot, side, parent=first, swing=19, phase=0.22 * i - 0.83, cycles=2)

            def bind(u, v):
                k = np.clip((u - 0.31) / 0.45, 0, 1)
                return first, second, k * k * (3 - 2 * k)

            def petal(u, v):
                w = 2 * v - 1
                a = np.sin(np.pi * u) ** 0.66
                return (
                    spine(u) + (-half * w * a)[:, None] * side + (0.084 * a * w * w)[:, None] * UP
                )

            def paint(u, v, p, n):
                w = abs(2 * v - 1)
                rib = 0.14 * np.cos(59 * u - 6 * w) + 0.07 * np.sin(100 * v + 10 * u)
                patina = (0.46 + 0.54 * u + rib)[:, None]
                c = (JADE if layer == 0 else BRONZE) * patina
                c += np.clip((0.35 - u) * 1.7, 0, 0.5)[:, None] * BRASS
                c[(w > 0.87) | (w < 0.055) | (u > 0.942)] = BRASS
                c[(abs(w - 0.67) < 0.034) & (u > 0.18)] = ENAMEL
                c[(abs(w - 0.39) < 0.045) & (abs(u - 0.72) < 0.021)] = IVORY
                return c

            # Parameter u cross v faces the light.
            s.surface(petal, density * 0.96, density * 0.30, paint, bind=bind, light=0.79)
            s.sphere(root, 0.046, BRASS, bind=first)
            s.sphere(spine(np.array(0.983)), 0.023, IVORY, bind=second, light=0.22)

    stone = 0.35 * UP

    def light(u, v, p, n):
        heat = np.clip(0.47 + 0.58 * n[:, 1] + 0.03 * np.sin(51 * v + 3 * np.sin(17 * u)), 0, 1)
        return np.array([1.09, 0.39, 0.09]) + heat[:, None] * [0.15, 0.69, 0.79]

    s.sphere(stone, 0.198, light, light=0, soft=0.81)
    s.sphere(stone, 0.251, [1.2, 0.55, 0.11], light=0, soft=2.25, opacity=0.006)
    # An inclined orbital cage with an inset moon.
    axis = unit(np.array([0.37, 1.0, 0.46]))
    rotor = s.joint(stone, axis, turns=2)
    d = unit(np.cross(axis, [0.0, 0.0, 1.0]))
    for r in [0.273, 0.311]:
        s.ring(stone, axis, r, 0.008, BRASS, light=0.35)
    for sign in (-1, 1):
        p = stone + sign * 0.305 * d
        s.sphere(p, 0.042, ENAMEL, bind=rotor)
        s.ring(p, d, 0.05, 0.009, BRASS, bind=rotor)
    # A few flecks of light outside the moving petals.
    for _ in range(22):
        d = spoke(s.rng.uniform(0, TAU))
        pos = d * s.rng.uniform(0.93, 1.08) + UP * s.rng.uniform(-0.39, 0.76)
        s.sphere(pos, s.rng.uniform(0.002, 0.006), IVORY, bind=dial, light=0.15)
    return s


def make(out, density=53, width=720, height=720):
    cam = Camera.look_at([1.82, 1.59, 3.19], [0, -0.055, 0], UP, width, height, span=2.49)
    return build(density).save(out, cam, BG, target=(0.0, -0.055, 0.0))
