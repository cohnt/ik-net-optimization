"""Paths a recording can follow through the box of actuations, [-1, 1]^n, without stopping at any pose.

`Walk` is hit-and-run: from where it is, a random direction, then a straight move to a uniformly random point of the chord that the
box cuts from that line. Its corners are uniform in the box; what lies between them is not, and keeps away from the limits. With
`boundary`, that share of the path runs along the box's faces instead: one input goes to its nearer limit (half of the time a second one
too, a quarter of the time a third, and so on), stays there while the others hit and run, and is released after `STRETCH`. `evenly` gives
faces of every dimension the same share of that time instead: one input held as often as eight of nine.

Lengths are Euclidean in normalized actuation: one input's whole range is 2, two random poses of nine inputs are 2.4 apart.
"""
import numpy as np

STRETCH = 10.0              # path length spent inside, or on one face, before changing over: about 20 moves


def Move(x, free, rng):
    """One hit-and-run move from `x` that changes only the inputs `free`."""
    d = rng.standard_normal(len(free))
    forward = ((np.sign(d) - x[free]) / d).min()                # until the first input meets its limit, one way
    backward = ((-np.sign(d) - x[free]) / d).max()              # and the other
    y = x.copy()                                                # where several inputs are at a limit the chord may have no length
    y[free] = np.clip(x[free] + (backward + rng.random() * (forward - backward)) * d, -1.0, 1.0)
    return y


def Walk(num_inputs, length, rng, boundary=0.0, evenly=False):
    """Corners `[K, num_inputs]` of a path of at least `length`, from a uniformly random start; `boundary` is the share along faces."""
    if not 0.0 <= boundary < 1.0:
        raise ValueError(f"the share of the path along the boundary must be in [0, 1), not {boundary}")
    x = rng.uniform(-1.0, 1.0, num_inputs)
    corners, everything = [x], np.arange(num_inputs)
    inside = along = 0.0                                        # path length so far, by kind
    while inside + along < length:
        free, spent, on_face = everything, 0.0, along < boundary * (inside + along)
        if on_face:
            count = int(rng.integers(1, num_inputs)) if evenly else min(int(rng.geometric(0.5)), num_inputs - 1)
            held = rng.choice(num_inputs, count, replace=False)
            free = np.setdiff1d(everything, held)
            y = x.copy()
            y[held] = np.where(x[held] < 0.0, -1.0, 1.0)
            spent, x = np.linalg.norm(y - x), y
            corners.append(x)
        while spent < STRETCH:
            y = Move(x, free, rng)
            spent += np.linalg.norm(y - x)
            corners.append(y)
            x = y
        inside, along = inside + (not on_face) * spent, along + on_face * spent
    return np.array(corners)


def Trail(u, lag, step):
    """What an arm that follows its command `u` (sampled every `step` of path length, driven at constant speed) has reached at each sample,
    x' = (u - x) / tau with `lag` = tau times that speed, the path length it trails behind. The exact solution for a command that is
    straight between samples."""
    keep = np.exp(-step / lag)
    x = np.empty_like(u)
    x[0] = u[0]
    for i in range(1, len(u)):
        slope = (u[i] - u[i - 1]) * (lag / step)                # how far it trails once it has settled into this straight piece
        x[i] = u[i] - slope + (x[i - 1] - u[i - 1] + slope) * keep
    return x


def Hurry(u, wait):
    """What the same arm has reached when it is sent from pose to pose, `u [N, n]`, its command jumping, and each is recorded `wait` lags later."""
    keep = np.exp(-wait)
    x = np.empty_like(u)
    x[0] = u[0]
    for i in range(1, len(u)):
        x[i] = u[i] + (x[i - 1] - u[i]) * keep
    return x


def Scatter(count, num_inputs, step, length, rng):
    """`[count, num_inputs]`: random errors of size 1 on each input, at samples `step` of path length apart. `length` 0: a new one at every sample. Otherwise it
    changes along the path, its correlation falling to 1/e over `length` (an Ornstein-Uhlenbeck process, exact at the samples, as large at the start as anywhere)."""
    e = rng.standard_normal((count, num_inputs))
    if length:
        keep = np.exp(-step / length)
        for i in range(1, count):
            e[i] = keep * e[i - 1] + np.sqrt(1.0 - keep ** 2) * e[i]
    return e


def Samples(corners, step):
    """The path sampled every `step` of its length, `[N, num_inputs]`: a recording at constant speed."""
    lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    keep = np.concatenate([[True], lengths > 0.0])              # a move may have no length where several inputs are at a limit
    corners, along = corners[keep], np.concatenate([[0.0], np.cumsum(lengths[lengths > 0.0])])
    at = np.arange(0.0, along[-1], step)
    return np.stack([np.interp(at, along, column) for column in corners.T], axis=1)
