"""The fast target sampler draws EXACTLY the plain sampler's targets (src/fast_target_sampling.py).

Toy problems, no plant: the same targets in the same order and the same generator state after,
for several seeds, target counts, block sizes, with and without the reach pre-reject, the
batched (noisy, within `pad`) points and the screen; and the cap trips on the same draw.

Tiers (tests/_tiers.py): `fast` only, ~1 s on one CPU core.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _tiers                                                             # noqa: E402
from src.fast_target_sampling import SampleShelfTargetsFast                # noqa: E402
from src.target_screening import SampleShelfTargets                        # noqa: E402

REGIONS = [(np.array([0.6, 0.0, 0.0]), 0.3, np.array([-0.1, -0.1, -0.1]),
            np.array([0.1, 0.1, 0.1])),
           (np.array([-0.5, 0.4, 0.2]), -1.0, np.array([-0.05, -0.2, -0.1]),
            np.array([0.05, 0.2, 0.1]))]


class _Pose:
    def __init__(self, p):
        self.p = p

    def translation(self):
        return self.p


def _point(q):
    """A toy 'FK': the containment point of a draw [b (2) | arm (3)]."""
    return np.array([q[0] + 0.5 * np.cos(q[2]) * q[3], q[1] + 0.5 * np.sin(q[2]) * q[3],
                     0.3 * q[4]])


def _draw(rng):
    return np.concatenate([rng.uniform(-1, 1, 2), rng.uniform(-np.pi, np.pi, 1),
                           rng.uniform(0, 1, 2)])


def _collision_free(q):
    return np.linalg.norm(q[:2]) > 0.5 and q[4] < 0.9


def _screen(X):
    return X.translation()[2] > 0.25


def _reach_ok(q):
    """Rigorous: |point - b| <= 0.5 in x-y, |z| <= 0.3, so a base this far is out."""
    from src.shelf_regions import DistanceToShelfCompartments
    return DistanceToShelfCompartments(np.array([q[0], q[1], 0.0]), REGIONS) <= 0.5 + 0.3 + 1e-9


def _block_points(qs):
    noise = np.random.default_rng(len(qs)).uniform(-5e-9, 5e-9, (len(qs), 3))
    return np.array([_point(q) for q in qs]) + noise


def _both(seed, n, **fast):
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed)
    qs1, st1 = SampleShelfTargets(n, draw=lambda: _draw(r1), collision_free=_collision_free,
                                  target_pose=lambda q: _Pose(_point(q)), regions=REGIONS,
                                  screen=_screen, max_consecutive_rejections=10**6)
    qs2, st2 = SampleShelfTargetsFast(n, r2, lambda: _draw(r2), _collision_free,
                                      lambda q: _Pose(_point(q)), REGIONS, screen=_screen,
                                      max_consecutive_rejections=10**6, **fast)
    return qs1, st1, r1, qs2, st2, r2


def test_fast_sampler_is_exact():
    cases = 0
    for seed in range(4):
        for n in (1, 3, 7):
            for fast in (dict(block=1), dict(block=64), dict(block=1000, reach_ok=_reach_ok),
                         dict(block=257, reach_ok=_reach_ok, block_points=_block_points,
                              pad=1e-6)):
                qs1, st1, r1, qs2, st2, r2 = _both(seed, n, **fast)
                assert len(qs1) == len(qs2) == n
                assert all(np.array_equal(a, b) for a, b in zip(qs1, qs2)), (seed, n, fast)
                assert st1["drawn"] == st2["drawn"] and st1["accepted"] == st2["accepted"]
                assert r1.bit_generator.state == r2.bit_generator.state, (seed, n, fast)
                assert np.array_equal(r1.uniform(size=3), r2.uniform(size=3))
                cases += 1
    print(f"PASS the fast sampler returns the plain sampler's targets and generator state "
          f"({cases} cases)")


def test_fast_sampler_counts_and_trips_alike():
    qs1, st1, _, qs2, st2, _ = _both(5, 20, block=128, reach_ok=_reach_ok,
                                     block_points=_block_points)
    rejected = (st2["reach_rejected"] + st2["containment_rejected"] + st2["collision_rejected"]
                + st2["penetration_rejected"])
    assert rejected + st2["accepted"] == st2["drawn"] and st2["sampler"] == "fast"
    assert min(st2[k] for k in ("reach_rejected", "containment_rejected", "collision_rejected",
                                "penetration_rejected")) > 0, st2
    msgs = []
    for fn in ("plain", "fast"):
        rng = np.random.default_rng(0)
        try:
            if fn == "plain":
                SampleShelfTargets(1, draw=lambda: _draw(rng), collision_free=lambda q: False,
                                   target_pose=lambda q: _Pose(_point(q)), regions=REGIONS,
                                   max_consecutive_rejections=500)
            else:
                SampleShelfTargetsFast(1, rng, lambda: _draw(rng), lambda q: False,
                                       lambda q: _Pose(_point(q)), REGIONS,
                                       max_consecutive_rejections=500, block=64)
        except RuntimeError as exc:
            msgs.append(str(exc))
    assert len(msgs) == 2 and all("from 501 draws" in m for m in msgs), msgs
    print("PASS the counters add up, and the cap trips on the same draw")


GROUPS = {"fast": [test_fast_sampler_is_exact, test_fast_sampler_counts_and_trips_alike]}

if __name__ == "__main__":
    sys.exit(_tiers.run(GROUPS))
