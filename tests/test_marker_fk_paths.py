"""Recordings made in motion: the walk through the actuation box (src/marker_fk/paths.py), its simulation (scripts/marker_fk/make_walk.py) and what
`fit.py` holds out of it.

Tiers (tests/_tiers.py): `fast` only, seconds on one CPU core; no Drake, no JAX (the arm is a stand-in here).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import _tiers  # noqa: E402
from src.marker_fk.paths import STRETCH, Samples, Walk  # noqa: E402


def test_the_walk_is_uniform_and_stays_in_the_box():
    from scipy.stats import kstest
    corners = Walk(9, 20000.0, np.random.default_rng(0))
    assert np.abs(corners).max() <= 1.0 and len(corners) > 30000
    ## Hit-and-run's corners are uniform in the box; thinned to where they no longer remember each other.
    thin = corners[::100]
    assert min(kstest(column, "uniform", args=(-1.0, 2.0)).pvalue for column in thin.T) > 1e-3
    assert np.abs(np.corrcoef(thin.T) - np.eye(9)).max() < 0.25
    length = np.linalg.norm(np.diff(corners, axis=0), axis=1).sum()
    assert 20000.0 <= length < 20000.0 + STRETCH + 6.0
    assert np.array_equal(corners, Walk(9, 20000.0, np.random.default_rng(0)))
    print("PASS the walk stays in the box, its corners are uniform there, and the same seed walks the same path")


def test_the_share_along_the_faces():
    s = Samples(Walk(9, 20000.0, np.random.default_rng(1), 0.5), 0.05)
    held = (np.abs(s) == 1.0).sum(axis=1)
    share = np.bincount(held, minlength=10) / len(s)
    assert 0.44 < 1.0 - share[0] < 0.52, share                 # half the path, less the ways to a face
    along = share[1:] / share[1:].sum()
    assert np.allclose(along[:4], [0.5, 0.25, 0.125, 0.0625], atol=0.05), along
    assert np.abs(s).max() <= 1.0 and (np.abs(Samples(Walk(9, 2000.0, np.random.default_rng(1)), 0.05)) == 1.0).sum() == 0
    print(f"PASS {100 * (1 - share[0]):.0f}% of the path has a rod at its limit, one of them half of that time, two a quarter, and so on")


def test_faces_of_every_dimension_can_share_evenly():
    s = Samples(Walk(9, 40000.0, np.random.default_rng(3), 0.5, evenly=True), 0.05)
    share = np.bincount((np.abs(s) == 1.0).sum(axis=1), minlength=10) / len(s)
    along = share[1:9] / share[1:].sum()
    assert 0.42 < 1.0 - share[0] < 0.52 and share[9] < 0.01 and np.allclose(along, 0.125, atol=0.03), share
    assert np.array_equal(Walk(9, 500.0, np.random.default_rng(4), 0.5), Walk(9, 500.0, np.random.default_rng(4), 0.5, evenly=False))
    print(f"PASS evenly: with a rod at its limit {100 * (1 - share[0]):.0f}% of the path, one to eight of them for {100 * along.min():.0f} to {100 * along.max():.0f}% of that each")


def test_samples_are_evenly_spaced():
    corners = Walk(9, 500.0, np.random.default_rng(2), 0.5)
    s = Samples(corners, 0.05)
    steps = np.linalg.norm(np.diff(s, axis=0), axis=1)
    length = np.linalg.norm(np.diff(corners, axis=0), axis=1).sum()
    assert steps.max() <= 0.05 + 1e-12 and np.median(steps) > 0.05 - 1e-9 and abs(len(s) - length / 0.05) <= 1
    assert np.array_equal(s[0], corners[0])
    print("PASS samples lie on the path, one step of its length apart (less across a corner)")


def test_the_arm_trails_its_command():
    from src.marker_fk.paths import Trail
    step, lag = 0.05, 0.3
    ## Along a straight line it falls behind by the lag and stays there; stopped, it closes in by e per lag.
    line = np.outer(step * np.arange(400), [0.6, 0.8])
    x = Trail(np.concatenate([line, np.repeat(line[-1:], 60, axis=0)]), lag, step)
    behind = np.linalg.norm(line - x[:400], axis=1)
    assert np.allclose(behind, lag * (1 - np.exp(-step * np.arange(400) / lag)), atol=1e-12) and abs(behind[-1] - lag) < 1e-9
    assert np.allclose(np.linalg.norm(x[399:] - line[-1], axis=1), lag * np.exp(-step * np.arange(61) / lag), atol=1e-9)
    ## On a walk, against small steps of the equation itself.
    u = Samples(Walk(9, 30.0, np.random.default_rng(4), 0.5), step)
    x, y, fine = Trail(u, lag, step), u[0].copy(), 400
    for a, b in zip(u, u[1:]):
        for k in range(fine):
            y += (a + (b - a) * (k + 0.5) / fine - y) * (step / fine / lag)
    assert np.abs(y - x[-1]).max() < 1e-3 and np.abs(x).max() <= 1.0
    ## Sent from pose to pose it closes the same share of every step.
    from src.marker_fk.paths import Hurry
    poses = np.random.default_rng(5).uniform(-1, 1, (6, 9))
    reached = Hurry(poses, np.log(50.0))
    assert np.allclose(reached[1:] - poses[1:], 0.02 * (reached[:-1] - poses[1:])) and np.array_equal(reached[0], poses[0])
    print("PASS an arm that lags trails by speed times lag on a straight line, closes in when the command stops, and stays in the box")


def test_the_scatter():
    from scripts.marker_fk.make_walk import course
    from src.marker_fk.paths import Trail
    args = lambda **k: argparse.Namespace(**dict(dict(seed=0, boundary=0.0, evenly=False, poses=0, wait=0.0, length=2000.0, step=0.05, lag=1.0, force_error=0.0, error_length=0.0), **k))  # noqa: E731
    corners, u, lagged, shown = course(args(), 9)
    ## Without it, everything is what earlier recordings were made of.
    assert np.array_equal(corners, Walk(9, 2000.0, np.random.default_rng(np.random.SeedSequence([0, 0])))) and np.array_equal(u, Samples(corners, 0.05)[:40000])
    assert np.array_equal(shown, Trail(u, 1.0, 0.05)) and np.array_equal(lagged(0.98), Trail(u, 0.98, 0.05))
    evenly = course(args(length=300.0, boundary=0.5, evenly=True), 9)[0]
    assert np.array_equal(evenly, Walk(9, 300.0, np.random.default_rng(np.random.SeedSequence([0, 500, 1])), 0.5, True))
    for length, near, far in ((0.0, 0.0, 0.0), (1.0, np.exp(-0.05), np.exp(-1.0))):
        c, command, corrected, scattered = course(args(force_error=0.5, error_length=length), 9)
        ## The path and every command, corrected or not, are untouched: only what the cameras see scatters.
        assert np.array_equal(c, corners) and np.array_equal(command, u) and np.array_equal(corrected(0.98), lagged(0.98))
        e = (scattered - shown) / 0.005
        assert abs(e.mean()) < 0.05 and np.allclose(e.std(axis=0), 1.0, atol=0.08) and np.abs(np.corrcoef(e.T) - np.eye(9)).max() < 0.15, (e.mean(), e.std(axis=0))
        after = lambda k: float((e[:-k] * e[k:]).mean() / (e ** 2).mean())  # noqa: E731
        assert abs(after(1) - near) < 0.01 and abs(after(20) - far) < 0.04, (length, after(1), after(20))
        assert 0.7 < np.abs(e[:20]).mean() / np.sqrt(2 / np.pi) < 1.3          # as large at the start as anywhere
        ## A longer recording begins like a shorter one.
        assert np.array_equal(course(args(length=500.0, force_error=0.5, error_length=length), 9)[3], scattered[:10000])
    print("PASS the scatter: its size, how fast it changes, and that neither the path nor any command knows of it")


def test_whole_stretches_are_held_out():
    from scripts.marker_fk import fit
    args = lambda **k: argparse.Namespace(**dict(dict(n=1003, seed=0, subset=0), **k))  # noqa: E731
    held, kept = fit.split_rows(args(hold_out_block=50))
    assert sorted(np.concatenate([held, kept])) == list(range(1003))
    blocks = sorted(set(held // 50))
    assert len(blocks) == 2 and all(set(range(50 * b, min(50 * b + 50, 1003))) <= set(held) for b in blocks)
    ## Without blocks, and for a bundle that has never heard of them, the split is the one every earlier fit used.
    order = np.random.default_rng(fit.repeat_seed(args(), 1)).permutation(1003)
    for old in (args(), args(hold_out_block=1)):
        held, kept = fit.split_rows(old)
        assert np.array_equal(held, order[:100]) and np.array_equal(kept, order[100:])
    print("PASS whole stretches of a path are held out; settled recordings are split as before")


def test_the_simulation_keeps_the_order():
    from scripts.marker_fk.make_walk import simulate
    turn = np.tile(np.eye(3), (4, 1, 1))

    def arm(u):
        assert len(u) == 4                                      # always the compiled batch
        return dict(markers=np.repeat(u[:, None, :3], 2, axis=1), tip_position=u[:, :3], tip_rotation=turn, ok=u[:, 0] < 0.5)
    u = np.random.default_rng(3).uniform(-1, 1, (11, 9))
    markers, tip, ok = simulate(arm, u, 4)
    assert np.array_equal(markers[:, 1], u[:, :3]) and np.allclose(tip, u[:, :3] + [0, 0, 0.1]) and np.array_equal(ok, u[:, 0] < 0.5)
    print("PASS every sample comes back in its place, also from a last, partly filled batch")


def test_settling_times():
    from scripts.marker_fk import report_motion as r
    lag = 1.0 / r.TAUS                                          # one lag, in settling times
    assert abs(r.settling_times_settled([50.0], 1.0) - 1.0) < 1e-12        # to 2% of the step: that is the settling time
    assert abs(r.settling_times_settled([100.0, 100.0, 0.5], 1.0) - 2 * np.log(100.0) * lag) < 1e-12       # a step smaller than the error needs no wait
    ## Followed step by step: at speed e / tau the shape trails its command by e, and a path of S takes S tau / e.
    speed, dt, command, shape = 2.0 / lag, lag / 1000, 0.0, 0.0
    for _ in range(20000):
        command += speed * dt
        shape += (command - shape) * dt / lag
    assert abs((command - shape) - 2.0) < 0.01 and abs(r.settling_times_moving(command, 2.0) - 20000 * dt) < 1e-9
    assert abs(r.equal_size([(1000, 10.0), (10000, 1.0)], 10 ** 0.5) - 1000 * 10 ** 0.5) < 1e-6 and r.equal_size([(1000, 10.0), (10000, 1.0)], 0.5) is None
    assert r.NAME.match("recipe_walk_L3000_wd1e-6_k0").groups() == ("walk", "3000", "1e-6", "0") and r.NAME.match("chain_n1000_m0_f0_k0") is None
    assert r.LAGGING.match("lag0.3_faces_L10000_corrected_0.8_k0").groups() == ("lag", "0.3", "faces", "10000", "corrected_0.8", "0")
    assert r.LAGGING.match("wait0.25_settled_n10000_actuation_k0").groups()[:4] == ("wait", "0.25", "settled", "10000")
    ## A path of 10 at a speed that leaves the arm 0.1 behind takes 100 lags.
    assert abs(r.recording_time("lag", 0.1, 10) - 100 * lag) < 1e-12 and r.recording_time("wait", 0.25, 8) == 2.0
    print("PASS recording times: waiting at a pose and trailing in motion, both checked against the lag they come from")


def test_the_lag_is_read_off_the_losses():
    import json
    import tempfile
    from scripts.marker_fk import report_motion as r
    loss = lambda x: 3e-5 + 0.8 * (x - 1.004) ** 2  # noqa: E731
    assert abs(r.lowest([(x, loss(x)) for x in (0.9, 0.97, 0.99, 1.0, 1.02, 1.1)]) - 1.004) < 1e-9
    assert r.lowest([(0.9, 1.0), (0.95, 0.5), (1.0, 0.1)]) == 1.0          # lowest at an end: no parabola through it
    with tempfile.TemporaryDirectory() as d:
        for x in (0.98, 0.99, 1.0, 1.01, 1.02):
            for tail, extra in (("", 0.0), ("_noise0.3", 1e-3)):
                os.makedirs(f"{d}/scan_wait0.25_settled_n1000_{x:g}{tail}")
                with open(f"{d}/scan_wait0.25_settled_n1000_{x:g}{tail}/bundle.json", "w") as f:
                    json.dump(dict(fit=dict(val_loss=loss(x) + extra)), f)
        assert [line[:4] for line in r.lag_scan(d)] == [["wait0.25_settled_n1000", "0", 5, "1.0040"], ["wait0.25_settled_n1000", "0.3", 5, "1.0040"]], r.lag_scan(d)
        assert r.read_fits(d) == {} and r.speed_table(d) == []                # a scan's short fits stay out of the tables
    print("PASS the lag a recording points to: the lowest held-out loss, between the values tried")


def test_noisy_recordings_choose_for_themselves():
    import json
    import tempfile
    from scripts.marker_fk import report_motion as r
    tip = lambda v: dict(fingertip_mm=dict(q50=v, q99=10 * v, max=30 * v))  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        for name, loss, error, noise in (("lag1_walk_slow_L1000_corrected_0.9981_wd0.1_k0", 3e-3, 5.0, 0.3), ("lag1_walk_slow_L1000_corrected_0.9981_wd0.3_k0", 2e-3, 6.0, 0.3),
                                         ("lag1_walk_slow_L1000_corrected_1.0023_wd0.1_k1", 1e-3, 7.0, 0.3), ("lag1_walk_slow_L1000_corrected_1.0023_wd0.3_k1", 4e-3, 4.0, 0.3)):
            os.makedirs(f"{d}/{name}")
            with open(f"{d}/{name}/bundle.json", "w") as f:
                json.dump(dict(fit=dict(val_loss=loss, args=dict(force_error=0.5, marker_noise_mm=noise)), errors=tip(error)), f)
        lines = r.noisy_table(d)
        ## By held-out loss, never by the error against the truth, which a real recording does not know.
        assert [line[:5] + line[6:] for line in lines] == [["walk, an error that changes along the path", "1,000", 1, "0.9981", "0.3", "6.00", "60.0", "180", "256"],
                                                           ["walk, an error that changes along the path", "1,000", 2, "1.0023", "0.1", "7.00", "70.0", "210", "256"]], lines
        assert r.speed_table(d) == [] and r.read_fits(d) == {} and r.lag_scan(d) == []           # never among the exact ones
        assert r.SCAN.match("scan_lag1_walk_fresh_k2_L1000_0.97_noise0.3").groups() == ("lag1_walk_fresh_k2_L1000", "0.97", "0.3")
        os.makedirs(f"{d}/lag1_walk_fresh_L1000_corrected_1.0023_wd0.3_k1")
        with open(f"{d}/lag1_walk_fresh_L1000_corrected_1.0023_wd0.3_k1/bundle.json", "w") as f:
            json.dump(dict(fit=dict(val_loss=1.0, args=dict(force_error=0.0, marker_noise_mm=0.3)), errors=tip(1.0)), f)
        try:
            r.noisy_table(d)
        except SystemExit as error:
            assert "without noise or scatter" in str(error), error
        else:
            raise AssertionError("an exact fit passed for a noisy one")
    print("PASS each noisy recording chooses its weight decay by its own held-out loss, and stays out of the exact tables")


def test_places_of_the_solutions():
    import json
    import tempfile
    from scripts.marker_fk import error_at_solutions as at
    half = np.sqrt(0.5)
    assert np.allclose(at.approach_axis([[2.0, 0, 0, 0], [half, half, 0, 0], [half, 0, half, 0]]), [[0, 0, 1], [0, -1, 0], [1, 0, 0]])     # as it is; a quarter turn about x, about y
    cell = lambda u, ok=True: dict(config=[u] * 9, feasible=ok, levels={"0": [dict(ee_position=[1.0, 2.0, 3.0], ee_wxyz=[1.0, 0, 0, 0])]})  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        for tag, task, cells in (("grasp", "mug", [cell(0.1), cell(0.2, ok=False)]), ("grasp_again", "mug", [cell(0.3)]), ("pose", "pose", [cell(0.4)]), ("grasp_anchor-mug_position", "mug", [cell(0.5)])):
            os.makedirs(f"{d}/{tag}")
            with open(f"{d}/{tag}/on_arm.json", "w") as f:
                json.dump(dict(task=task, cells=cells), f)
        places = at.solutions(f"{d}/*/on_arm.json")
    assert {task: sorted(u[:, 0]) for task, (u, _) in places.items()} == {"grasps": [0.1, 0.3], "grasps, mug's position only": [0.5], "poses": [0.4]}
    assert all(np.allclose(tips, [1.0, 2.0, 3.0 + at.FINGERTIP]) for _, tips in places.values())
    print("PASS the solutions of accurate runs, solved cells only, by task, with the fingertip the arm really reached")


if __name__ == "__main__":
    _tiers.run({"fast": [test_the_walk_is_uniform_and_stays_in_the_box, test_the_share_along_the_faces, test_faces_of_every_dimension_can_share_evenly, test_samples_are_evenly_spaced, test_the_arm_trails_its_command, test_the_scatter,
                         test_whole_stretches_are_held_out, test_the_simulation_keeps_the_order, test_settling_times, test_the_lag_is_read_off_the_losses,
                         test_noisy_recordings_choose_for_themselves, test_places_of_the_solutions]})
