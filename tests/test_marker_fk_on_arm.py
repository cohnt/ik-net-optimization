"""The on-arm check and the report that turns it into the study's numbers.

The report is checked on hand-written `summary.json` / `on_arm.json` files whose answers are worked out
in the comments. The one end-to-end case runs the driver in joint space on the throwaway bundle of
`test_marker_fk_program.py` and compares what `check_on_arm.py` stores with the bundle and the exact
model evaluated here.

Tiers (tests/_tiers.py): `fast` on one CPU core; there is no `slow` group.
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(os.path.dirname(os.path.realpath(__file__)))

import _tiers  # noqa: E402
from scripts.marker_fk import check_on_arm, report_on_arm as report, summary_tables  # noqa: E402

def close(value, expected):
    assert value is not None and abs(value - expected) < 1e-9, (value, expected)


def draw(axis=1.0, height=0.0, distance=2.0, shift=0.0, converged=True):
    """`distance` (mm) is between finger and mug; everything else is clear."""
    if not converged:
        return dict(converged=False)
    return dict(converged=True, axis_mm=axis, height_mm=height, fingertip_shift_mm=shift,
                distances_mm=dict(finger_mug=distance, arm_other=8.0))


def pose_draw(position=1.0, rotation=0.0, distance=2.0):
    return dict(converged=True, position_mm=position, rotation_deg=rotation, fingertip_shift_mm=0.0,
                distances_mm=dict(arm_arm=distance))


def write_json(directory, name, data):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, name), "w") as f:
        json.dump(data, f)


def write_marker(directory, task, grid_hash, n_targets, n_guesses, arms, solver="ipopt", start="native",
                 extra=None, **more):
    """`arms = {name: {(target, guess): (feasible, on-arm entry or None)}}`; None is a cell the
    solver left without a configuration. `extra(arm, target, guess)` adds fields to a record."""
    records, cells = {}, []
    for name, table in arms.items():
        records[name] = []
        for (t, g), (feasible, entry) in table.items():
            record = dict(target=t, guess=g, feasible=feasible, fail_reason="" if feasible else "collision",
                          **(extra(name, t, g) if extra else {}))
            if entry is not None:
                record["config"] = [0.1 * t, 0.1 * g]
                cells.append(dict(entry, arm=name, target=t, guess=g, feasible=feasible,
                                  config=record["config"]))
            records[name].append(record)
    meta = dict(fk="marker", task=task, solver=solver, start=start, grid_hash=grid_hash, rung="gvs",
                bundle="b", bundle_sha="0123456789ab", bundle_scene="plain", overrides={},
                exact_scene_fingerprint=f"exact-{task}", scene_fingerprint=f"solve-{task}",
                wall_time=180.0, gpu_name="V100", cpu_model="Xeon",
                bundle_errors=dict(fingertip_mm=dict(q50=1.5, q99=4.5), body_worst_mm=dict(q99=7.0)))
    meta.update(more)
    write_json(directory, "summary.json", dict(metadata=meta, n_targets=n_targets, n_guesses=n_guesses,
                                               records=records))
    write_json(directory, "on_arm.json", dict(format=check_on_arm.FORMAT, bundle_sha=meta["bundle_sha"],
                                              spheres=["a", "b"],
                                              levels=[0.0, 0.1, 1.0], gain_levels=[0.5, 1.0],
                                              cells=cells))
    return directory


def entry(zero, jitter_small, jitter_large, gain_small, gain_large, fingertip=None, spheres=(1.0, 0.0),
          gripper_in=True, spheres_in=True, at_limit=0):
    network = None if fingertip is None else dict(fingertip_mm=fingertip, spheres_mm=list(spheres))
    return dict(levels={"0": [zero], "0.1": jitter_small, "1": jitter_large},
                gain_levels={"0.5": gain_small, "1": gain_large},
                network_error=network, at_limit=at_limit,
                within_margin=None if fingertip is None else dict(gripper=gripper_in, spheres=spheres_in))


def grasp_cells():
    """Four targets, two starts each; the solver's height range is +-40 mm, so 50 with the slack."""
    def twice(*a, **k):
        return [draw(*a, **k), draw(*a, **k)]

    ok, bad = draw(shift=8.0), draw(axis=30.0, shift=8.0)
    cells = {}
    ## (0, 0) holds.
    cells[0, 0] = (True, entry(
        draw(axis=3.0, height=10.0), [draw(shift=1.0), draw(shift=3.0)],
        [draw(shift=10.0), draw(axis=30.0, shift=10.0)], [ok, ok], [draw(shift=20.0)] * 2,
        fingertip=1.0, at_limit=1))
    ## (0, 1) within tolerance but touching, 1 mm deep: does not hold unless that much is allowed.
    failing = [twice(shift=2.5, distance=-1.0), twice(shift=10.0, axis=30.0),
               twice(shift=8.0, axis=30.0), twice(shift=20.0, axis=30.0)]
    cells[0, 1] = (True, entry(draw(axis=2.0, distance=-1.0), *failing, fingertip=2.0, spheres_in=False))
    ## (1, 0) 12 mm off the axis and 55 mm low.
    cells[1, 0] = (True, entry(draw(axis=12.0, height=-55.0), *failing, fingertip=3.0,
                               gripper_in=False, spheres_in=False))
    ## (1, 1) not solved on the network, though the arm would hold: counts against.
    held = [twice(shift=1.0), twice(shift=1.0), twice(shift=1.0), twice(shift=1.0)]
    cells[1, 1] = (False, entry(draw(), *held, fingertip=1000.0, spheres=(1000.0, 1000.0), at_limit=5))
    ## (2, 0) solved, but no configuration was stored.
    cells[2, 0] = (True, None)
    ## (2, 1) the exact model did not converge at the solution. One large-jitter draw still holds, and
    ## has no shift because there is no error-free landing to measure from.
    lost = [draw(converged=False)] * 2
    cells[2, 1] = (True, entry(draw(converged=False), lost,
                               [draw(converged=False), draw(shift=None)], lost, lost, at_limit=2))
    ## (3, 0) 6 mm off: holds from the 7 mm tolerance up.
    cells[3, 0] = (True, entry(
        draw(axis=6.0), [draw(shift=2.0), draw(axis=30.0, shift=4.0)], twice(axis=30.0, shift=10.0),
        [ok, ok], twice(axis=30.0, shift=20.0), fingertip=4.0))
    ## (3, 1) 17 mm off: holds only at 20 mm.
    cells[3, 1] = (True, entry(draw(axis=17.0), *failing, fingertip=5.0, spheres=(1.0, 10.0),
                               gripper_in=False))
    return cells


def test_grasp_numbers():
    with tempfile.TemporaryDirectory() as scratch:
        ## (0, 1) is the slow cell; the unsolved (1, 1) stopped on the clock.
        run = write_marker(os.path.join(scratch, "m"), "mug", "h-mug", 4, 2, dict(numerical=grasp_cells()),
                           extra=lambda _, t, g: dict(iterations=10 + 90 * ((t, g) == (0, 1)), wall_time=1.0 + t,
                                                      timed_out=(t, g) == (1, 1)))
        rows, comparisons = report.report([run])
        assert len(rows) == 1 and comparisons == []
        r = rows[0]
        ## Solved: all but (1, 1). Holds: (0, 0) and (3, 0), over all 8 cells.
        assert (r["cells"], r["solved"], r["holds"]) == (8, 7, 2)
        close(r["solved_share"], 7 / 8)
        close(r["holds_share"], 2 / 8)
        close(r["holds_of_solved"], 2 / 7)
        assert r["works"] is False and r["held"] == [[0, 0], [3, 0]]
        ## Per target: 1/2, 0, 0, 1/2, so resampled shares lie between 0 and 1/2.
        assert 0.0 <= r["holds_ci"][0] < 0.25 < r["holds_ci"][1] <= 0.5
        ## Seconds over the seven solved cells: 1, 1, 2, 3, 3, 4, 4.
        assert r["solving"] == dict(unsolved=1, clock=1, budget=0, reasons=dict(collision=1), iterations=10,
                                    wall_s=3.0)
        ## Targets: every one has a solved start; only 0 and 3 have a holding one.
        assert (r["targets"], r["targets_solved"], r["targets_holds"]) == (4, 4, 2)
        close(r["targets_holds_share"], 0.5)
        assert r["failures"] == dict(
            no_config=1, unconverged=1, contact=1, position=2, rotation_or_height=1,
            pairs=dict(finger_mug=1, gripper_other=0, arm_other=0, arm_arm=0, other=0))
        ## 5 mm: (0,0). 7-15: + (3,0); (1,0) stays out on height. 20 up: + (3,1). Allowing an overlap: + (0,1).
        for tol, held in (("5", 1), ("7", 2), ("10", 2), ("15", 2), ("20", 3), ("30", 3)):
            close(r["curve"]["0"][tol], held / 8)
            close(r["curve"]["2"][tol], (held + 1) / 8)
        assert r["overlaps_mm"] == dict(finger_mug=1.0, gripper_other=None, arm_other=None, arm_arm=None, other=None)

        n = r["network"]
        ## Solved cells with errors: (0,0) (0,1) (1,0) (3,0) (3,1): fingertip 1..5.
        assert n["cells"] == 5 and n["sphere"] == "b"
        close(n["fingertip_q50"], 3.0)
        close(n["fingertip_q99"], 4.96)
        close(n["sphere_q99"], 9.6)                      # sphere b: [0, 0, 0, 0, 10]
        assert (n["test_fingertip_q50"], n["test_fingertip_q99"], n["test_sphere_q99"]) == (1.5, 4.5, 7.0)
        close(n["within_gripper"], 3 / 5)
        close(n["within_spheres"], 3 / 5)
        close(n["within_both"], 2 / 5)
        close(n["at_limit"], 2 / 6)                      # (0,0) and (2,1) of the six with a config

        jitter, gain = r["execution"]["jitter"], r["execution"]["gain"]
        small, large = jitter["levels"]
        ## 0.1%: (0,0) 2/2, (3,0) 1/2. Shifts 1, 3, 2, 4 and six of 2.5.
        close(small["holds_share"], 1.5 / 8)
        close(small["shift_q50"], 2.5)
        close(small["shift_q95"], 3.55)
        ## 1%: (0,0) 1/2 and (2,1) 1/2; (1,1)'s draws never count.
        close(large["holds_share"], 1.0 / 8)
        ## Contact allowed: at 0.1% also both draws of (0,1), (1,0) and (3,1), 1 mm deep. At 1% the misses are
        ## 30 mm off, so only the widest tolerance takes them in: all but (2,1)'s unconverged draw.
        close(small["curve"]["2"]["10"], 4.5 / 8)
        close(large["curve"]["20"]["10"], 1.0 / 8)
        close(large["curve"]["0"]["30"], 5.5 / 8)
        close(large["shift_q50"], 10.0)
        close(gain["levels"][0]["holds_share"], 0.25)
        close(gain["levels"][1]["holds_share"], 0.125)
        ## By shift, only (0,0) and (3,0) count. Jitter: 1, 2 and 3 hold, 4 does not, one of four at 10
        ## holds. Gain: all four at 8 mm hold, two of four at 20.
        assert jitter["by_shift"] == [[0, None], [1, 1.0], [1, 1.0], [2, 0.5], [0, None], [0, None], [4, 0.25],
                                      [0, None]]
        assert gain["by_shift"] == [[0, None]] * 5 + [[4, 1.0], [0, None], [4, 0.5]]

        assert "margins:" not in report.render(rows, comparisons)
        rows[0]["margins"] = dict(tip_margin=0.006, body_margins=[0.002, 0.016], cut=dict(tip=0.005, spheres=1),
                                  asked=dict(tip=0.011, largest_body=0.02))
        text = report.render(rows, comparisons)
        assert ("margins: gripper 6.0 mm, largest sphere 16.0 mm; CUT from 11.0 mm (gripper); 1 spheres CUT, "
                "asked up to 20.0 mm") in text
        rows[0]["margins"] = None
        print(text)
        low, high = (100 * v for v in r["holds_ci"])
        lines = [" ".join(line.split()) for line in text.splitlines()]
        for expected in (
                f"r1 actuation 8 7 (87.5%) 2 (25.0%) {low:.0f}-{high:.0f}% NO 28.6% 4 (100.0%) 2 (50.0%)",
                "r1 * 10 3.00 1 1 0 collision 1",
                "r1 7 2 1 2 1 1 1 1 (1.0) 0 0 0 0",
                "r1 none 12.5% 25.0% 25.0% 25.0% 37.5% 37.5% 37.5%",
                "r1 2 mm 25.0% 37.5% 37.5% 37.5% 50.0% 50.0% 50.0%",
                "r1 5 3.00 / 4.96 1.50 / 4.50 9.60 7.00 60.0% 60.0% 40.0% 33.3%",
                "r1 jitter 0 0.00 / 0.00 25.0% 37.5% 37.5% 37.5% 37.5%",
                "r1 jitter 0.1% 2.50 / 3.55 18.8% 56.2% 56.2% 56.2% 56.2%",
                "r1 jitter - 100% (1) 100% (1) 50% (2) - - 25% (4) -", "r1 gain - - - - - 100% (4) - 50% (4)"):
            assert expected in lines, expected
        with_json = os.path.join(scratch, "report.json")
        report.main([run, "--json", with_json])
        with open(with_json) as f:
            assert json.load(f) == json.loads(json.dumps(dict(rows=rows, comparisons=[])))
    print("PASS grasp: headline, targets, solving, failures, curve, network and execution errors")


def test_grid_agrees():
    """The grid is `holds` counted at every overlap and tolerance, the limits themselves included."""
    rng = np.random.default_rng(0)

    def some(task):
        off, distance = rng.choice([1.0, 5.0, 9.99, 10.0, 10.01, 24.0, 40.0]), rng.choice([-30.0, -5.0, -2.0, 0.0, 0.1, 3.0])
        if rng.random() < 0.1:
            return draw(converged=False)
        return (draw(axis=off, height=rng.choice([-50.0, 0.0, 50.0, 50.01]), distance=distance) if task == "mug"
                else pose_draw(position=off, rotation=rng.choice([0.0, 5.0, 5.01]), distance=distance))

    for task in ("mug", "pose"):
        cells = [[some(task) for _ in range(rng.integers(1, 4))] for _ in range(300)]
        grid = report.hold_grid(cells, task, 40.0, 310)
        for overlap in report.OVERLAP_MM:
            for tol in report.CURVE_MM:
                close(grid[f"{overlap:g}"][f"{tol:g}"],
                      sum(sum(report.holds(d, task, 40.0, tol, overlap) for d in c) / len(c) for c in cells) / 310)
        assert 0.0 < grid["0"]["5"] < grid["20"]["30"] < 1.0
        assert set(v for row in report.hold_grid([], task, 40.0, 310).values() for v in row.values()) == {0.0}
    print("PASS grid: equals the definition at every overlap and tolerance, limits included")


def pose_cell(zero, solved=True):
    held = [zero, zero]
    return (solved, entry(zero, held, held, held, held, fingertip=1.0))


def test_pose_failures():
    with tempfile.TemporaryDirectory() as scratch:
        learned = {(0, 0): pose_cell(pose_draw(position=9.0, rotation=4.0)),
                   (0, 1): pose_cell(pose_draw(rotation=6.0)),
                   (1, 0): pose_cell(pose_draw(position=11.0)), (1, 1): pose_cell(pose_draw(distance=0.0))}
        numerical = {k: pose_cell(pose_draw()) if k == (1, 1) else (False, None) for k in learned}
        run = write_marker(os.path.join(scratch, "m"), "pose", "h-pose", 2, 2,
                           dict(learned=learned, numerical=numerical), solver="svgd")
        ## Another task keeps its own grid, and a run may hold one method only.
        grasp = write_marker(os.path.join(scratch, "g"), "mug", "h-mug", 4, 2, dict(numerical=grasp_cells()))
        rows, comparisons = report.report([run, grasp])
        first, second, _ = rows
        assert (first["method"], first["solved"], first["holds"]) == ("end-effector", 4, 1)
        f = first["failures"]
        assert (f["contact"], f["position"], f["rotation_or_height"], f["pairs"]["arm_arm"]) == (1,) * 4, f
        ## Position tolerance moves, and the allowed overlap; rotation does not. A bare touch is a contact.
        close(first["curve"]["0"]["7"], 0.0)
        close(first["curve"]["0"]["15"], 2 / 4)
        close(first["curve"]["2"]["15"], 3 / 4)
        ## The only cell that holds: its draws did not move and still hold.
        assert second["execution"]["gain"]["by_shift"][0] == [4, 1.0]
        ## One cell each, not the same one; both solved only (1, 1), too few for a cost.
        assert [(c["row"], c["against"], c["only"], c["other_only"], c["shared"], c["cost"])
                for c in comparisons] == [("r1", "r2", 1, 1, 1, None)]
        assert first["solving"]["iterations"] is None and "n/a" in report.render(rows, comparisons)
    print("PASS pose: rotation and contact, one run with both methods")


def test_comparison():
    """Twenty cells. End-effector space holds everywhere but (0, 0), exactly on the 95% bar. Actuation
    space solves targets 0-2 and holds on 0 and 1, so 10 cells against 1: p = 2 (1 + 11) / 2^11."""
    grid = [(t, g) for t in range(4) for g in range(5)]
    learned = {k: pose_cell(pose_draw(position=50.0 if k == (0, 0) else 1.0)) for k in grid}
    numerical = {k: pose_cell(pose_draw(position=1.0 if k[0] < 2 else 50.0), solved=k[0] < 3) for k in grid}

    def extra(arm, t, g):
        slow = arm == "learned"
        return dict(cost=float(t + 1) if slow else 0.5, wall_time=4.0 if slow else 1.0,
                    iterations=30 if slow else 12)

    def write(name, **options):
        arm, cells = (("learned", learned) if name.startswith("E") else ("numerical", numerical))
        return write_marker(os.path.join(scratch, name), "pose", "h-pose", 4, 5, {arm: cells}, extra=extra,
                            **options)

    with tempfile.TemporaryDirectory() as scratch:
        E, A = write("E"), write("A")
        rows, comparisons = report.report([E, A])
        assert [(r["holds"], r["works"]) for r in rows] == [(19, True), (10, False)]
        [c] = comparisons
        assert (c["row"], c["against"], c["only"], c["other_only"], c["better"]) == ("r1", "r2", 10, 1, "end-effector")
        close(c["p"], 24 / 2048)
        ## Cost over the 15 cells of targets 0-2, both solved: medians 2 and 0.5.
        assert (c["shared"], c["cost"], c["other_cost"], c["wall_s"], c["other_wall_s"]) == (15, 2.0, 0.5, 4.0, 1.0)
        lines = [" ".join(line.split()) for line in report.render(rows, comparisons).splitlines()]
        assert "r1 r2 19 / 10 10 / 1 0.012 end-effector 30 / 12 2 / 0.5 15 4.00 / 1.00" in lines

        ## The other start protocol uses the same actuation-space run until it has its own.
        paired = write("E2", start="paired")
        assert [c["against"] for c in report.report([E, paired, A])[1]] == ["r3", "r3"]
        own = write("A2", start="paired")
        assert [c["against"] for c in report.report([E, paired, A, own])[1]] == ["r3", "r4"]
        ## Another solver, bundle or scene is not a partner.
        for options in (dict(solver="svgd"), dict(bundle_sha="fedcba987654"), dict(bundle_scene="margin50")):
            other = write("E3", **options)
            rows, comparisons = report.report([other, A])
            assert comparisons == [dict(row="r1", against=None)], options
            assert "r1 none" + " n/a" * 8 in [" ".join(v.split()) for v in report.render(rows, comparisons).splitlines()]
        ## Seconds of different machines are not put side by side.
        [c] = report.report([write("E4", gpu_name="H200"), A])[1]
        assert (c["wall_s"], c["other_wall_s"], c["cost"]) == (None, None, 2.0)
        for bad, contains in ((dict(scene_fingerprint="edited"), "scene_fingerprint"),
                              (dict(wall_time=60.0), "wall_time"), (dict(collision_bound=0.004), "collision_bound"),
                              (dict(compiled=True), "compiled"), (dict(overrides=dict(max_iter=50)), "overrides")):
            refused([write("E5", **bad), A], contains=contains)
        ## Except the kernel's space, which AL-SVGD's pinned settings name per method, and a flow-only setting.
        assert report.report([write("E6", overrides=dict(svgd_kernel="cz", flow_cuda_graph=True)), A])[1][0]["against"] == "r2"
        refused([E, A, write("A3")], contains="two actuation-space runs")
    print("PASS comparison: McNemar on cells that hold, cost on shared cells, partners, the 95% bar")


def refused(runs, contains):
    try:
        report.report(runs)
    except SystemExit as error:
        assert contains in str(error), error
    else:
        raise AssertionError(f"not refused: {contains}")


def printed(rows, comparisons):
    return [" ".join(line.split()) for line in report.render(rows, comparisons).splitlines()]


def both_spaces(scratch, learned, numerical, extra=None, learned_meta=None, numerical_meta=None, grid=(4, 2)):
    """An end-effector-space run and an actuation-space run of one pose problem."""
    return [write_marker(os.path.join(scratch, name), "pose", "h-pose", *grid, {arm: cells}, extra=extra,
                         **(meta or {}))
            for name, arm, cells, meta in (("E", "learned", learned, learned_meta),
                                           ("A", "numerical", numerical, numerical_meta))]


def four_targets():
    """Four targets, two starts. End-effector space: everything solved; targets 0 and 1 hold, (2, 0) is
    3 mm into contact, (2, 1) 8 mm, target 3 is 50 mm off. Actuation space: (0, 0) solved but 50 mm
    off, (0, 1), (1, 1) and (3, 1) hold, (3, 0) is 3 mm into contact, (1, 0) and target 2 unsolved."""
    ok, off, light = pose_draw(), pose_draw(position=50.0), pose_draw(distance=-3.0)
    learned = {(t, g): pose_cell(ok) for t in (0, 1) for g in (0, 1)}
    learned.update({(2, 0): pose_cell(light), (2, 1): pose_cell(pose_draw(distance=-8.0)),
                    (3, 0): pose_cell(off), (3, 1): pose_cell(off)})
    numerical = {(0, 0): pose_cell(off), (0, 1): pose_cell(ok), (1, 0): pose_cell(ok, solved=False),
                 (1, 1): pose_cell(ok), (2, 0): pose_cell(ok, solved=False), (2, 1): pose_cell(ok, solved=False),
                 (3, 0): pose_cell(light), (3, 1): pose_cell(ok)}
    return learned, numerical


def test_tuned_settings():
    learned, numerical = four_targets()
    with tempfile.TemporaryDirectory() as scratch:
        E, A = both_spaces(
            scratch, learned, numerical,
            learned_meta=dict(overrides=dict(svgd_lr=0.1, svgd_n=64, correction_cost_weight=10.0,
                                             grasp_anchor="mug_position"),
                              checkpoint="/somewhere/flows/flow__step7.pkl", gpu_name=None, seed=3),
            numerical_meta=dict(overrides=dict(svgd_lr=0.3, svgd_n=64), gpu_name=None))
        rows, comparisons = report.report([E, A])
        ## svgd_n is the same on both sides; the correction weight is set on one side only.
        assert comparisons[0]["settings"] == dict(
            end_effector=dict(svgd_lr=0.1, correction_cost_weight=10.0, grasp_anchor="mug_position"),
            actuation=dict(svgd_lr=0.3, correction_cost_weight="default", grasp_anchor="default"))
        lines = printed(rows, comparisons)
        assert ("r1 against r2, settings: end-effector svgd_lr=0.1, correction_cost_weight=10.0, "
                "grasp_anchor=mug_position; actuation svgd_lr=0.3, correction_cost_weight=default, "
                "grasp_anchor=default") in lines
        assert ("seed 3, 4 targets x 2 guesses; settings: svgd_lr=0.1, svgd_n=64, correction_cost_weight=10.0, "
                "grasp_anchor=mug_position") in lines
        assert "seed n/a, 4 targets x 2 guesses; settings: svgd_lr=0.3, svgd_n=64" in lines
        ## Without a GPU the CPU names the machine; only end-effector space has a flow to name.
        assert "machine: Xeon; flow checkpoint: flow__step7.pkl" in lines and "machine: Xeon" in lines
        assert [(r["checkpoint"], r["machine"]) for r in rows] == [("flow__step7.pkl", "Xeon"), (None, "Xeon")]
        assert "across machines" not in report.render(rows, comparisons)
        ## A problem setting that differs is refused, whatever tuned ones differ beside it.
        E, A = both_spaces(scratch, learned, numerical,
                           learned_meta=dict(overrides=dict(svgd_lr=0.1, mug_height=0.02)),
                           numerical_meta=dict(overrides=dict(svgd_lr=0.3)))
        refused([E, A], contains="overrides")
    print("PASS tuned settings are printed with the comparison; a problem setting still refuses it")


def test_summary_tables():
    """Four cells a run. With margins flow A holds everywhere on both tasks, flow B misses one pose cell, and no run solves pose
    target 1; without margins flow B solves it from one start. Actuation space, in a changed setting, misses one grasp."""
    import contextlib
    import io
    grid = [(t, g) for t in range(2) for g in range(2)]
    pose = lambda bad=(): {k: pose_cell(pose_draw(), solved=k not in bad) for k in grid}  # noqa: E731
    grasp = lambda bad=(): {k: (k not in bad, entry(draw(), *[[draw(shift=2.0)]] * 4)) for k in grid}  # noqa: E731
    timed = lambda arm, t, g: dict(wall_time=2.0, cost=1.0)  # noqa: E731
    one = [(1, 0), (1, 1)]

    with tempfile.TemporaryDirectory() as scratch:
        def write(name, cells, scene, checkpoint=None, **more):
            task = "mug" if "grasp" in name else "pose"
            return write_marker(os.path.join(scratch, name), task, f"h-{task}", 2, 2, {"learned" if checkpoint else "numerical": cells},
                                solver="svgd", start="paired" if checkpoint else "native", extra=timed, bundle_scene=scene,
                                scene_fingerprint=f"solve-{task}-{scene}", checkpoint=checkpoint, seed=1, **more)
        A, B = "arm__n6__step9.npz", "arm_rec__n6__step5.npz"
        damped = dict(overrides=dict(svgd_gn_lm=100.0))
        runs = [write("grasp_a", grasp(), "margin100", A), write("grasp_b", grasp(), "margin100", B),
                write("grasp_control", grasp([(0, 0), (0, 1)]), "margin100", A, overrides=dict(grasp_anchor="mug_position")),
                write("grasp_act", grasp([(0, 1)]), "margin100", **damped),
                write("pose_a", pose(one), "body100", A), write("pose_b", pose(one + [(0, 0)]), "body100", B),
                write("pose_act", pose(one), "body100", **damped), write("pose_free", pose([(1, 1)]), "plain", B)]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summary_tables.main(runs)
        text = out.getvalue()
        try:
            summary_tables.main(runs + [write("grasp_again", grasp(), "margin100", A)])
        except SystemExit as error:
            assert "two runs of one configuration" in str(error), error
        else:
            raise AssertionError("one configuration was accepted twice")

    ## `{first words of a heading: {the cells that name a row: its other cells}}`
    tables = {}
    for line in text.splitlines():
        if line.startswith("**"):
            tables[heading := line.strip("*")] = {}
        elif line.startswith("| ") and "---" not in line:
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if "start" in cells[:5]:                            # a header; a row is named by its cells up to the start
                naming = cells.index("start") + 1
            else:
                tables[heading][tuple(cells[:naming])] = cells[naming:]
    find = lambda start: next(t for heading, t in tables.items() if heading.startswith(start))  # noqa: E731
    shared, A, B = "shared (1 of 64 particles)", "end-effector, flow A", "end-effector, flow B"
    assert find("Overview") == {
        (A, "AL-SVGD", shared): ["100.0 / 100.0", "50.0 / 50.0", "-", "-"], (A + "; knows only the mug's position", "AL-SVGD", shared): ["50.0 / 50.0", "-", "-", "-"],
        (B, "AL-SVGD", shared): ["100.0 / 100.0", "25.0 / 25.0", "-", "75.0 / 75.0"],
        ("actuation; svgd_gn_lm=100", "AL-SVGD", "either"): ["75.0 / 75.0", "50.0 / 50.0", "-", "-"]}, find("Overview")
    main = find("Solved and holding")
    assert {k: (v[0], v[4], v[8]) for k, v in main.items() if k[0] == "AL-SVGD"} == {
        ("AL-SVGD", "full", A, shared): ("100.0", "50.0", "no"),
        ("AL-SVGD", "full", A + "; knows only the mug's position", shared): ("50.0", "-", "no"),
        ("AL-SVGD", "full", B, shared): ("100.0", "25.0", "no"),
        ("AL-SVGD", "full", "actuation; svgd_gn_lm=100", "either"): ("75.0", "50.0", "no"),
        ("AL-SVGD", "none", B, shared): ("-", "75.0", "no")}, main
    assert main["AL-SVGD", "full", A, shared][1] == "100.0 (16-100)"            # every cell of 2 targets: 0.025 ** (1 / 2)
    against, flows, control = find("End-effector minus actuation"), find("Flow A minus flow B"), find("Knowing only the mug's position")
    row = against["grasp", "AL-SVGD", "full", B, shared]
    assert row[:2] == ["1 / 0", "1"] and row[2].startswith("+25.0") and row[3] == "1 / 0, p = 1", row
    assert flows["pose", "AL-SVGD", "full", A, shared][:2] == ["1 / 0", "1"], flows
    [row] = control.values()
    assert row[:2] == ["0 / 2", "0.5"] and row[2].startswith("-50.0") and row[3] == "0 / 1, p = 1", row
    ## Every solve took 2 s: actuation space gets one start in that time, and one of its four grasps is unsolved.
    assert find("Actuation space restarted")["grasp", "AL-SVGD", "full", A, shared] == [
        "100.0 / 100.0", "75.0 / 75.0 (1.0 starts; svgd_gn_lm=100)", "-"]              # and says that it is not the default setting
    assert len(find("Grasp: holding, %, when the command is executed with one common error")) == 4
    assert text.splitlines()[-1] == "Pose targets that no run solves at full margins and some run solves without: 1 of 2 (1)", text
    print("PASS the side-by-side tables: configurations, both tasks, the exact interval of a perfect row, comparisons by cell and by target, "
          "the control, restarts in matched time, targets the margins rule out")


def test_table_by_recording():
    """One setting on two recordings of 10,000 poses and one of 1,000: it works with the first two or not, never by an average."""
    import contextlib
    import io
    grid = [(t, g) for t in range(2) for g in range(2)]
    pose = lambda bad=(): {k: pose_cell(pose_draw(), solved=k not in bad) for k in grid}  # noqa: E731
    grasp = lambda bad=(): {k: (k not in bad, entry(draw(), *[[draw(shift=2.0)]] * 4)) for k in grid}  # noqa: E731
    timed = lambda arm, t, g: dict(wall_time=2.0, cost=1.0)  # noqa: E731

    def sha(name):
        with open(os.path.join(summary_tables.REPO, "models", "marker_fk", name, "bundle.json")) as f:
            return json.load(f)["sha256"]

    with tempfile.TemporaryDirectory() as scratch:
        def write(name, bundle, cells, **more):
            task = name.split("_")[0]
            return write_marker(os.path.join(scratch, name), dict(grasp="mug", pose="pose")[task], f"h-{task}", 2, 2, {"learned": cells},
                                solver="svgd", start="paired", extra=timed, bundle=bundle, checkpoint=f"{bundle}_rec__n6__stepbest.npz", seed=1,
                                **dict(dict(bundle_sha=sha(bundle), bundle_scene=dict(grasp="margin100", pose="body100")[task]), **more))
        runs = [write("grasp_1", "chain10k", grasp()), write("pose_1", "chain10k", pose()),
                write("grasp_2", "chain10k_r1", grasp()), write("pose_2", "chain10k_r1", pose([(0, 0)])), write("grasp_few", "chain1k", grasp([(1, 1)]))]

        def printed(paths, *flags):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                summary_tables.main([*flags, *paths])
            return out.getvalue().splitlines()
        lines = printed(runs, "--by-recording")
        first = lines[:next(i for i, line in enumerate(lines) if "commands executed with" in line)]
        rows = [[c.strip() for c in line.split("|")[1:-1]] for line in first if line.startswith("| AL-SVGD | full | end-effector, flow B | shared (")]
        assert {r[4] for r in rows} == {"settled"} and [(r[5], r[6], r[8].split()[0], r[12].split()[0], r[-1]) for r in rows] == [
            ("1,000", "1", "75.0", "-", "no"), ("10,000", "1", "100.0", "100.0", "yes"), ("10,000", "2", "100.0", "75.0", "no")], rows
        ## An arm that lands 2 mm off: the same lines again, one table per task; every shifted draw of a grasp still holds, none lands anywhere else.
        at = [i for i, line in enumerate(lines) if "commands executed with one common error" in line]
        assert len(at) == 2 and lines[at[0]].startswith("**Grasp") and lines[at[1]].startswith("**Pose")
        landing = [[c.strip() for c in line.split("|")[1:-1]] for line in lines[at[0] + 4:at[0] + 7]]          # under the title, a blank, the header and its rule
        assert [(r[5], r[6], r[7], r[8]) for r in landing] == [
            ("1,000", "1", "75.0 / 75.0", "75.0 / 75.0"), ("10,000", "1", "100.0 / 100.0", "100.0 / 100.0"), ("10,000", "2", "100.0 / 100.0", "100.0 / 100.0")], landing
        assert all(r[11:] == ["-", "-", "100", "-", "-", "-", "-", "-"] for r in landing) and "typically 2.0 mm off" in lines[at[0] + 2], (landing, lines[at[0] + 2])
        assert [r[10] for r in landing] == ["fails / fails", "over 2.0 / over 2.0", "over 2.0 / over 2.0"], landing
        at_95 = lambda *shares: summary_tables.tolerated(dict(curve={"0": {"10": shares[0]}}, execution=dict(gain=dict(levels=[  # noqa: E731
            dict(shift_q50=2.0 * (i + 1), curve={"0": {"10": v}}) for i, v in enumerate(shares[1:])]))), "gain", 0.0)
        assert (at_95(1.0, 0.97, 0.93, 0.5), at_95(0.96, 0.92), at_95(0.95, 0.95, 0.95), at_95(0.949, 1.0)) == ("3.0", "0.5", "over 4.0", "fails")
        assert len([line for line in lines if "commands executed with an independent error" in line]) == 2      # its error sizes are not in these runs
        ## Two recordings may refute a count, never confirm it: that takes all three, each with both tasks.
        verdict = lambda lines: [line.split("both tasks with ")[1] for line in lines if "poses: at least 95%" in line]  # noqa: E731
        assert verdict(lines) == ["1 of 2 recordings, so this count is not enough."], lines
        ## A recording made in motion is another kind, counted in path length: 20 samples a unit.
        walked = lambda **k: summary_tables.recording(dict(bundle=os.path.relpath(scratch, os.path.join(summary_tables.REPO, "models", "marker_fk")), bundle_sha="0" * 8, path="-", **k))  # noqa: E731
        for args, expected in ((dict(data="/a/results/marker_fk/walks/faces", n=60000, subset=2, force_error=0.0), ("walk and faces, exact", 3000, 2)),
                               (dict(data="/a/results/marker_fk/data", n=3000, force_error=0.0, marker_noise_mm=0.0), ("settled, exact", 3000, 0)),
                               (dict(data="/a/walks/wait1.5_settled", n=1000, input="actuation", force_error=0.0), ("settled, 1.5 settling times each, from the command", 1000, 0)),
                               (dict(data="/a/walks/lag0.3_faces_judged", n=60000, input="corrected_0.95", force_error=0.0), ("walk and faces, trailing by 0.3, from the command, lag judged 5% too short", 3000, 0)),
                               (dict(data="/a/walks/wait0.5_settled_read", n=1000, input="corrected_1.0005", force_error=0.0),
                                ("settled, 0.5 settling times each, from the command, lag read off the recording", 1000, 0)),
                               ## Three recordings of one kind, each with the lag it gave itself, are three of one kind.
                               *((dict(data="/a/walks/lag1_walk_read", n=20000, subset=k, input=f"corrected_{judged}", force_error=0.0),
                                  ("walk, trailing by 1, from the command, lag read off the recording", 1000, k)) for k, judged in enumerate(("1.0011", "0.9996", "0.9927"))),
                               ## Recorded with noise and scatter it is another kind, and which scatter makes one more.
                               *((dict(data=f"/a/walks/lag1_walk_{scatter}_read", n=20000, input="corrected_1.0011", force_error=0.5, marker_noise_mm=0.3),
                                  (f"walk, trailing by 1, from the command, lag read off the recording, with noise and {what}", 1000, 0))
                                 for scatter, what in (("fresh", "a new error at every sample"), ("slow", "an error that changes along the path"))),
                               (dict(data="/a/results/marker_fk/data", n=3000, subset=1, force_error=0.5, marker_noise_mm=0.3), ("settled", 3000, 1))):
            with open(os.path.join(scratch, "bundle.json"), "w") as f:
                json.dump(dict(sha256="0" * 64, fit=dict(args=args)), f)
            assert walked() == expected, (walked(), expected)
        for args in (dict(data="/a/walks/lag1_walk_read", force_error=0.5, marker_noise_mm=0.3), dict(data="/a/walks/lag1_walk_fresh_read", force_error=0.0, marker_noise_mm=0.3)):
            with open(os.path.join(scratch, "bundle.json"), "w") as f:
                json.dump(dict(sha256="0" * 64, fit=dict(args=dict(args, n=20000, input="corrected_1.0011"))), f)
            try:
                walked()
            except SystemExit as error:
                assert "do not belong together" in str(error), error
            else:
                raise AssertionError("a noisy fit passed for an exact one, or the other way round")
        third = [write("grasp_3", "chain10k_r2", grasp()), write("pose_3", "chain10k_r2", pose())]
        assert verdict(printed(runs[:2] + third, "--by-recording")) == ["2 of 2 recordings; 3 are needed for a verdict."]
        assert verdict(printed(runs[:3] + third, "--by-recording")) == ["2 of 2 recordings; 3 are needed for a verdict."]
        good = write("pose_4", "chain10k_r1", pose())
        assert verdict(printed(runs[:3] + [good] + third, "--by-recording")) == ["3 of 3 recordings."]
        for paths, flags, reason in ((runs, [], "several forward networks"), (runs[:2] + [write("grasp_4", "chain10k", grasp())], ["--by-recording"], "two runs"),
                                     ([write("grasp_5", "chain10k", grasp(), bundle_sha=sha("chain1k"))], ["--by-recording"], "another network now")):
            try:
                printed(paths, *flags)
            except SystemExit as error:
                assert reason in str(error), error
            else:
                raise AssertionError(f"accepted: {reason}")
    print("PASS the table by recording: every recording printed, a count works only if each of its recordings does; mixed networks are refused elsewhere")


def test_interval_of_a_nearly_perfect_row():
    """60 targets x 8 starts: losing a cell must not make a row look more certain than losing none."""
    from scipy.stats import binomtest
    cells = [(t, g) for t in range(60) for g in range(8)]

    def row(lost):
        held = [c for c in cells if c not in lost]
        return dict(targets=60, cells=480, held=held, holds_ci=("resampled",))
    all_hold, one_lost = summary_tables.interval(row([])), summary_tables.interval(row([(3, 0)]))
    exact = binomtest(60, 60).proportion_ci(0.95, "exact")
    assert abs(all_hold[0] - exact.low) < 1e-9 and all_hold[1] == 1.0
    assert 0.93 < one_lost[0] < all_hold[0] and one_lost[1] <= 1.0
    exact, whole = binomtest(58, 60).proportion_ci(0.95, "exact"), summary_tables.interval(row([(t, g) for t in (3, 9) for g in range(8)]))
    assert abs(whole[0] - exact.low) < 1e-9 and abs(whole[1] - exact.high) < 1e-9
    assert summary_tables.interval(row([(t, 0) for t in range(5)])) == ("resampled",)
    assert summary_tables.interval(row([(t, 0) for t in range(60)])) == ("resampled",)
    assert summary_tables.interval(row(cells))[0] == 0.0
    print("PASS rows with fewer than 5 targets that lose a cell get the exact interval over targets, never narrower for having lost one")


def test_check_filed_by_a_collection():
    """cluster/condense_staging.py files a run's `on_arm.json` under results/_solver_logs/<robot>/<tag>/."""
    with tempfile.TemporaryDirectory() as scratch:
        runs = both_spaces(os.path.join(scratch, "results", "robot", "benchmark"), *four_targets())
        beside = report.report(runs)
        for run in runs:
            directory = run if os.path.isdir(run) else os.path.dirname(run)
            store = os.path.join(scratch, "results", "_solver_logs", "robot", os.path.basename(directory))
            os.makedirs(store)
            os.rename(os.path.join(directory, "on_arm.json"), os.path.join(store, "on_arm.json"))
        assert json.dumps(report.report(runs)) == json.dumps(beside)
        os.remove(os.path.join(store, "on_arm.json"))
        refused(runs, contains="missing")
    print("PASS a check filed in the log store is found and gives the same report")


def test_two_criteria():
    """Per target, end-effector minus actuation space holds on 1, 1, 0, -1 starts with no contact and
    1, 1, 1, -2 with 5 mm allowed: 1 of 8 cells both times."""
    learned, numerical = four_targets()
    with tempfile.TemporaryDirectory() as scratch:
        rows, [c] = report.report(both_spaces(scratch, learned, numerical))
        assert (c["only"], c["other_only"]) == (2, 1)
        allowed = c["allowed"]
        assert (allowed["holds"], allowed["other_holds"], allowed["only"], allowed["other_only"]) == (5, 4, 3, 2)
        close(c["p"], 1.0)
        close(c["difference"], 1 / 8)
        close(allowed["difference"], 1 / 8)
        lines = printed(rows, [c])
        for overlap, counts, v in (("none", "2 / 1", c), ("5 mm", "3 / 2", allowed)):
            low, high = (100 * x for x in v["interval"])
            assert f"r1 r2 {overlap} {counts} 1 +12.5 {low:+.1f} to {high:+.1f}" in lines, lines

    ## Target 1 alone differs, by both of its starts: a resample's difference is k / 4 for k draws of it
    ## among four, k ~ Binomial(4, 1/4). P(k = 0) = 0.32 puts the 2.5% point at 0; P(k <= 2) = 0.949 and
    ## P(k <= 3) = 0.996 put the 97.5% point at k = 3.
    held = {(1, 0), (1, 1)}
    difference, interval = report.paired_difference(held, set(), 4, 2)
    assert (difference, interval) == (0.25, (0.0, 0.75))
    assert report.paired_difference(held, set(), 4, 2) == (difference, interval)
    assert report.paired_difference(set(), held, 4, 2) == (-0.25, (-0.75, 0.0))
    print("PASS both criteria: McNemar, the difference and its interval over targets")


def test_clock_flag():
    """A row is flagged from 5% of all cells: 1 of 20, not 1 of 25; an iteration budget counts too."""
    with tempfile.TemporaryDirectory() as scratch:
        for guesses, field, flagged in ((5, "timed_out", True), (5, "hit_iteration_cap", True),
                                        (5, None, False), (6, "timed_out", False)):
            cells = {(t, g): pose_cell(pose_draw()) for t in range(4) for g in range(guesses)}
            run = write_marker(os.path.join(scratch, "m"), "pose", "h-pose", 4, guesses, dict(numerical=cells),
                               extra=lambda _, t, g: {field: (t, g) == (0, 0)} if field else {})
            rows, comparisons = report.report([run])
            assert rows[0]["stopped_flag"] is flagged, (guesses, field)
            text = report.render(rows, comparisons)
            assert ("may decide those cells" in text) is flagged and ("r1 *" in text) is flagged
    print("PASS rows stopped on the clock or a budget are flagged")


def test_correction():
    """Eight solved cells, bound 0.1: the last two sit on it (one within the tolerance of 1e-6)."""
    values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.1, 0.1 - 1e-10]
    learned, numerical = four_targets()

    def extra(arm, t, g):
        return dict(correction_inf=values[2 * t + g], correction_bound=0.1) if arm == "learned" else {}

    with tempfile.TemporaryDirectory() as scratch:
        rows, comparisons = report.report(both_spaces(scratch, learned, numerical, extra=extra))
        c = rows[0]["correction"]
        assert c["cells"] == 8 and rows[1]["correction"] is None
        close(c["median"], 0.045)
        close(c["q95"], 0.1)
        close(c["at_bound"], 2 / 8)
        lines = printed(rows, comparisons)
        assert "r1 8 0.0450 0.1000 25.0%" in lines and not any(v.startswith("r2 8 ") for v in lines)
        rows, comparisons = report.report(both_spaces(scratch, learned, numerical))
        assert "r1 0 n/a n/a n/a" in printed(rows, comparisons)
    print("PASS correction: size at the solutions and share at its bound, end-effector space only")


def test_restarts():
    def starts(*solved):
        return {(0, g): dict(wall_time=w, feasible=ok) for g, (w, ok) in enumerate(solved)}

    records = starts((3.0, False), (2.0, False), (5.0, True))
    ## Shorter than the first solve: it still finishes, and there is no second.
    assert report.restart(records, 0, 0, 3, 1.0, 180.0) == (None, 1)
    ## The time spent has to be below the budget for the next start; 3 is not below 3.
    assert report.restart(records, 0, 0, 3, 3.0, 180.0) == (None, 1)
    assert report.restart(records, 0, 0, 3, 4.0, 180.0) == (None, 2)
    ## Two restarts: 3 and then 5 spent, both below 5.5; the third finishes past it and counts.
    assert report.restart(records, 0, 0, 3, 5.5, 180.0) == ((0, 2), 3)
    ## The order is cyclic from the cell's own guess, and no start is taken twice.
    assert report.restart(records, 0, 2, 3, 100.0, 180.0) == ((0, 2), 1)
    assert report.restart(records, 0, 1, 3, 100.0, 180.0) == ((0, 2), 2)
    assert report.restart(starts((1.0, False), (1.0, False)), 0, 1, 2, 100.0, 180.0) == (None, 2)
    ## Times are clamped at the cap, the budget's and the solves'.
    slow = starts((500.0, False), (1.0, True))
    assert report.time_matched({(0, 0): dict(wall_time=200.0)}, slow, 2, 180.0) == {(0, 0): (None, 1)}
    assert report.time_matched({(0, 0): dict(wall_time=200.0)}, slow, 2, None) == {(0, 0): (None, 1)}
    assert report.time_matched({(0, 0): dict(wall_time=600.0)}, slow, 2, None) == {(0, 0): ((0, 1), 2)}
    print("PASS restarts inside a solve time, the running one counted")


def test_time_matched():
    """Actuation solves take 1 s; end-effector space takes 0.5 s from guess 0 (1.5 s on (1, 0)) and 10 s
    from guess 1."""
    learned, numerical = four_targets()

    def extra(arm, t, g):
        if arm == "numerical":
            return dict(wall_time=1.0)
        return dict(wall_time=10.0 if g else 1.5 if t == 1 else 0.5, timed_out=(t, g) == (2, 1))

    with tempfile.TemporaryDirectory() as scratch:
        rows, [c] = report.report(both_spaces(scratch, learned, numerical, extra=extra))
        ## (0, 0) answers with its first solved start, 50 mm off, although (0, 1) would hold. (1, 0) has
        ## time for a second start, which holds. Target 2 has no solved start: one tried in 0.5 s, both in
        ## 10. (3, 0) answers 3 mm into contact. So (0, 1), (1, 0), (1, 1), (3, 1), and (3, 0) at 5 mm,
        ## after 1 + 1 + 2 + 1 + 1 + 2 + 1 + 1 = 10 starts.
        strict, allowed = c["time_matched"]["criteria"]
        assert (strict["holds_share"], strict["other_holds_share"]) == (4 / 8, 4 / 8)
        assert (allowed["holds_share"], allowed["other_holds_share"]) == (5 / 8, 5 / 8)
        close(c["time_matched"]["starts_mean"], 10 / 8)
        lines = printed(rows, [c])
        assert "r1 r2 none 50.0% 50.0% 1.25" in lines and "r1 r2 5 mm 62.5% 62.5% 1.25" in lines
        with_json = os.path.join(scratch, "report.json")
        report.main([rows[0]["path"], rows[1]["path"], "--json", with_json])
        with open(with_json) as f:
            assert json.load(f) == json.loads(json.dumps(dict(rows=rows, comparisons=[c])))

        ## Another machine: no time matching, and success under the clock is marked as compared across.
        rows, [c] = report.report(both_spaces(scratch, learned, numerical, extra=extra,
                                              learned_meta=dict(gpu_name="H200")))
        assert c["across_machines"] == dict(wall_time=180.0, clock=1, other_clock=0)
        lines = printed(rows, [c])
        assert "r1 against r2: left out, the two runs were timed on different machine types" in lines
        assert ("r1 against r2: success under the 180 s clock is compared across machines; "
                "clock-stopped cells: end-effector 1, actuation 0") in lines
        assert "machine: H200" in lines and "machine: V100" in lines
        ## Without solve times there is nothing to match.
        [c] = report.report(both_spaces(scratch, learned, numerical))[1]
        assert c["time_matched"] == dict(left_out="some records have no solve time")
    print("PASS time-matched actuation space, and why it is left out")


def test_pair_kinds():
    for pair, kind in ((["finray::left_finger", "target_mug::mug_body_link"], "finger_mug"),
                       (["finray::hand", "target_mug::m"], "gripper_other"),
                       (["gvs::seg0_sub1", "finray::right_finger"], "gripper_other"),
                       (["world", "gvs::seg0_sub1"], "arm_other"), (["gvs::a", "gvs::b"], "arm_arm"),
                       (["world", "target_mug::m"], "other")):
        assert check_on_arm.pair_kind(*(check_on_arm.part_of(name, "gvs") for name in pair)) == kind, (pair, kind)
    print("PASS contact pairs are sorted into their kinds")


def test_refusals():
    with tempfile.TemporaryDirectory() as scratch:
        run = write_marker(os.path.join(scratch, "m"), "mug", "h-mug", 4, 2, dict(numerical=grasp_cells()))
        for name, options in (("grid", {}), ("scene", dict(exact_scene_fingerprint="edited"))):
            again = write_marker(os.path.join(scratch, name), "mug", "third-mug" if name == "grid" else "h-mug",
                                 4, 2, dict(numerical=grasp_cells()), **options)
            refused([run, again], contains="grid_hash or the arm's scene")
        with open(os.path.join(run, "summary.json")) as f:
            data = json.load(f)
        data["records"]["numerical"][0]["config"] = [9.0, 9.0]
        write_json(run, "summary.json", data)
        refused([run], contains="rerun check_on_arm")
        old = write_marker(os.path.join(scratch, "old"), "mug", "h-mug", 4, 2, dict(numerical=grasp_cells()))
        with open(os.path.join(old, "on_arm.json")) as f:
            on_arm = json.load(f)
        write_json(old, "on_arm.json", dict(on_arm, format=1))
        refused([old], contains="rerun check_on_arm")
    print("PASS a different grid or scene, and an on_arm.json that is old or not the summary's, are refused")


def test_end_to_end():
    """The stored network errors are the bundle's against the exact model, at the returned point."""
    import test_marker_fk_program as mp
    import torch
    from src.marker_fk import gvs_standin
    from src.marker_fk.network import Bundle, ForwardNetwork, save_bundle

    bundle = mp._make_bundle()                   # its own, because it is altered below
    manifest = os.path.join(bundle.directory, "bundle.json")
    with open(manifest) as f:
        info = json.load(f)
    ## A gripper margin nothing misses and body margins nothing keeps.
    info["margins"] = dict(tip=10.0, body=[0.0] * len(bundle.arm.body_names))
    with open(manifest, "w") as f:
        json.dump(info, f)

    tag = f"test_on_arm_{os.getpid()}"
    arguments = mp._grid_arguments("pose") + ["--arms", "numerical", "--fk", "marker",
                                             "--bundle", bundle.directory]
    try:
        mp._drive(arguments + ["--scene-margins", "nope"], tag + "_bad")
    except SystemExit as error:
        assert "margin, plain" in str(error), error
    else:
        raise AssertionError("an unknown scene name was accepted")
    path, run = mp._drive(arguments, tag)
    assert os.path.join(mp.RepoDir(), run["metadata"]["bundle_dir"]) == bundle.directory
    check_on_arm.check(path)
    with open(os.path.join(os.path.dirname(path), "on_arm.json")) as f:
        on_arm = json.load(f)

    exact = mp.exact_model.GetModel(mp.SPEC)
    model = bundle.model(torch.float64, "cpu")
    assert len(on_arm["cells"]) == 2
    for cell in on_arm["cells"]:
        u = torch.tensor([cell["config"]], dtype=torch.float64, device="cpu")
        with torch.no_grad():
            p, R, _ = (v[0].numpy() for v in model.network(u))
            q = model(u)[0].numpy().reshape(-1, 7)
        pose = exact.TipPose(cell["config"])
        centres = exact.SphereCentresBatch(np.array([cell["config"]]))[0][0]
        w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
        true_R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        got = cell["network_error"]
        close_to = lambda a, b, tol=1e-6: np.abs(np.asarray(a) - np.asarray(b)).max() < tol
        assert close_to(got["ee_mm"], 1e3 * np.linalg.norm(p - pose[:3]))
        angle = np.degrees(np.arccos(np.clip((np.trace(true_R.T @ R) - 1) / 2, -1, 1)))
        assert close_to(got["ee_deg"], angle, 1e-4), (got["ee_deg"], angle)
        tip = p + gvs_standin.FINGERTIP * R[:, 2] - pose[:3] - gvs_standin.FINGERTIP * true_R[:, 2]
        assert close_to(got["fingertip_mm"], 1e3 * np.linalg.norm(tip))
        corners = [np.linalg.norm(p + R @ c - pose[:3] - true_R @ c)
                   for c in np.asarray(gvs_standin.GRIPPER_CORNERS)]
        assert close_to(got["gripper_mm"], 1e3 * max(corners))
        assert len(got["spheres_mm"]) == len(bundle.arm.body_names)
        assert close_to(got["spheres_mm"], 1e3 * np.linalg.norm(q[:, 4:] - centres, axis=1), 6e-4)
        assert cell["within_margin"] == dict(gripper=True, spheres=False)
        assert cell["at_limit"] == int(np.sum(np.abs(cell["config"]) > 0.95))
        assert [len(cell["gain_levels"][k]) for k in ("0.25", "0.5", "1", "2")] == [8, 8, 8, 8]
        ## 1% jitter: each input moves on its own, by 1% of the limit times a standard normal.
        rng = np.random.default_rng([0, cell["target"], cell["guess"], 4])
        moved = exact.TipPose(np.asarray(cell["config"]) + 0.01 * rng.standard_normal(len(cell["config"])))
        assert close_to(cell["levels"]["1"][0]["ee_position"], moved[:3], 1e-9)
        ## One common factor, not per-input noise: the first 2% draw is the arm at `config * (1 + g)`
        ## for the g its stream gives.
        rng = np.random.default_rng([0, cell["target"], cell["guess"], 3, check_on_arm.GAIN_STREAM])
        scaled = exact.TipPose(np.asarray(cell["config"]) * (1 + 0.02 * rng.standard_normal()))
        assert close_to(cell["gain_levels"]["2"][0]["ee_position"], scaled[:3], 1e-9)

    ## Both methods face the same error draws in a cell: the same solution gets the same landings.
    record = dict(run["records"]["numerical"][0], feasible=True)
    twins = check_on_arm.check_cells((run["metadata"], [("learned", record), ("numerical", record)], 0))
    assert twins[0]["levels"] == twins[1]["levels"] and twins[0]["gain_levels"] == twins[1]["gain_levels"]
    job = os.environ.pop("SLURM_JOB_ID", None)     # the suite itself may be running inside a cluster job
    try:
        check_on_arm.check_many([path], jobs=2)
    except SystemExit as error:
        assert "cluster" in str(error), error
    else:
        raise AssertionError("a process pool started outside a cluster job")
    finally:
        if job is not None:
            os.environ["SLURM_JOB_ID"] = job

    rows, comparisons = report.report([os.path.dirname(path)])
    assert rows[0]["cells"] == 2 and rows[0]["network"]["cells"] == rows[0]["solved"]
    print(report.render(rows, comparisons))

    arm = bundle.arm
    network = ForwardNetwork(arm.num_inputs, arm.num_body_markers, width=32, depth=2)
    network.load_state_dict(model.network.state_dict())
    with torch.no_grad():
        network.net[-1].bias += 0.01
    changed = save_bundle(bundle.directory, network.float(), arm,
                          **{k: v for k, v in info.items() if k not in ("arm", "architecture", "sha256")})
    assert Bundle(bundle.directory).sha == changed.sha != bundle.sha
    try:
        check_on_arm.check(path)
    except SystemExit as error:
        assert "the run used" in str(error), error
    else:
        raise AssertionError("a changed bundle was accepted")
    print("PASS end to end: stored network errors match the bundle against the exact model; "
          "a changed bundle is refused")


GROUPS = {"fast": [test_grasp_numbers, test_grid_agrees, test_pose_failures, test_comparison, test_tuned_settings, test_summary_tables, test_table_by_recording,
                   test_interval_of_a_nearly_perfect_row, test_check_filed_by_a_collection,
                   test_two_criteria, test_clock_flag, test_correction, test_restarts, test_time_matched,
                   test_pair_kinds, test_refusals, test_end_to_end]}


def main():
    try:
        _tiers.run(GROUPS)
    finally:
        mp = sys.modules.get("test_marker_fk_program")
        if mp is not None:
            import shutil
            for directory in mp._CLEANUP:
                shutil.rmtree(directory, ignore_errors=True)
            parent = os.path.join(mp.RepoDir(), "models", "marker_fk")
            if os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
    print("ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
