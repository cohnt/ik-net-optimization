"""The study's headline numbers from `--fk marker` runs and their `on_arm.json`.

Definitions: `docs/learned-fk-feasibility.md`, "What counts as success". A cell holds when it was
solved on the network and, with the returned actuation on the simulated arm, nothing touches and the
pose is within tolerance. Every share is of ALL cells (or targets) of the row; a row works when at
least 95% of its cells hold. A real soft arm gives way, so the same share is also shown with overlaps up
to a given depth allowed.

Two methods solve on the same network: actuation space (the driver's `numerical` arm) and
end-effector space (`learned`). Each end-effector-space row is compared, cell by cell, with
actuation space on the same task, solver, bundle and scene. Reads JSON only.

    python scripts/marker_fk/report_on_arm.py RUN_DIR [RUN_DIR ...] [--json PATH]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from scripts.marker_fk.check_on_arm import FORMAT, PAIR_KINDS  # noqa: E402
from scripts.report_statusquo import (MIN_COST_CELLS, budget_bound, clock_bound,  # noqa: E402
                                      mcnemar, median)
from src.benchmark import bootstrap_success_ci  # noqa: E402

METHOD = {"numerical": "actuation", "learned": "end-effector"}      # the space each arm decides in
POSITION_TOL_MM = 10.0                      # to the mug's axis, or to the target position
ROTATION_TOL_DEG = 5.0
HEIGHT_TOL_MM = 10.0                        # on top of the solver's own range, +- mug_height
CURVE_MM = (5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0)
OVERLAP_MM = (0.0, 2.0, 5.0, 10.0, 20.0)    # how deep a contact may be and still count as holding
BAR = (19, 20)                              # a row works when 95% of all its cells hold
SHIFT_BINS_MM = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, float("inf"))    # of the fingertip, by draw
MUG_HEIGHT = 0.04                           # gvs_arm_benchmark.py's, unless the run overrode it
AT_LIMIT = 1                                # inputs beyond |u| 0.95 for a solution to count as at it
#: What two compared runs must share, with every override but two: the kernel's space (AL-SVGD's `q` in
#: actuation space, `cz` in end-effector space, by its pinned settings) and CUDA graphs, which only a flow uses.
SAME = ("scene_fingerprint", "collision_bound", "wall_time", "compiled")
MAY_DIFFER = ("svgd_kernel", "flow_cuda_graph")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_run(path):
    """A run and its `on_arm.json`, refused unless the two belong together."""
    path = path if path.endswith(".json") else os.path.join(path, "summary.json")
    data = load_json(path)
    meta = data["metadata"]
    if meta.get("fk") != "marker":
        raise SystemExit(f"{path}: not a --fk marker run")
    directory = os.path.dirname(os.path.abspath(path))
    records = {arm: {(r["target"], r["guess"]): r for r in rows} for arm, rows in data["records"].items()}
    on_path = os.path.join(directory, "on_arm.json")
    if not os.path.isfile(on_path):
        raise SystemExit(f"{on_path} is missing: run scripts/marker_fk/check_on_arm.py on this run first")
    on_arm = load_json(on_path)
    if on_arm["bundle_sha"] != meta["bundle_sha"] or on_arm.get("format") != FORMAT:
        raise SystemExit(f"{on_path}: not this check's output for this run; rerun check_on_arm.py")
    cells = {(c["arm"], c["target"], c["guess"]): c for c in on_arm["cells"]}
    with_config = {(arm, *key): r for arm, rows in records.items()
                   for key, r in rows.items() if r.get("config")}
    if set(cells) != set(with_config) or any(
            cells[k]["config"] != r["config"] or cells[k]["feasible"] != bool(r.get("feasible"))
            for k, r in with_config.items()):
        raise SystemExit(f"{on_path}: its cells are not the summary's; rerun check_on_arm.py")
    return dict(path=directory, meta=meta, records=records, on_arm=on_arm, cells=cells,
                n_targets=data["n_targets"], n_guesses=data["n_guesses"])


def check_one_problem(runs):
    """One grid, and one scene of the arm, per task."""
    first = {}
    for run in runs:
        meta = run["meta"]
        ours = (meta["grid_hash"], meta["exact_scene_fingerprint"])
        theirs, path = first.setdefault(meta["task"], (ours, run["path"]))
        if ours != theirs:
            raise SystemExit(f"task {meta['task']}: grid_hash or the arm's scene differs: {theirs} ({path}) "
                             f"and {ours} ({run['path']})")


def share(count, total):
    return None if not total else count / total


def holds(draw, task, height_mm, position_tol=POSITION_TOL_MM, overlap=0.0):
    if not draw["converged"]:
        return False
    closest = min(draw["distances_mm"].values())
    if not (closest > 0 or (overlap > 0 and closest >= -overlap)):
        return False
    if task == "mug":
        return draw["axis_mm"] <= position_tol and abs(draw["height_mm"]) <= height_mm + HEIGHT_TOL_MM
    return draw["position_mm"] <= position_tol and draw["rotation_deg"] <= ROTATION_TOL_DEG


def hold_grid(draws_per_cell, task, height_mm, n_cells):
    """`{overlap: {position tolerance: share of all cells}}`: `holds` over every allowed overlap and
    tolerance at once. A cell with several draws counts as the share of them that hold."""
    draws = [(d, 1.0 / len(cell)) for cell in draws_per_cell for d in cell]
    if not draws:
        return {f"{overlap:g}": {f"{tol:g}": 0.0 for tol in CURVE_MM} for overlap in OVERLAP_MM}
    weight = np.array([w for _, w in draws])
    closest = np.array([min(d["distances_mm"].values()) if d["converged"] else -np.inf for d, _ in draws])
    if task == "mug":
        off = np.array([d["axis_mm"] if d["converged"] else np.inf for d, _ in draws])
        right = np.array([d["converged"] and abs(d["height_mm"]) <= height_mm + HEIGHT_TOL_MM for d, _ in draws])
    else:
        off = np.array([d["position_mm"] if d["converged"] else np.inf for d, _ in draws])
        right = np.array([d["converged"] and d["rotation_deg"] <= ROTATION_TOL_DEG for d, _ in draws])
    grid = {}
    for overlap in OVERLAP_MM:
        clear = closest >= -overlap if overlap > 0 else closest > 0
        grid[f"{overlap:g}"] = {f"{tol:g}": share(float(weight[clear & right & (off <= tol)].sum()), n_cells)
                                for tol in CURVE_MM}
    return grid


def still_holding(cells, key, task, height):
    """`[(draws, share that still hold), ...]` per shift bin, over the draws of `cells`, all of which
    hold without error: what a landing error of so many millimetres costs, whatever caused it."""
    draws = [d for cell in cells for name, level in cell[key].items() if float(name) for d in level
             if d["converged"] and d["fingertip_shift_mm"] is not None]
    bins = []
    for low, high in zip(SHIFT_BINS_MM, SHIFT_BINS_MM[1:]):
        mine = [holds(d, task, height) for d in draws if low <= d["fingertip_shift_mm"] < high]
        bins.append([len(mine), share(sum(mine), len(mine))])
    return bins


def quantile(values, q):
    return None if not len(values) else float(np.quantile(values, q))


def row_of(run, arm):
    meta = run["meta"]
    task, records = meta["task"], run["records"][arm]
    height = 1e3 * float(meta.get("overrides", {}).get("mug_height", MUG_HEIGHT))
    n_targets, n_cells = run["n_targets"], run["n_targets"] * run["n_guesses"]
    solved = {key: r for key, r in records.items() if r.get("feasible")}
    cells = {key: run["cells"].get((arm, *key)) for key in solved}
    zero = {key: c["levels"]["0"][0] for key, c in cells.items() if c is not None}
    held = sorted(key for key, draw in zero.items() if holds(draw, task, height))

    row = dict(path=run["path"], task=task, solver=meta["solver"], start=meta["start"], arm=arm,
               method=METHOD[arm], bundle=meta["bundle"], bundle_sha=meta["bundle_sha"][:8],
               scene=meta["bundle_scene"],
               cells=n_cells, recorded=len(records), targets=n_targets,
               solved=len(solved), solved_share=share(len(solved), n_cells),
               holds=len(held), holds_share=share(len(held), n_cells),
               holds_of_solved=share(len(held), len(solved)),
               works=len(held) * BAR[1] >= n_cells * BAR[0], held=[list(key) for key in held],
               targets_solved=len({t for t, _ in solved}), targets_holds=len({t for t, _ in held}))
    row["targets_solved_share"] = share(row["targets_solved"], n_targets)
    row["targets_holds_share"] = share(row["targets_holds"], n_targets)
    row["holds_ci"] = list(bootstrap_success_ci(
        [[(t, g) in set(held) for g in range(run["n_guesses"])] for t in range(n_targets)]))

    reasons = {}
    for key, r in records.items():
        if key not in solved:
            reason = r.get("fail_reason") or "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1
    row["solving"] = dict(
        unsolved=n_cells - len(solved), clock=sum(clock_bound(r) for r in records.values()),
        budget=sum(budget_bound(r) for r in records.values()),
        reasons=dict(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
        ## AL-SVGD's outer steps are not comparable with a Drake solver's iterations.
        iterations=None if meta["solver"] == "svgd" else median(r.get("iterations") for r in solved.values()),
        wall_s=median(r.get("wall_time") for r in solved.values()))

    fails = dict(no_config=0, unconverged=0, contact=0, position=0, rotation_or_height=0,
                 pairs=dict.fromkeys(PAIR_KINDS, 0))
    for key in solved:
        if key not in zero:
            fails["no_config"] += 1
            continue
        draw = zero[key]
        if not draw["converged"]:
            fails["unconverged"] += 1
            continue
        if not min(draw["distances_mm"].values()) > 0:
            fails["contact"] += 1
            for kind, distance in draw["distances_mm"].items():
                fails["pairs"][kind] += not distance > 0
        fails["position"] += draw["axis_mm" if task == "mug" else "position_mm"] > POSITION_TOL_MM
        fails["rotation_or_height"] += (abs(draw["height_mm"]) > height + HEIGHT_TOL_MM if task == "mug"
                                        else draw["rotation_deg"] > ROTATION_TOL_DEG)
    row["failures"] = {k: v if isinstance(v, dict) else int(v) for k, v in fails.items()}

    row["curve"] = hold_grid([[d] for d in zero.values()], task, height, n_cells)
    row["overlaps_mm"] = {kind: quantile([-d["distances_mm"][kind] for d in zero.values()
                                          if d["converged"] and d["distances_mm"].get(kind, 1.0) <= 0], 0.95)
                          for kind in PAIR_KINDS}

    checked = [c for c in cells.values() if c is not None]
    errors = [c["network_error"] for c in checked if c["network_error"]]
    tips = [e["fingertip_mm"] for e in errors]
    spheres = np.array([e["spheres_mm"] for e in errors])
    worst = None if not errors else np.quantile(spheres, 0.99, axis=0)
    test = meta.get("bundle_errors") or {}
    within = [c["within_margin"] for c in checked if c["within_margin"]]
    row["network"] = dict(
        cells=len(errors), fingertip_q50=quantile(tips, 0.5), fingertip_q99=quantile(tips, 0.99),
        sphere_q99=None if worst is None else float(worst.max()),
        sphere=None if worst is None else run["on_arm"]["spheres"][int(worst.argmax())],
        test_fingertip_q50=(test.get("fingertip_mm") or {}).get("q50"),
        test_fingertip_q99=(test.get("fingertip_mm") or {}).get("q99"),
        test_sphere_q99=(test.get("body_worst_mm") or {}).get("q99"),
        within_gripper=share(sum(w["gripper"] for w in within), len(within)),
        within_spheres=share(sum(w["spheres"] for w in within), len(within)),
        within_both=share(sum(w["gripper"] and w["spheres"] for w in within), len(within)),
        at_limit=share(sum(c["at_limit"] >= AT_LIMIT for c in checked), len(checked)))

    row["execution"] = {}
    for kind, key in (("jitter", "levels"), ("gain", "gain_levels")):
        levels = []
        for percent in sorted(run["on_arm"][key]):
            if not percent:
                continue
            percent, name = float(percent), f"{percent:g}"
            shifts = [d["fingertip_shift_mm"] for cell in checked for d in cell[key][name]
                      if d["converged"] and d["fingertip_shift_mm"] is not None]
            grid = hold_grid([cell[key][name] for cell in checked], task, height, n_cells)
            levels.append(dict(percent=percent, shift_q50=quantile(shifts, 0.5), shift_q95=quantile(shifts, 0.95),
                               holds_share=grid["0"][f"{POSITION_TOL_MM:g}"], curve=grid))
        row["execution"][kind] = dict(
            levels=levels, by_shift=still_holding([cells[k] for k in held], key, task, height))
    row["margins"] = meta.get("bundle_scene_margins")
    return row


def compare(pairs):
    """Every end-effector-space row against actuation space on the same cells; `pairs` is
    `[(row, run), ...]`. A row with no such partner gets `against=None`."""
    out = []
    for row, run in pairs:
        if row["arm"] != "learned":
            continue
        same = [(r, other) for r, other in pairs if r["arm"] == "numerical"
                and all(r[k] == row[k] for k in ("task", "solver", "bundle_sha", "scene"))]
        ## Actuation space starts at the guess itself under both protocols, so either one serves.
        same = [p for p in same if p[0]["start"] == row["start"]] or same
        if len(same) > 1:
            raise SystemExit("two actuation-space runs of one problem: "
                             + " and ".join(p[0]["path"] for p in same))
        if not same:
            out.append(dict(row=row["id"], against=None))
            continue
        theirs, other = same[0]
        a, b = run["meta"], other["meta"]
        differ = [k for k in SAME if a.get(k) != b.get(k)]
        settings = [{k: v for k, v in m.get("overrides", {}).items() if k not in MAY_DIFFER} for m in (a, b)]
        if settings[0] != settings[1]:
            differ.append("overrides")
        if differ:
            raise SystemExit(f"{run['path']} and {other['path']} differ in {', '.join(differ)}")
        mine, held = {tuple(k) for k in row["held"]}, {tuple(k) for k in theirs["held"]}
        only, other_only = len(mine - held), len(held - mine)
        p = mcnemar(only, other_only)
        E, A = run["records"]["learned"], other["records"]["numerical"]
        both = [k for k in E if k in A and E[k].get("feasible") and A[k].get("feasible")]
        enough = len(both) >= MIN_COST_CELLS
        same_machine = all(a.get(k) == b.get(k) for k in ("gpu_name", "cpu_model"))
        out.append(dict(
            row=row["id"], against=theirs["id"], only=only, other_only=other_only, p=p,
            better=None if p >= 0.05 else ("end-effector" if only > other_only else "actuation"),
            shared=len(both), cost=median(E[k].get("cost") for k in both) if enough else None,
            other_cost=median(A[k].get("cost") for k in both) if enough else None,
            wall_s=row["solving"]["wall_s"] if same_machine else None,
            other_wall_s=theirs["solving"]["wall_s"] if same_machine else None))
    return out


def table(header, rows):
    widths = [max(len(str(line[i])) for line in [header] + rows) for i in range(len(header))]
    lines = [header, ["-" * w for w in widths]] + rows
    return "\n".join("  ".join(str(v).rjust(w) for v, w in zip(line, widths)).rstrip() for line in lines)


def fmt(value, spec=".1f"):
    return "n/a" if value is None else format(value, spec)


def pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def count(n, value):
    return f"{n} ({pct(value)})"


def versus(a, b, spec):
    return f"{fmt(a, spec)} / {fmt(b, spec)}"


def render(rows, comparisons):
    by_id = {r["id"]: r for r in rows}
    out = ["Runs"]
    for r in rows:
        out.append(f"  {r['id']}: {r['method']} space, {r['task']} {r['solver']} {r['start']} "
                   f"scene={r['scene']} bundle={r['bundle']}-{r['bundle_sha']}  {r['path']}")
        margins = r["margins"] or {}
        if margins.get("tip_margin"):
            cut = margins.get("cut") or {}
            out.append(f"      margins: gripper {1e3 * margins['tip_margin']:.1f} mm, largest sphere "
                       f"{1e3 * max(margins['body_margins']):.1f} mm"
                       + (f"; CUT from {1e3 * margins['asked']['tip']:.1f} mm (gripper)" if cut.get("tip") else "")
                       + (f"; {cut['spheres']} spheres CUT, asked up to "
                          f"{1e3 * margins['asked']['largest_body']:.1f} mm" if cut.get("spheres") else ""))
        if r["recorded"] < r["cells"]:
            out.append(f"      PARTIAL: {r['recorded']} of {r['cells']} cells recorded; "
                       f"the rest count as not holding")

    lines = []
    for r in rows:
        low, high = r["holds_ci"]
        lines.append([r["id"], r["method"], r["cells"], count(r["solved"], r["solved_share"]),
                      count(r["holds"], r["holds_share"]), f"{100 * low:.0f}-{100 * high:.0f}%",
                      "yes" if r["works"] else "NO", pct(r["holds_of_solved"]),
                      count(r["targets_solved"], r["targets_solved_share"]),
                      count(r["targets_holds"], r["targets_holds_share"])])
    out += ["", "Solved on the network, and solved AND holds on the arm (shares of all cells / targets; "
            "95% interval over targets). A row works when 95% of all cells hold.",
            table(["run", "space", "cells", "solved", "holds", "interval", "works", "of solved",
                   "targets solved", "targets hold"], lines)]

    lines = []
    for r in rows:
        s = r["solving"]
        why = ", ".join(f"{name} {n}" for name, n in s["reasons"].items()) or "-"
        lines.append([r["id"], fmt(s["iterations"], ".0f"), fmt(s["wall_s"], ".2f"), s["unsolved"],
                      s["clock"], s["budget"], why])
    out += ["", "Solving on the network (iterations and seconds: median over solved cells)",
            table(["run", "iterations", "seconds", "unsolved", "clock stops", "iteration caps", "why unsolved"],
                  lines)]

    if comparisons:
        lines = []
        for c in comparisons:
            row = by_id[c["row"]]
            if c["against"] is None:
                lines.append([c["row"], "none"] + ["n/a"] * 8)
                continue
            theirs = by_id[c["against"]]
            lines.append([c["row"], c["against"], f"{row['holds']} / {theirs['holds']}",
                          f"{c['only']} / {c['other_only']}", f"{c['p']:.2g}", c["better"] or "tie",
                          versus(row["solving"]["iterations"], theirs["solving"]["iterations"], ".0f"),
                          versus(c["cost"], c["other_cost"], ".3g"), c["shared"],
                          versus(c["wall_s"], c["other_wall_s"], ".2f")])
        out += ["", "End-effector space / actuation space on the same cells (exact McNemar on cells that hold; "
                "cost on cells both solved; seconds only if run on the same machine type)",
                table(["run", "against", "holds", "only one holds", "p", "better", "iterations", "cost",
                       "cost cells", "seconds"], lines)]

    lines = []
    for r in rows:
        f = r["failures"]
        lines.append([r["id"], r["solved"], r["holds"], f["contact"], f["position"],
                      f["rotation_or_height"], f["unconverged"], f["no_config"],
                      *(f"{f['pairs'][k]} ({r['overlaps_mm'][k]:.1f})" if f["pairs"][k] else 0 for k in PAIR_KINDS)])
    out += ["", "Why solved cells fail on the arm (a cell can fail several; which kinds of pair touch, and in "
            "brackets how deep 95% of those overlaps are at most, mm)",
            table(["run", "solved", "holds", "contact", "pos/axis", "rot/height", "unconverged",
                   "no config", *(k.replace("_", "-") for k in PAIR_KINDS)], lines)]

    lines = [[r["id"], "none" if not overlap else f"{overlap:g} mm",
              *(pct(r["curve"][f"{overlap:g}"][f"{t:g}"]) for t in CURVE_MM)]
             for r in rows for overlap in OVERLAP_MM]
    out += ["", f"Holds share by allowed overlap (rows) and position tolerance (columns); rotation "
            f"{ROTATION_TOL_DEG:g} deg, height range + {HEIGHT_TOL_MM:g} mm",
            table(["run", "overlap", *(f"{t:g} mm" for t in CURVE_MM)], lines)]

    lines = []
    for r in rows:
        n = r["network"]
        lines.append([r["id"], n["cells"], versus(n["fingertip_q50"], n["fingertip_q99"], ".2f"),
                      versus(n["test_fingertip_q50"], n["test_fingertip_q99"], ".2f"),
                      fmt(n["sphere_q99"], ".2f"), fmt(n["test_sphere_q99"], ".2f"),
                      pct(n["within_gripper"]), pct(n["within_spheres"]), pct(n["within_both"]),
                      pct(n["at_limit"])])
    out += ["", "Network error at the solutions (mm, solved cells) against its uniform test set; in margin: "
            "within the full measured margins, whatever the scene kept",
            table(["run", "cells", "fingertip 50/99", "test 50/99", "worst sphere 99", "test",
                   "grip in margin", "spheres in", "both in", "at limit"], lines)]

    lines, by_shift = [], []
    for r in rows:
        for kind, result in r["execution"].items():
            for level, shift, grid in (("0", "0.00 / 0.00", r["curve"]),
                                       *((f"{v['percent']:g}%", versus(v["shift_q50"], v["shift_q95"], ".2f"), v["curve"])
                                         for v in result["levels"])):
                lines.append([r["id"], kind, level, shift,
                              *(pct(grid[f"{o:g}"][f"{POSITION_TOL_MM:g}"]) for o in OVERLAP_MM)])
            by_shift.append([r["id"], kind, *("-" if not n else f"{100 * kept:.0f}% ({n})"
                                              for n, kept in result["by_shift"])])
    out += ["", "Execution error: fingertip shift median / 95%, mm, and the share of all cells that hold (mean over "
            "draws) with overlaps allowed up to the depth given",
            table(["run", "kind", "level", "shift 50/95", *("none" if not o else f"{o:g} mm" for o in OVERLAP_MM)],
                  lines),
            "", "Of the cells that hold without execution error: share of draws that still hold (draws), by how "
            "far the error moved the fingertip, mm",
            table(["run", "kind", *(f"{a:g}-{b:g}" if b < float("inf") else f"over {a:g}"
                                    for a, b in zip(SHIFT_BINS_MM, SHIFT_BINS_MM[1:]))], by_shift)]
    return "\n".join(out)


def report(run_paths):
    runs = [load_run(p) for p in run_paths]
    check_one_problem(runs)
    pairs = [(row_of(run, arm), run) for run in runs for arm in run["records"]]
    for i, (row, _) in enumerate(pairs):
        row["id"] = f"r{i + 1}"
    return [row for row, _ in pairs], compare(pairs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="--fk marker run directories, after check_on_arm.py")
    p.add_argument("--json", default=None, metavar="PATH", help="also write every printed number here")
    args = p.parse_args(argv)
    rows, comparisons = report(args.runs)
    print(render(rows, comparisons))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(rows=rows, comparisons=comparisons), f, indent=1)


if __name__ == "__main__":
    main()
