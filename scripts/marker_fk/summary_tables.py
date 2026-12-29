"""The evaluation's side-by-side tables in markdown, from checked `--fk marker` runs (docs/learned-fk-eval-plan.md, E3).

    python scripts/marker_fk/summary_tables.py results/gvs_pushrod9_o1/benchmark/sc_LFKE*_*

Every number is report_on_arm.py's. This puts the rows beside each other and adds what needs several of them: whether one
configuration works on both tasks, one flow against the other, the control against the record's start, actuation space of either
solver restarted within a solve's time, and the pose targets that the margins rule out. Every run given is printed; a missing one is
a dash. Shares are of all cells of a row. The 8 starts of a target are not independent, so every comparison is also counted by target.

`--by-recording` takes runs on several forward networks (E4) and prints one line per configuration, number of recorded poses and
recording, with whether the configuration works with every recording of that size, and what of it survives an arm that lands elsewhere.
"""
import argparse
import json
import os
import re
import sys

from scipy.stats import beta

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from scripts.marker_fk.report_on_arm import (BAR, CRITERIA_MM, OVERLAP_MM, SHIFT_BINS_MM, against_criterion, check_one_problem, compare,  # noqa: E402
                                             held_at, load_run, matched_comparison, row_of)
from scripts.marker_fk.report_motion import SCATTER, learned_from  # noqa: E402
from scripts.marker_fk.rank_settings import DEFAULTS, setting_of  # noqa: E402
from scripts.report_statusquo import mcnemar  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))

LEVEL = {"plain": "none", "margin50": "half", "body50": "half", "margin6mm": "6 mm", "body6mm": "6 mm", "margin100": "full", "body100": "full"}
SOLVER = {"svgd": "AL-SVGD", "ipopt": "IPOPT"}
TASKS = {"mug": "grasp", "pose": "pose"}
LEVELS, SPACES = ("full", "6 mm", "half", "none"), ("end-effector, flow A", "end-effector, flow B", "actuation")
ERRORS = {"jitter": ("an independent error on each rod", ("0.1", "0.25", "0.5", "1")),         # percent of each rod's force
          "gain": ("one common error on all rods", ("0.25", "0.5", "1", "2"))}
CONTROL = "grasp_anchor=mug_position"
RECORDINGS = 3              # of every count in E4: a count is judged when all of them are there
FEW_TARGETS = 5             # resampling targets needs at least this many that lose a cell


def configuration(row):
    """What a row is, apart from its task: `(solver, margin level, space and flow, start, the control?, settings changed)`."""
    space = "actuation" if row["arm"] == "numerical" else (
        "end-effector, flow " + ("B" if "_rec__" in row["checkpoint"] else "A"))
    ## Actuation space starts at the guess itself under both protocols. Of AL-SVGD's particles in end-effector space only one
    ## does under the shared one; the others are the flow's own draws, as in the native start (svgd_paired_init=native).
    shared = f"shared (1 of {row['tuned'].get('svgd_n', DEFAULTS['svgd_n'])} particles)" if row["solver"] == "svgd" else "shared"
    start = "either" if space == "actuation" else {"paired": shared, "native": "native"}[row["start"]]
    changed = [c for c in setting_of(row).split(", ") if c != "default"]
    return (row["solver"], LEVEL[row["scene"]], space, start, CONTROL in changed, ", ".join(c for c in changed if c != CONTROL))


def order(key):
    solver, level, space, start, control, changed = key
    return (list(SOLVER).index(solver), LEVELS.index(level), SPACES.index(space), not start.startswith("shared"), control, changed)


def by_configuration(rows):
    """`{configuration: {task: row}}`, in the order of the tables; two runs of one configuration and task are refused."""
    found = {}
    for row in rows:
        mine = found.setdefault(configuration(row), {})
        if row["task"] in mine:
            raise SystemExit(f"two runs of one configuration: {mine[row['task']]['path']} and {row['path']}")
        mine[row["task"]] = row
    return {key: found[key] for key in sorted(found, key=order)}


#: How a network's data was recorded, in the order of the tables; the walks have so many samples per unit of path length (make_walk.py).
KINDS = ("settled", "settled, exact", "walk, exact", "walk and faces, exact")
WALKS, PER_UNIT = {"walk": "walk, exact", "faces": "walk and faces, exact"}, 20
LIMITED = re.compile(r"(lag|wait)([\d.]+)_(settled|walk|faces)(?:_(fresh|slow))?(?:_[a-z]+)?$")      # recorded in limited time (make_walk.py, --lag and --wait; --force-error)


def by_length(kind):
    return kind.startswith("walk")


def rank(kind):
    return KINDS.index(kind) if kind in KINDS else len(KINDS)


def recording(row):
    """`(kind, recorded poses or path length, which recording)` a run's forward network was fitted to, from its adopted model."""
    with open(os.path.join(REPO, "models", "marker_fk", row["bundle"], "bundle.json")) as f:
        info = json.load(f)
    if info["sha256"][:8] != row["bundle_sha"]:
        raise SystemExit(f"{row['path']}: {row['bundle']} is another network now")
    args = info["fit"]["args"]
    source = os.path.basename(args["data"].rstrip("/"))
    kind = WALKS.get(source, "settled" if args.get("force_error") or args.get("marker_noise_mm") else "settled, exact")
    limited = LIMITED.match(source)
    if limited:
        how, value, path, scatter = limited.groups()
        if bool(scatter) != bool(args.get("force_error")) or bool(scatter) != bool(args.get("marker_noise_mm")):
            raise SystemExit(f"{row['path']}: {source} and the noise and scatter its network was fitted with do not belong together")
        learned = learned_from(args["input"]).split(" (")[0]       # a lag read off a recording is that recording's own: three recordings, three values, one kind
        kind = (f"settled, {value} settling times each" if how == "wait" else f"{WALKS[path].split(',')[0]}, trailing by {value}") + f", from {learned}" + (
            f", with noise and {SCATTER[scatter]}" if scatter else "")
    return kind, args["n"] // (PER_UNIT if by_length(kind) else 1), args.get("subset", 0)


def markdown(header, lines):
    return "\n".join("| " + " | ".join(str(v) for v in line) + " |" for line in [header, ["---"] * len(header)] + lines)


def percent(value):
    return f"{100 * value:.1f}"


def names(key):
    solver, level, space, start, control, changed = key
    return [SOLVER[solver], level, "; ".join(v for v in (space, control and "knows only the mug's position", changed) if v), start]


BOTH_TASKS = [f"{name}: {what}" for name in TASKS.values()
              for what in ("solved", "holds, no contact (95% interval)", "holds, up to 5 mm", "median, cells stopped")] + ["works on both"]


def interval(row):
    """95% interval of the share that holds, over targets, whose starts are not independent. Resampling whole targets says nothing about
    failures too rare to be among them: a row without one would get (100-100). With few targets that lose a cell, or few that
    hold one, it is the exact binomial interval that counts each target once, as the share of its starts that hold."""
    n, per = row["targets"], row["cells"] // row["targets"]
    held = [sum(t == target for t, _ in row["held"]) for target in range(n)]
    if min(sum(h < per for h in held), sum(h > 0 for h in held)) >= FEW_TARGETS:
        return row["holds_ci"]
    s = sum(held) / per
    return beta.ppf(0.025, s, n - s + 1) if s else 0.0, beta.ppf(0.975, s + 1, n - s) if s < n else 1.0


def both_tasks(tasks):
    """One configuration on both tasks, the columns `BOTH_TASKS`."""
    line = []
    for task in TASKS:
        row = tasks.get(task)
        if row is None:
            line += ["-"] * 4
            continue
        low, high = interval(row)
        line += [f"{percent(row['solved_share'])}", f"{percent(row['holds_share'])} ({100 * low:.0f}-{100 * high:.0f})",
                 percent(row["curve"]["5"]["10"]),
                 f"{row['solving']['wall_s']:.1f} s, {row['stopped']}" if row["solving"]["wall_s"] is not None else f"-, {row['stopped']}"]
    works = [row["works"] for row in tasks.values()]
    return line + ["yes" if len(works) == len(TASKS) and all(works) else "no" if not all(works) else "one task only"]


def overview(table):
    """One line per method and start: holding with no contact / contact up to 5 mm, by margin level and task."""
    levels = [level for level in LEVELS if any(key[1] == level for key in table)]
    columns = [(level, task) for level in levels for task in TASKS]
    methods = {}
    for (solver, level, space, start, control, changed), tasks in table.items():
        for task, row in tasks.items():
            methods.setdefault((SPACES.index(space), control, list(SOLVER).index(solver), not start.startswith("shared"), start, changed), {})[level, task] = row
    lines = []
    for (space, control, solver, _, start, changed), found in sorted(methods.items()):
        lines.append(["; ".join(v for v in (SPACES[space], control and "knows only the mug's position", changed) if v), list(SOLVER.values())[solver], start]
                     + [f"{percent(found[c]['curve']['0']['10'])} / {percent(found[c]['curve']['5']['10'])}" if c in found else "-" for c in columns])
    return markdown(["space", "solver", "start"] + [f"{TASKS[task]}, {level} margins" if level != "none" else f"{TASKS[task]}, no margins"
                                                   for level, task in columns], lines)


def main_table(table):
    """Holding by configuration, both tasks side by side."""
    return markdown(["solver", "margins", "space", "start"] + BOTH_TASKS, [names(key) + both_tasks(tasks) for key, tasks in table.items()])


def by_network(rows):
    """`{(kind, recorded poses or path length, recording): by_configuration of its rows}`, in the order of the tables."""
    found = {}
    for row in rows:
        found.setdefault(recording(row), []).append(row)
    return {network: by_configuration(found[network]) for network in sorted(found, key=lambda n: (rank(n[0]), n))}


def recording_table(tables):
    """One line per configuration, number of recorded poses and recording (`by_network`)."""
    lines, verdicts = [], []
    for key in sorted({key for table in tables.values() for key in table}, key=order):
        for kind, count in dict.fromkeys(network[:2] for network in tables):
            mine = {network[2]: table[key] for network, table in tables.items() if network[:2] == (kind, count) and key in table}
            each = [names(key) + [kind, f"{count:,}", which + 1] + both_tasks(tasks) for which, tasks in mine.items()]
            lines += each
            whole = [which for which, tasks in mine.items() if len(tasks) == len(TASKS)]
            if key[4] or not whole:                         # the control has no pose task: its rows stand in the table, unjudged
                continue
            works = sum(all(row["works"] for row in mine[which].values()) for which in whole)
            says = f"at least 95% of all cells hold on both tasks with {works} of {len(whole)} recordings"
            verdicts.append(f"- {', '.join(names(key))}, {kind}, {count:,} {'units of path' if by_length(kind) else 'poses'}: {says}" + (
                ", so this count is not enough." if works < len(whole) else "." if len(whole) >= RECORDINGS
                else f"; {RECORDINGS} are needed for a verdict."))
    return markdown(["solver", "margins", "space", "start", "recorded", "poses / path length", "recording"] + BOTH_TASKS, lines) + "\n\n" + "\n".join(verdicts)


def tolerated(row, kind, overlap):
    """How large the typical (median) landing error may be while at least 95% of all cells still hold, by straight lines between the
    error sizes that were run; "fails" if fewer hold without any error."""
    curve = lambda v: v["curve"][f"{overlap:g}"]["10"]  # noqa: E731
    points = [(0.0, curve(row))] + [(v["shift_q50"], curve(v)) for v in row["execution"][kind]["levels"] if v["shift_q50"] is not None]
    bar = BAR[0] / BAR[1]
    if points[0][1] < bar:
        return "fails"
    for (x, high), (further, low) in zip(points, points[1:]):
        if low < bar:
            return f"{x + (high - bar) / (high - low) * (further - x):.1f}"
    return f"over {points[-1][0]:.1f}"


def landing_table(tables, task, kind):
    """The same lines for one task, when commands are executed with an error of this kind: the share of all cells that holds at two error
    sizes, no contact / contact up to 5 mm, and of the cells that hold without error the share of draws that still do, by how far
    the error moved the fingertip (no contact)."""
    sizes = ERRORS[kind][1][1:3]
    rows = [(key, network, table[key][task]) for network, table in tables.items() for key in table if task in table[key]]
    level = lambda row, name: next((v for v in row["execution"][kind]["levels"] if f"{v['percent']:g}" == name), None)  # noqa: E731
    shown = lambda curve: f"{percent(curve['0']['10'])} / {percent(curve['5']['10'])}"  # noqa: E731
    typical = []
    for name in sizes:
        shifts = sorted(v["shift_q50"] for v in (level(row, name) for _, _, row in rows) if v and v["shift_q50"] is not None)
        typical.append(f"typically {shifts[len(shifts) // 2]:.1f} mm off" if shifts else "-")
    bins = [f"{low:g}-{high:g} mm" if high < float("inf") else f"over {low:g} mm" for low, high in zip(SHIFT_BINS_MM, SHIFT_BINS_MM[1:])]
    lines = [names(key) + [recorded, f"{count:,}", which + 1]
             + [shown(row["curve"])] + [shown(level(row, name)["curve"]) if level(row, name) else "-" for name in sizes]
             + [" / ".join(tolerated(row, kind, overlap) for overlap in CRITERIA_MM)]
             + ["-" if value is None else f"{100 * value:.0f}" for _, value in row["execution"][kind]["by_shift"]]
             for key, (recorded, count, which), row in sorted(rows, key=lambda r: order(r[0]))]
    return markdown(["solver", "margins", "space", "start", "recorded", "poses / path length", "recording", "executed exactly"]
                    + typical + ["95% hold up to a typical error of, mm"] + bins, lines)


def error_table(table, task, kind):
    """Share that holds when each command is executed with an error of this kind, no contact / contact up to 5 mm."""
    rows = [(key, tasks[task]) for key, tasks in table.items() if task in tasks]
    level = {key: {f"{v['percent']:g}": v for v in row["execution"][kind]["levels"]} for key, row in rows}
    header = ["solver", "margins", "space", "start", "0 mm"]
    for name in ERRORS[kind][1]:
        shifts = sorted(level[key][name]["shift_q50"] for key, _ in rows if level[key].get(name, {}).get("shift_q50") is not None)
        header.append(f"{shifts[len(shifts) // 2]:.1f} mm" if shifts else "-")
    cell = lambda curve: f"{percent(curve['0']['10'])} / {percent(curve['5']['10'])}"  # noqa: E731
    return markdown(header, [names(key) + [cell(row["curve"])]
                             + [cell(level[key][name]["curve"]) if name in level[key] else "-" for name in ERRORS[kind][1]]
                             for key, row in rows])


def allowance_table(table, task):
    """Share that holds when contacts up to a depth are allowed (10 mm tolerance), and by position tolerance with no contact."""
    rows = [(key, tasks[task]["curve"]) for key, tasks in table.items() if task in tasks]
    return markdown(["solver", "margins", "space", "start"] + [f"contact up to {v:g} mm" if v else "no contact" for v in OVERLAP_MM]
                    + [f"no contact, within {t} mm" for t in ("5", "20")],
                    [names(key) + [percent(curve[f"{v:g}"]["10"]) for v in OVERLAP_MM] + [percent(curve["0"][t]) for t in ("5", "20")]
                     for key, curve in rows])


def effort_table(pairs):
    """Iterations (IPOPT), seconds, the correction, and the cost on the cells both spaces solve; the centring cost has weight 1e-4
    in end-effector space and 1 in actuation space, so the cost is the unweighted one the record compares."""
    rows = {row["id"]: row for row, _ in pairs}
    cost = {c["row"]: c for c in compare(pairs) if c["against"] is not None}
    lines = []
    for row in sorted(rows.values(), key=lambda r: (list(TASKS).index(r["task"]), order(configuration(r)))):
        c, correction, effort = cost.get(row["id"], {}), row["correction"] or {}, row["solving"]
        shown = lambda value, form: "-" if value is None else format(value, form)  # noqa: E731
        lines.append([TASKS[row["task"]], *names(configuration(row)), shown(effort["iterations"], ".0f"), shown(effort["wall_s"], ".2f"),
                      f"{shown(correction.get('median'), '.3f')} / {shown(correction.get('q95'), '.3f')}" if correction else "-",
                      f"{shown(c.get('cost'), '.3f')} / {shown(c.get('other_cost'), '.3f')} on {c['shared']}" if c else "-"])
    return markdown(["task", "solver", "margins", "space", "start", "iterations", "seconds", "correction: median / 95%",
                     "cost, against actuation space's"], lines)


def by_target(mine, theirs, overlap):
    """`more / fewer, p`: targets of which more of the starts hold in `mine` than in `theirs`, or fewer; an exact sign test."""
    counts = [[sum(t == target for t, _ in held_at(row, overlap)) for target in range(row["targets"])] for row in (mine, theirs)]
    more, fewer = sum(a > b for a, b in zip(*counts)), sum(a < b for a, b in zip(*counts))
    return f"{more} / {fewer}, p = {mcnemar(more, fewer):.2g}"


def difference(mine, theirs):
    """For each criterion: cells that hold in one of two rows only, with McNemar's p; the difference with its interval over targets;
    the same counted by target."""
    out = []
    for overlap in CRITERIA_MM:
        c = against_criterion(mine, theirs, overlap)
        low, high = c["interval"]
        out += [f"{c['only']} / {c['other_only']}", f"{c['p']:.2g}",
                f"{100 * c['difference']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})", by_target(mine, theirs, overlap)]
    return out


PAIR_COLUMNS = [f"{name}: {what}" for name in ("no contact", "up to 5 mm")
                for what in ("cells only one holds", "p by cell", "points (over targets)", "targets with more / fewer")]


def pair_table(table, first, second, what):
    """Rows whose configurations differ only by `first(key)` being `second`'s: one line per task and pair."""
    lines = []
    for key, tasks in table.items():
        other = second(key) if first(key) else None
        for task in TASKS:
            if other in table and task in tasks and task in table[other]:
                lines.append([TASKS[task], *names(key)] + difference(tasks[task], table[other][task]))
    return markdown(["task", "solver", "margins", what, "start"] + PAIR_COLUMNS, lines) if lines else "(no such pair among these runs)"


def space_table(pairs):
    """End-effector against actuation space on the same cells, by the same solver (report_on_arm.compare)."""
    rows = {row["id"]: row for row, _ in pairs}
    lines = []
    for c in compare(pairs):
        row = rows[c["row"]]
        if c["against"] is None:
            continue
        lines.append((order(configuration(row)), [TASKS[row["task"]], *names(configuration(row))]
                      + difference(row, rows[c["against"]])
                      + [f"{c['wall_s']:.1f} / {c['other_wall_s']:.1f}" if c["wall_s"] and c["other_wall_s"] else "-"]))
    lines = [line for _, line in sorted(lines, key=lambda item: (item[1][0], item[0]))]
    return markdown(["task", "solver", "margins", "space", "start"] + PAIR_COLUMNS
                    + ["seconds"], lines) if lines else "(no such pair among these runs)"


def restarts_table(pairs):
    """Every end-effector row beside actuation space of either solver, restarted from the target's recorded starts for as long as
    that end-effector solve took; it answers with the first solution it finds on the network (report_on_arm.time_matched)."""
    lines = []
    for row, run in sorted((p for p in pairs if p[0]["arm"] == "learned"), key=lambda p: (list(TASKS).index(p[0]["task"]), order(configuration(p[0])))):
        cells = []
        for solver in SOLVER:
            same = [(r, o) for r, o in pairs if r["arm"] == "numerical" and r["solver"] == solver
                    and all(r[k] == row[k] for k in ("task", "bundle_sha", "scene"))]
            same = [p for p in same if not configuration(p[0])[5]] or same              # at its default settings, if that was run
            if not same:
                cells.append("-")
                continue
            if len(same) > 1:
                raise SystemExit("actuation space in several settings and none the default: " + " and ".join(r["path"] for r, _ in same))
            theirs, other = same[0]
            differ = [k for k in ("scene_fingerprint", "wall_time", "compiled") if run["meta"].get(k) != other["meta"].get(k)]
            if differ:
                raise SystemExit(f"{row['path']} and {theirs['path']} differ in {', '.join(differ)}")
            matched = matched_comparison(row, theirs, run["records"]["learned"], other["records"]["numerical"],
                                         all(run["meta"].get(k) == other["meta"].get(k) for k in ("gpu_name", "cpu_model")), run["meta"].get("wall_time"))
            cells.append("left out" if "criteria" not in matched else " / ".join(percent(v["other_holds_share"]) for v in matched["criteria"])
                         + " (" + "; ".join(filter(None, [f"{matched['starts_mean']:.1f} starts", configuration(theirs)[5]])) + ")")
        if set(cells) != {"-"}:
            lines.append([TASKS[row["task"]], *names(configuration(row)), " / ".join(percent(len(held_at(row, v)) / row["cells"]) for v in CRITERIA_MM)] + cells)
    return markdown(["task", "solver", "margins", "space", "start", "holds, no contact / up to 5 mm"]
                    + [f"actuation space, {name}, restarted for as long" for name in SOLVER.values()], lines) if lines else "(no such pair among these runs)"


NOTES = """- Start: under IPOPT "shared" means that both spaces begin at the same command. Under AL-SVGD one of end-effector space's 64 particles
  does; the other 63 are draws of the flow, as in the native start.
- On grasps those draws, the native start and the box around the conditioning pose use the gripper pose the target was generated from; a robot
  sees only the mug. "Knows only the mug's position" is the row without it. Pose targets give nothing away.
- Margins: "full" is each sphere's 99% error against the simulator's true shape, which end-plate markers would not show, and on grasps 6 mm for the
  gripper (cut from more); "6 mm" uses nothing measured. No pose row has a gripper margin.
- The centring cost has weight 1e-4 in end-effector space and 1 in actuation space, as in the record.
- Intervals are over targets: resampled ones, or the exact binomial with each target counted once where fewer than 5 targets lose a cell."""


def ruled_out(pairs):
    """`{level: targets}`: pose targets that no run solves from any start at that margin level, and some run solves without margins."""
    solved = {}
    for row, run in pairs:
        if row["task"] == "pose":
            hit = {t for (t, _), r in run["records"][row["arm"]].items() if r.get("feasible")}
            solved.setdefault(LEVEL[row["scene"]], []).append(hit)
    free = set().union(*solved.get("none", [set()]))
    return {level: sorted(free - set().union(*solved[level])) for level in LEVELS[:2] if level in solved and "none" in solved}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="--fk marker run directories of one seed, after check_on_arm.py")
    p.add_argument("--by-recording", action="store_true", help="runs on several forward networks: by recorded poses and recording")
    args = p.parse_args(argv)
    runs = [load_run(path) for path in args.runs]
    check_one_problem(runs)
    pairs = [(row_of(run, arm), run) for run in runs for arm in run["records"]]
    for i, (row, _) in enumerate(pairs):
        row["id"] = f"r{i + 1}"
        if row["recorded"] < row["cells"]:
            raise SystemExit(f"{row['path']}: {row['recorded']} of {row['cells']} cells")
    seeds = sorted({str(row["seed"]) for row, _ in pairs})
    print(f"{len(pairs)} runs, seed {', '.join(seeds)}, {pairs[0][0]['targets']} targets x {pairs[0][0]['guesses']} starts\n")
    if args.by_recording:
        tables = by_network([row for row, _ in pairs])
        print("**By number of recorded poses and recording, % of all cells**\n\n" + recording_table(tables) + "\n\n" + NOTES)
        for task, name in TASKS.items():
            if any(task in tasks for table in tables.values() for tasks in table.values()):
                for kind, (what, _) in ERRORS.items():
                    print(f"\n**{name.capitalize()}, commands executed with {what}: holding, % of all cells, no contact / up to 5 mm; then, of the cells that "
                          "hold when executed exactly, % of draws that still hold by how far off the fingertip lands**\n\n" + landing_table(tables, task, kind))
        return
    networks = sorted({row["bundle"] for row, _ in pairs})
    if len(networks) > 1:
        raise SystemExit(f"runs on several forward networks, {', '.join(networks)}: --by-recording")
    table = by_configuration([row for row, _ in pairs])
    print("**Overview: holding, % of all cells, no contact / up to 5 mm**\n\n" + overview(table))
    print("\n**Solved and holding, % of all cells**\n\n" + main_table(table))
    print("\n" + NOTES)
    for task, name in TASKS.items():
        if any(task in tasks for tasks in table.values()):
            print(f"\n**{name.capitalize()}: holding, %, by contact allowed and by position tolerance**\n\n" + allowance_table(table, task))
            for kind, (what, _) in ERRORS.items():
                print(f"\n**{name.capitalize()}: holding, %, when the command is executed with {what}; columns: typical fingertip shift; "
                      "no contact / up to 5 mm**\n\n" + error_table(table, task, kind))
    print("\n**End-effector minus actuation space, same solver, same cells**\n\n" + space_table(pairs))
    print("\n**Actuation space restarted within an end-effector solve's time; no contact / up to 5 mm**\n\n" + restarts_table(pairs))
    print("\n**Effort**\n\n" + effort_table(pairs))
    print("\n**Flow A minus flow B, same cells**\n\n" + pair_table(
        table, lambda k: k[2].endswith("flow A"), lambda k: (*k[:2], "end-effector, flow B", *k[3:]), "flow A, against flow B"))
    print("\n**Knowing only the mug's position minus the record's start, same cells**\n\n" + pair_table(
        table, lambda k: k[4], lambda k: (*k[:4], False, k[5]), "the control, against the record's start"))
    for level, targets in ruled_out(pairs).items():
        print(f"\nPose targets that no run solves at {level} margins and some run solves without: {len(targets)} of {pairs[0][0]['targets']}"
              + (f" ({', '.join(map(str, targets))})" if targets else ""))


if __name__ == "__main__":
    main()
