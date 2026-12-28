"""The evaluation's side-by-side tables in markdown, from checked `--fk marker` runs (docs/learned-fk-eval-plan.md, E3).

    python scripts/marker_fk/summary_tables.py results/gvs_pushrod9_o1/benchmark/sc_LFKE*_*

Every number is report_on_arm.py's. This puts the rows beside each other and adds what needs several of them: whether one
configuration works on both tasks, one flow against the other, the control against the record's start, and the pose targets that
the margins rule out. Every run given is printed; a missing one is a dash. Shares are of all cells of a row.
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from scripts.marker_fk.report_on_arm import (CRITERIA_MM, against_criterion, check_one_problem, compare,  # noqa: E402
                                             load_run, row_of)
from scripts.marker_fk.rank_settings import setting_of  # noqa: E402

LEVEL = {"plain": "none", "margin50": "half", "body50": "half", "margin100": "full", "body100": "full"}
SOLVER = {"svgd": "AL-SVGD", "ipopt": "IPOPT"}
TASKS = {"mug": "grasp", "pose": "pose"}
LEVELS, SPACES = ("full", "half", "none"), ("end-effector, flow A", "end-effector, flow B", "actuation")
JITTER = ("0.1", "0.25", "0.5", "1")        # percent of each rod's force
CONTROL = "grasp_anchor=mug_position"


def configuration(row):
    """What a row is, apart from its task: `(solver, margin level, space and flow, start, the control?, settings changed)`."""
    space = "actuation" if row["arm"] == "numerical" else (
        "end-effector, flow " + ("B" if "_rec__" in row["checkpoint"] else "A"))
    ## Actuation space starts at the guess itself under both protocols.
    start = "either" if space == "actuation" else {"paired": "shared", "native": "native"}[row["start"]]
    changed = [c for c in setting_of(row).split(", ") if c != "default"]
    return (row["solver"], LEVEL[row["scene"]], space, start, CONTROL in changed, ", ".join(c for c in changed if c != CONTROL))


def order(key):
    solver, level, space, start, control, changed = key
    return (list(SOLVER).index(solver), LEVELS.index(level), SPACES.index(space), start != "shared", control, changed)


def by_configuration(rows):
    """`{configuration: {task: row}}`, in the order of the tables; two runs of one configuration and task are refused."""
    found = {}
    for row in rows:
        mine = found.setdefault(configuration(row), {})
        if row["task"] in mine:
            raise SystemExit(f"two runs of one configuration: {mine[row['task']]['path']} and {row['path']}")
        mine[row["task"]] = row
    return {key: found[key] for key in sorted(found, key=order)}


def markdown(header, lines):
    return "\n".join("| " + " | ".join(str(v) for v in line) + " |" for line in [header, ["---"] * len(header)] + lines)


def percent(value):
    return f"{100 * value:.1f}"


def names(key):
    solver, level, space, start, control, changed = key
    return [SOLVER[solver], level, "; ".join(v for v in (space, control and "knows only the mug's position", changed) if v), start]


def main_table(table):
    """Holding by configuration, both tasks side by side."""
    lines = []
    for key, tasks in table.items():
        line = names(key)
        for task in TASKS:
            row = tasks.get(task)
            if row is None:
                line += ["-"] * 4
                continue
            low, high = row["holds_ci"]
            line += [f"{percent(row['solved_share'])}", f"{percent(row['holds_share'])} ({100 * low:.0f}-{100 * high:.0f})",
                     percent(row["curve"]["5"]["10"]),
                     f"{row['solving']['wall_s']:.1f} s, {row['stopped']}" if row["solving"]["wall_s"] is not None else f"-, {row['stopped']}"]
        works = [row["works"] for row in tasks.values()]
        lines.append(line + ["yes" if len(works) == len(TASKS) and all(works) else "no" if not all(works) else "one task only"])
    return markdown(["solver", "margins", "space", "start"]
                    + [f"{name}: {what}" for name in TASKS.values()
                       for what in ("solved", "holds, no contact (95% interval)", "holds, up to 5 mm", "median, cells stopped")]
                    + ["works on both"], lines)


def error_table(table, task):
    """Share that holds when each command is executed with an error, no contact / contact up to 5 mm."""
    rows = [(key, tasks[task]) for key, tasks in table.items() if task in tasks]
    level = {key: {f"{v['percent']:g}": v for v in row["execution"]["jitter"]["levels"]} for key, row in rows}
    header = ["solver", "margins", "space", "start", "0 mm"]
    for name in JITTER:
        shifts = sorted(level[key][name]["shift_q50"] for key, _ in rows if level[key].get(name, {}).get("shift_q50") is not None)
        header.append(f"{shifts[len(shifts) // 2]:.1f} mm" if shifts else "-")
    cell = lambda curve: f"{percent(curve['0']['10'])} / {percent(curve['5']['10'])}"  # noqa: E731
    return markdown(header, [names(key) + [cell(row["curve"])]
                             + [cell(level[key][name]["curve"]) if name in level[key] else "-" for name in JITTER]
                             for key, row in rows])


def difference(mine, theirs):
    """`[gained / lost, p, difference with interval]` for each criterion: cells that hold in one of two rows only."""
    out = []
    for overlap in CRITERIA_MM:
        c = against_criterion(mine, theirs, overlap)
        low, high = c["interval"]
        out += [f"{c['only']} / {c['other_only']}", f"{c['p']:.2g}",
                f"{100 * c['difference']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"]
    return out


PAIR_COLUMNS = [f"{name}: {what}" for name in ("no contact", "up to 5 mm") for what in ("only one holds", "p", "points")]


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
    """End-effector against actuation space on the same cells, and at matched time (report_on_arm.compare)."""
    rows = {row["id"]: row for row, _ in pairs}
    lines = []
    for c in compare(pairs):
        row = rows[c["row"]]
        if c["against"] is None:
            continue
        matched = c["time_matched"]
        lines.append((order(configuration(row)), [TASKS[row["task"]], *names(configuration(row))]
                      + difference(row, rows[c["against"]])
                      + ["left out" if "criteria" not in matched else " / ".join(
                          f"{percent(v['holds_share'])} v {percent(v['other_holds_share'])}" for v in matched["criteria"])]
                      + [f"{c['wall_s']:.1f} / {c['other_wall_s']:.1f}" if c["wall_s"] and c["other_wall_s"] else "-"]))
    lines = [line for _, line in sorted(lines, key=lambda item: (item[1][0], item[0]))]
    return markdown(["task", "solver", "margins", "space", "start"] + PAIR_COLUMNS
                    + ["matched time, no contact / up to 5 mm", "seconds"], lines) if lines else "(no such pair among these runs)"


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
    runs = [load_run(path) for path in p.parse_args(argv).runs]
    check_one_problem(runs)
    pairs = [(row_of(run, arm), run) for run in runs for arm in run["records"]]
    for i, (row, _) in enumerate(pairs):
        row["id"] = f"r{i + 1}"
        if row["recorded"] < row["cells"]:
            raise SystemExit(f"{row['path']}: {row['recorded']} of {row['cells']} cells")
    table = by_configuration([row for row, _ in pairs])
    seeds = sorted({str(row["seed"]) for row, _ in pairs})
    print(f"{len(pairs)} runs, seed {', '.join(seeds)}, {pairs[0][0]['targets']} targets x {pairs[0][0]['guesses']} starts\n")
    print("**Solved and holding, % of all cells**\n\n" + main_table(table))
    for task, name in TASKS.items():
        if any(task in tasks for tasks in table.values()):
            print(f"\n**{name.capitalize()}: holding, %, when the command is executed with an error; columns: typical fingertip shift; "
                  "no contact / up to 5 mm**\n\n" + error_table(table, task))
    print("\n**End-effector minus actuation space, same cells**\n\n" + space_table(pairs))
    print("\n**Flow A minus flow B, same cells**\n\n" + pair_table(
        table, lambda k: k[2].endswith("flow A"), lambda k: (*k[:2], "end-effector, flow B", *k[3:]), "flow A, against flow B"))
    print("\n**Knowing only the mug's position minus the record's start, same cells**\n\n" + pair_table(
        table, lambda k: k[4], lambda k: (*k[:4], False, k[5]), "the control, against the record's start"))
    for level, targets in ruled_out(pairs).items():
        print(f"\nPose targets that no run solves at {level} margins and some run solves without: {len(targets)} of {pairs[0][0]['targets']}"
              + (f" ({', '.join(map(str, targets))})" if targets else ""))


if __name__ == "__main__":
    main()
