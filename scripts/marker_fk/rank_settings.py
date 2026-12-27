"""The settings search's ranking rule (docs/learned-fk-eval-plan.md, E2), applied to checked runs of one seed.

Score of a setting: cells that hold on the simulated arm with no contact and no execution error, grasp and pose summed.
Every method (space x solver) is compared with its own default, one change at a time, on the same cells. The margin level
is one choice for all methods, by their sum at default settings. Ranking alone picks nothing: `replaces` is the rule's
answer on this seed, and only counts on the confirmation seed (exact McNemar p < 0.05 pooled over tasks, neither task worse).

    python scripts/marker_fk/rank_settings.py results/gvs_pushrod9_o1/benchmark/sc_LFKT_* .../sc_LFKTC_*
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from scripts.marker_fk.report_on_arm import check_one_problem, load_run, row_of, table  # noqa: E402
from scripts.report_statusquo import mcnemar  # noqa: E402

DEFAULTS = dict(svgd_lr=0.3, svgd_n=64, svgd_gn_lm=10.0, correction_cost_weight=10.0)
DEFAULT_SCENE, TASKS = "margin100", ("mug", "pose")


def setting_of(row):
    """What this run changed from its method's default, or "default"."""
    changed = [f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in sorted(row["tuned"].items())
               if k not in DEFAULTS or v != DEFAULTS[k]]
    return ", ".join(changed) or "default"


def collect(paths):
    """`{(method, scene, setting): {task: row}}`, one run each."""
    runs = [load_run(p) for p in paths]
    check_one_problem(runs)
    found = {}
    for run in runs:
        for arm in run["records"]:
            row = row_of(run, arm)
            key = (f"{row['method']} {row['solver']}", row["scene"], setting_of(row))
            if row["task"] in found.setdefault(key, {}):
                raise SystemExit(f"two runs of {key}, {row['task']}: {row['path']}")
            if row["recorded"] < row["cells"]:
                raise SystemExit(f"{row['path']}: {row['recorded']} of {row['cells']} cells")
            found[key][row["task"]] = row
    return found


def against(mine, default):
    """`(gained, lost, p, tasks that are worse)`: cells that hold under one of the two only, both tasks pooled."""
    gained = lost = 0
    worse = []
    for task in TASKS:
        a, b = ({tuple(k) for k in rows[task]["held"]} for rows in (mine, default))
        gained, lost = gained + len(a - b), lost + len(b - a)
        if len(a) < len(b):
            worse.append(task)
    return gained, lost, mcnemar(gained, lost), worse


def rank(found):
    complete = {key: rows for key, rows in found.items() if set(rows) == set(TASKS)}
    total = {key: sum(rows[t]["holds"] for t in TASKS) for key, rows in complete.items()}
    lines = []
    for method in sorted({key[0] for key in complete}):
        default = complete.get((method, DEFAULT_SCENE, "default"))
        mine = [key for key in complete if key[0] == method and key[1] == DEFAULT_SCENE]
        for key in sorted(mine, key=lambda k: (-total[k], k[2])):
            rows = complete[key]
            line = [method, key[2], *(f"{rows[t]['holds']}/{rows[t]['cells']}" for t in TASKS), total[key],
                    *(rows[t]["solved"] for t in TASKS), *(len(rows[t]["held_allowed"]) for t in TASKS),
                    *(f"{rows[t]['solving']['wall_s'] or float('nan'):.2f}" for t in TASKS), sum(rows[t]["stopped"] for t in TASKS)]
            if default is None or key[2] == "default":
                lines.append(line + ["", "", ""])
                continue
            gained, lost, p, worse = against(rows, default)
            replaces = gained > lost and p < 0.05 and not worse
            lines.append(line + [f"{gained} / {lost}", f"{p:.2g}", "yes" if replaces else "no"])
    scenes = []
    for scene in sorted({key[1] for key in complete}):
        rows = {key[0]: total[key] for key in complete if key[1] == scene and key[2] == "default"}
        scenes.append([scene, *(rows.get(m, "-") for m in sorted({k[0] for k in complete})), sum(rows.values()), len(rows)])
    return lines, scenes, sorted({k[0] for k in complete}), sorted(set(found) - set(complete))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    found = collect(p.parse_args(argv).runs)
    lines, scenes, methods, partial = rank(found)
    print(f"Settings at {DEFAULT_SCENE}, best first (cells that hold with no contact; then solved, held with 5 mm allowed, "
          "median seconds, clock or budget stops)")
    print(table(["method", "setting", "grasp", "pose", "both", "solved g", "solved p", "5 mm g", "5 mm p", "s grasp", "s pose",
                 "stops", "gained / lost", "p", "replaces"], lines))
    print("\nMargin level at default settings: cells that hold with no contact, both tasks")
    print(table(["scene", *methods, "sum", "methods"], scenes))
    for key in partial:
        print(f"one task only, left out: {key}")


if __name__ == "__main__":
    main()
