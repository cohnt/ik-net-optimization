"""The settings search's ranking rule (docs/learned-fk-eval-plan.md, E2), applied to checked runs of one seed.

Score of a setting: cells that hold on the simulated arm with no contact and no execution error, grasp and pose summed.
Every method (space x solver) is compared with its own default, one change at a time, on the same cells of the same scene. The
margin level is one choice for all methods, by their sum at default settings; on poses a level means margins on the arm's body
only, since a pose target prescribes the gripper's own place (scripts/marker_fk/adopt.py). Ranking alone picks nothing:
`replaces` is the rule's answer on this seed, and only counts on the confirmation seed (exact McNemar p < 0.05 pooled over
tasks, neither task worse).

    python scripts/marker_fk/rank_settings.py results/gvs_pushrod9_o1/benchmark/sc_LFKT_* .../sc_LFKTC_* .../sc_LFKTP*
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from scripts.marker_fk.report_on_arm import check_one_problem, load_run, row_of, table  # noqa: E402
from scripts.report_statusquo import mcnemar  # noqa: E402

DEFAULTS = dict(svgd_lr=0.3, svgd_n=64, svgd_gn_lm=10.0, correction_cost_weight=10.0)
TASKS = ("mug", "pose")
#: The scene each margin level means, by task.
LEVELS = {"none": dict(mug="plain", pose="plain"), "half": dict(mug="margin50", pose="body50"),
          "full": dict(mug="margin100", pose="body100")}


def setting_of(row):
    """What this run changed from its method's default, or "default"."""
    changed = [f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in sorted(row["tuned"].items())
               if k not in DEFAULTS or v != DEFAULTS[k]]
    return ", ".join(changed) or "default"


def collect(paths):
    """`{(method, setting, task, scene): row}`, one run each."""
    runs = [load_run(p) for p in paths]
    check_one_problem(runs)
    found = {}
    for run in runs:
        for arm in run["records"]:
            row = row_of(run, arm)
            flow = "" if row["checkpoint"] is None or "_rec__" not in row["checkpoint"] else " (recorded pairs)"
            key = (f"{row['method']} {row['solver']}{flow}", setting_of(row), row["task"], row["scene"])
            if key in found:
                raise SystemExit(f"two runs of {key}: {found[key]['path']} and {row['path']}")
            if row["recorded"] < row["cells"]:
                raise SystemExit(f"{row['path']}: {row['recorded']} of {row['cells']} cells")
            found[key] = row
    return found


def with_default(found, method, setting, task):
    """`(row, the default's row in the same scene)`: at full margins, in the first scene that has both."""
    for scene in (LEVELS["full"][task], "margin100"):
        pair = found.get((method, setting, task, scene)), found.get((method, "default", task, scene))
        if None not in pair:
            return pair
    return None


def against(pairs):
    """`(gained, lost, p, tasks that are worse)`: cells that hold under one of the two only, both tasks pooled."""
    gained = lost = 0
    worse = []
    for task, (mine, default) in pairs.items():
        a, b = ({tuple(k) for k in row["held"]} for row in (mine, default))
        gained, lost = gained + len(a - b), lost + len(b - a)
        if len(a) < len(b):
            worse.append(task)
    return gained, lost, mcnemar(gained, lost), worse


def rank(found):
    """Lines of the settings table and of the margin table, and the settings that lack a task."""
    methods, lines, partial = sorted({key[0] for key in found}), [], []
    for method in methods:
        for setting in sorted({key[1] for key in found if key[0] == method} - {"default"}):
            pairs = {task: with_default(found, method, setting, task) for task in TASKS}
            if None in pairs.values():
                partial.append(f"{method}, {setting}: " + ", ".join(t for t, p in pairs.items() if p is None) + " missing")
                continue
            gained, lost, p, worse = against(pairs)
            line = [method, setting]
            for task in TASKS:
                mine, default = pairs[task]
                line += [mine["scene"], f"{mine['holds']} / {default['holds']}", f"{mine['solved']} / {default['solved']}",
                         *(f"{row['solving']['wall_s'] or float('nan'):.1f}" for row in (mine, default))]
            lines.append(line + [f"{gained} / {lost}", f"{p:.2g}", "yes" if gained > lost and p < 0.05 and not worse else "no"])
    margins = []
    for level, scenes in LEVELS.items():
        cells = [[found.get((m, "default", task, scenes[task])) for task in TASKS] for m in methods]
        margins.append([level, *("-" if None in pair else f"{pair[0]['holds']} + {pair[1]['holds']}" for pair in cells),
                        sum(row["holds"] for pair in cells for row in pair if None not in pair), sum(None not in pair for pair in cells)])
    return methods, lines, margins, partial


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    methods, lines, margins, partial = rank(collect(p.parse_args(argv).runs))
    print("Each setting / its method's default, at full margins: cells that hold with no contact, cells solved, median seconds")
    print(table(["method", "setting", "grasp in", "holds", "solved", "s", "s def.", "pose in", "holds", "solved", "s", "s def.",
                 "gained / lost", "p", "replaces"], lines))
    print("\nMargin level at default settings: cells that hold with no contact, grasp + pose")
    print(table(["level", *methods, "sum", "methods"], margins))
    for line in partial:
        print(f"left out: {line}")


if __name__ == "__main__":
    main()
