"""Accuracy against recording size, from every `<root>/*/bundle.json`.

    python scripts/marker_fk/report_fits.py results/marker_fk/fits [--recipes | --all] [--json]

Fits that differ only in `--subset` are repeats of one row. `--recipes` compares training settings by
validation loss alone and reads no test error, so a recipe cannot be picked on test data; for the same
reason the default table shows the baseline recipe only and says how many fits it leaves out.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.realpath(__file__)))

from fit import ADDED, RECIPE  # noqa: E402

CONDITION = ("structure", "layout", "marker_noise_mm", "force_error")
SETTINGS = tuple(RECIPE)
LEGEND = """\
Errors and margins are of the NETWORK against the nominal arm, measured on simulator truth that a real
recording would not have; they do not include the arm's own scatter when a command is repeated.
Median over the repeats (subsets), [min, max] where shown. Errors are median / 99% of the test rows.
worst sphere: 99% error of the sphere where it is largest; layout: the same for the shape layer on the true
markers. gripper, sphere: margin for the gripper and the largest sphere margin, mm. cover: fraction of test
rows with everything within margin. held out: median end-effector error on the validation rows' noisy
labels, which hardware could measure. step: best validation step."""
#: (row key, how to read it off a bundle, whether the range over repeats is shown)
VALUES = (("fingertip_mm_median", lambda i: i["errors"]["fingertip_mm"]["q50"], True),
          ("fingertip_mm_99", lambda i: i["errors"]["fingertip_mm"]["q99"], True),
          ("rotation_deg_median", lambda i: i["errors"]["ee_deg"]["q50"], False),
          ("rotation_deg_99", lambda i: i["errors"]["ee_deg"]["q99"], False),
          ("body_worst_mm_99", lambda i: i["errors"]["body_worst_mm"]["q99"], True),
          ("body_worst_layout_mm_99", lambda i: i["errors"]["body_worst_layout_mm"]["q99"], False),
          ("gripper_margin_mm", lambda i: 1e3 * i["margins"]["tip"], False),
          ("sphere_margin_mm", lambda i: 1e3 * max(i["margins"]["body"]), False),
          ("coverage_all", lambda i: i["margins"]["coverage"]["all"], False),
          ("held_out_ee_mm_median", lambda i: i["held_out"]["ee_mm"]["q50"], False),
          ("best_step", lambda i: i["fit"]["best_step"], False))
HEADER = (f"{'N':>8} {'rep':>3} {'fingertip mm median':>24} {'fingertip mm 99%':>24} {'rot deg':>13} "
          f"{'worst sphere mm':>24} {'layout':>7} {'gripper':>8} {'sphere':>7} {'cover':>6} "
          f"{'held out':>8} {'step':>7}")


def grouped(root, keys):
    """`{values of keys: [bundle manifests]}`, in the keys' order."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "bundle.json"))):
        with open(path) as f:
            info = json.load(f)
        args = dict(ADDED, **info["fit"]["args"])
        groups.setdefault(tuple(args[k] for k in keys), []).append(info)
    if not groups:
        raise SystemExit(f"no */bundle.json under {root}")
    return dict(sorted(groups.items()))


def rows(root, every=False):
    """`(rows, fits left out)`: one row per condition, recipe and N; the baseline recipe unless `every`."""
    keys = CONDITION + SETTINGS + ("n",)
    out, hidden = [], 0
    for key, infos in grouped(root, keys).items():
        row = dict(zip(keys, key), repeats=len(infos))
        if not every and any(row[k] != v for k, v in RECIPE.items()):
            hidden += len(infos)
            continue
        for name, read, ranged in VALUES:
            values = [read(info) for info in infos]
            row[name] = float(np.median(values))
            if ranged:
                row[f"{name}_range"] = [float(min(values)), float(max(values))]
        out.append(row)
    return out, hidden


def condition_line(r):
    return (f"{r['structure']} network, {r['layout']}, marker noise {r['marker_noise_mm']:g} mm, "
            f"force error {r['force_error']:g}%")


def settings_text(r):
    return ", ".join(f"{k} {r[k]:g}" for k in SETTINGS)


def table(data, hidden=0):
    lines, current = [LEGEND], None
    if hidden:
        lines.append(f"{hidden} fits with other training settings are not shown: choose with --recipes first.")
    for r in data:
        block = [r[k] for k in CONDITION + SETTINGS]
        if block != current:
            current = block
            lines += ["", f"{condition_line(r)}  ({settings_text(r)})", HEADER]

        def ranged(key):
            low, high = r[f"{key}_range"]
            return f"{r[key]:8.3f} [{low:6.2f},{high:7.2f}]"

        lines.append(
            f"{r['n']:>8} {r['repeats']:>3} {ranged('fingertip_mm_median')} {ranged('fingertip_mm_99')} "
            f"{r['rotation_deg_median']:6.3f}/{r['rotation_deg_99']:6.3f} {ranged('body_worst_mm_99')} "
            f"{r['body_worst_layout_mm_99']:7.3f} {r['gripper_margin_mm']:8.3f} "
            f"{r['sphere_margin_mm']:7.3f} {r['coverage_all']:6.3f} {r['held_out_ee_mm_median']:8.3f} "
            f"{r['best_step']:7.0f}")
    return "\n".join(lines)


def recipe_rows(root):
    """For each condition and N with more than the baseline recipe, its recipes, best validation first."""
    keys = CONDITION + ("n",) + SETTINGS
    comparisons = {}
    for key, infos in grouped(root, keys).items():
        head, settings = key[:len(CONDITION) + 1], dict(zip(SETTINGS, key[len(CONDITION) + 1:]))
        losses = [info["fit"]["val_loss"] for info in infos]
        comparisons.setdefault(head, []).append(dict(
            zip(keys, key), baseline=settings == RECIPE, repeats=len(infos),
            subsets=sorted(info["fit"]["args"]["subset"] for info in infos),
            val_loss=float(np.mean(losses)), val_loss_range=[min(losses), max(losses)],
            train_loss=float(np.mean([info["fit"]["train_loss"] for info in infos])),
            best_step=float(np.median([info["fit"]["best_step"] for info in infos]))))
    return [sorted(group, key=lambda r: r["val_loss"]) for group in comparisons.values()
            if any(not r["baseline"] for r in group)]


def recipe_table(comparisons):
    if not comparisons:
        return "Only the baseline recipe has been fitted: nothing to compare."
    lines = ["Training settings compared by validation loss (mean over repeats), best first. Losses compare",
             "only within one block and over the same subsets: the scale and the split follow the rows."]
    for group in comparisons:
        base = next((r for r in group if r["baseline"]), None)
        lines += ["", f"{condition_line(group[0])}, N = {group[0]['n']}",
                  f"{'val loss':>10} {'range':>23} {'train loss':>10} {'step':>7} {'rep':>3}  settings"]
        if base is None:
            lines.append("  NO BASELINE fitted here")
        for r in group:
            changed = ", ".join(f"{k} {r[k]:g}" for k in SETTINGS if r[k] != RECIPE[k])
            note = "baseline" if r["baseline"] else changed
            if base is not None and r["subsets"] != base["subsets"]:
                note += f"  (subsets {r['subsets']}, baseline {base['subsets']})"
            low, high = r["val_loss_range"]
            lines.append(f"{r['val_loss']:10.4g} [{low:10.4g},{high:10.4g}] {r['train_loss']:10.4g} "
                         f"{r['best_step']:7.0f} {r['repeats']:>3}  {note}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--recipes", action="store_true", help="compare training settings by validation loss")
    ap.add_argument("--all", action="store_true", help="test errors of every recipe; only once one is chosen")
    ap.add_argument("--json", action="store_true", help="print the rows as JSON instead")
    args = ap.parse_args()
    if args.recipes:
        data = recipe_rows(args.root)
        text = recipe_table(data)
    else:
        data, hidden = rows(args.root, every=args.all)
        text = table(data, hidden)
    print(json.dumps(data, indent=1) if args.json else text)


if __name__ == "__main__":
    main()
