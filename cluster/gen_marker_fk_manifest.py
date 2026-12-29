#!/usr/bin/env python3
"""Write the work list of one round of benchmark runs on adopted marker-based forward models.

    python cluster/gen_marker_fk_manifest.py LFKJS --bundles n1000,n10000 --scenes plain,margin100

One unsharded item per bundle, scene, task, solver and start, on the grid and settings of the record's
rows (60 targets x 8 starts, 180 s, seed 1). The default arm is actuation space, which needs no flow and
one start protocol only, since its two coincide; `--arms learned --checkpoint F` is end-effector space on
the bundle F was trained for, and `--checkpoint recorded` takes each bundle's own flow on its recorded pairs, where
marker_fk_flow_scan_job.sh puts it. AL-SVGD takes its fielded settings, with kernel `q` in actuation space. The
list goes to `cluster/manifest_stage<STAGE>.txt`: commit it, stage, then `cluster/submit_bench.sh`.

A settings search (docs/learned-fk-eval-plan.md, E2) runs on other targets, `--seed 2 --grid 20x4`, with one item per
`--variants` entry: `pin` is the fielded setting, `NAME=VALUE` changes that one option of it. A setting that has won its
confirmation runs on the reported targets with `--confirmed`, beside the control as `grasp_anchor=mug_position+NAME=VALUE`.

IPOPT in actuation space runs the network on the CPU and never touches a GPU: `--cpu` drops the CUDA-graph
setting and the list runs with `PARTITION=xeon-p8`. `--compile` stays: there it compiles the forward network's
Jacobian, 6x faster on the CPU. Seconds of a CPU node are not compared with a GPU node's.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import gen_manifest as record  # noqa: E402

RUNG, MODELS = record.GVS_PRIMARY, "models/marker_fk"
RECORDED_FLOW = "models/{0}/{0}__n6__stepbest.npz"          # of the robot `<rung>_mfk_<bundle's sha>_rec`
CONTROL = "grasp_anchor=mug_position"        # a reported row of its own, not a setting to search
SOLVER_SETTINGS = {
    "ipopt": ["--set", f"max_iter={record.ITCAP_IPOPT_MAX_ITER}"],
    "svgd": record.SVGD_EXEC + record.SVGD_COLLISION + record.SVGD_BUDGET + record.SVGD_PINNED_V4,
}


def flow_tag(checkpoint):
    """Which flow, for the run's name: `net60000`, trained on the forward network's samples to step 60000, or `rec1000`, on
    the recorded pairs. Two flows must never share a name: a finished item is skipped by name."""
    robot, _, step = os.path.basename(checkpoint).rsplit(".", 1)[0].split("__")
    return ("rec" if robot.endswith("_rec") else "net") + step.removeprefix("step")


def varied(settings, variant):
    """`settings` with each `NAME=VALUE` of `variant` (several joined by `+`) changed or added; `pin` leaves them alone."""
    for change in [] if variant == "pin" else variant.split("+"):
        name = change.split("=", 1)[0]
        kept = [i for i in range(0, len(settings), 2) if settings[i + 1].split("=", 1)[0] != name]
        settings = [word for i in kept for word in settings[i:i + 2]] + ["--set", change]
    return settings


def items(stage, bundles, scenes, solvers, starts, arms, checkpoint, cpu=False, targets=60, guesses=8,
          wall=180.0, seed=1, variants=("pin",), tasks=("mug", "pose")):
    for name in bundles:
        with open(os.path.join(HERE, "..", MODELS, name, "bundle.json")) as f:
            info = json.load(f)
        known = info["scenes"]
        flow = RECORDED_FLOW.format(f"{RUNG}_mfk_{info['sha256'][:8]}_rec") if checkpoint == "recorded" else checkpoint
        for scene in scenes:
            if scene not in known:
                raise SystemExit(f"{name} has no scene {scene}: {', '.join(sorted(known))}")
            for solver in solvers:
                settings = list(SOLVER_SETTINGS[solver])
                if solver == "svgd" and arms == "numerical":
                    settings[settings.index("svgd_kernel=cz")] = "svgd_kernel=q"
                base = ["--set", f"correction_cost_weight={record.CORR_COST}"] + ([] if cpu else record.REMEASURE_GRAPH) + settings
                for task, token, placement in record.STATUSQUO_ROWS:
                    for start in starts if task in tasks else ():
                        for variant in variants:
                            tag = (f"sc_{stage}_{name}_{scene}_{solver}_{token}_{targets * guesses}_{int(wall)}_{start}"
                                   + (f"_{flow_tag(flow)}" if flow else "") + (f"_s{seed}" if seed != 1 else "")
                                   + ("" if variant == "pin" else "_" + variant.replace("=", "-").replace("+", "_")))
                            flags = (["--task", task, "--start", start, "--solver", solver] + placement
                                     + ["--config", "latent", "--scene", "hardened", "--shelf-inset", str(record.HARD_SHELF_INSET),
                                        "--rung", RUNG, "--fk", "marker", "--bundle", f"{MODELS}/{name}", "--scene-margins", scene]
                                     + (["--checkpoint", flow] if flow else []) + varied(base, variant))
                            yield from record.item(RUNG, tag, flags, targets, guesses, arms, wall, seed=seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", help="capitals and digits; names the list and every result directory")
    ap.add_argument("--bundles", required=True, help="adopted models, comma-separated")
    ap.add_argument("--scenes", default="plain,margin50,margin100")
    ap.add_argument("--solvers", default="ipopt")
    ap.add_argument("--starts", default="native")
    ap.add_argument("--arms", choices=("numerical", "learned"), default="numerical")
    ap.add_argument("--checkpoint", default=None, help="the flow of end-effector space; `recorded`: each bundle's own on its recorded pairs")
    ap.add_argument("--cpu", action="store_true", help="for xeon-p8: IPOPT in actuation space only")
    ap.add_argument("--grid", default="60x8", help="targets x starts; anything but 60x8 is a smoke or a search")
    ap.add_argument("--seed", type=int, default=1, help="of the targets and starts; 1 is the reported grid")
    ap.add_argument("--variants", default="pin", help="comma-separated: pin and NAME=VALUE changes of it, one item each")
    ap.add_argument("--confirmed", action="store_true",
                    help="this one non-default setting won its confirmation on seed 3 (E2): allow it on the reported targets")
    ap.add_argument("--tasks", default="mug,pose", help="mug is the grasp; the control grasp_anchor=mug_position exists only there")
    ap.add_argument("--append", action="store_true", help="add to the stage's existing list, e.g. the other space")
    args = ap.parse_args()
    if not set(args.tasks.split(",")) <= {row[0] for row in record.STATUSQUO_ROWS}:
        raise SystemExit(f"--tasks are among {', '.join(row[0] for row in record.STATUSQUO_ROWS)}")
    if args.cpu and (args.arms, args.solvers) != ("numerical", "ipopt"):
        raise SystemExit("--cpu is for IPOPT in actuation space; the rest needs a GPU")
    if args.confirmed and (args.seed != 1 or "," in args.variants or args.variants in ("pin", CONTROL)):
        raise SystemExit("--confirmed is for one non-default setting on the reported targets")
    if args.seed == 1 and (args.grid != "60x8" or not (args.confirmed or args.variants in ("pin", CONTROL))):
        raise SystemExit("seed 1 draws the reported targets, a smaller grid their first ones: smoke and search on another seed")
    if (args.arms == "learned") != (args.checkpoint is not None):
        raise SystemExit("--arms learned and --checkpoint go together")
    if not (args.stage.isalnum() and args.stage.isupper()):
        raise SystemExit("the stage's name is capitals and digits")
    rows = list(items(args.stage, args.bundles.split(","), args.scenes.split(","), args.solvers.split(","),
                      args.starts.split(","), args.arms, args.checkpoint, args.cpu,
                      *(int(v) for v in args.grid.split("x")), seed=args.seed, variants=args.variants.split(","), tasks=args.tasks.split(",")))
    if len({row["id"] for row in rows}) != len(rows):
        raise SystemExit("two items share one id")
    path = os.path.join(HERE, f"manifest_stage{args.stage}.txt")
    if args.append:
        with open(path) as f:
            there = {line.split("|")[0] for line in f if line.strip() and not line.startswith("#")}
        if there & {row["id"] for row in rows}:
            raise SystemExit(f"{path} already has some of these items")
    with open(path, "a" if args.append else "w") as f:
        f.write(f"# learned-ik stage {args.stage} manifest\n" * (not args.append)
                + f"# {'added' if args.append else 'generated'} by cluster/gen_marker_fk_manifest.py: {' '.join(sys.argv[1:])}\n"
                + "# format: <id>|<env assignments or ->|<script>|<args>\n" * (not args.append))
        for row in rows:
            assert not any(c.isspace() or c == "|" for word in row["args"] for c in word), row
            f.write(f"{row['id']}|{row['env']}|{row['script']}|{' '.join(row['args'])}\n")
    print(f"{path}: {len(rows)} items")


if __name__ == "__main__":
    main()
