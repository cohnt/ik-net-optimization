"""What a benchmark driver needs under `--scene mobile`, in one place for all four drivers.

The drivers keep their own grid loop; this supplies the mobile pieces -- the argument, the
program classes, the target draw, the compartment table of the new room, and the per-cell
starts under the chosen base-start rule -- so the four drivers differ only in a few lines that
call it, rather than in four copies of it.
"""

import numpy as np

from src.mobile_base.starts import BASE_START_RULES, CellRng, MobileGrid
from src.shelf_regions import MOBILE_SHELF_WELDS, ShelfCompartmentRegions
from src.target_screening import MAX_CONSECUTIVE_REJECTIONS, SCENES

MOBILE_MAX_CONSECUTIVE_REJECTIONS = 2_000_000
## The mobile PILLAR scenes (Tommy, 2026-12-08, step 5): acceptance there is 1e-5 to ~1e-6, at
## which 2e6 consecutive rejections trip with odds from ~1e-5 to ~1 over 60 targets (the D4
## probe). The cap only stops the sampler; a grid that completes is the same at any cap.
MOBILE_PILLAR_MAX_CONSECUTIVE_REJECTIONS = 200_000_000


def AddMobileArgs(p):
    p.add_argument("--base-start", choices=BASE_START_RULES, default=None,
                   help="--scene mobile only: the base-start rule (src/mobile_base/starts.py). "
                        "uniform = base uniform in its box; facing = ../codebase's target-aware "
                        "facing_axis stand-off with jitter; home = (1.5, 0, 0) every cell. "
                        "Applied identically to every arm of the run.")
    p.add_argument("--target-sampler", choices=("plain", "fast"), default="fast",
                   help="any scene: `fast` (the default since 2026-12-08, after the identity "
                        "check, docs/notes-mobile-base.md) draws EXACTLY the plain sampler's targets "
                        "(same grid, same generator state after) more cheaply -- cheap tests "
                        "first, a rigorous reach pre-reject, batched soft PCS FK "
                        "(src/fast_target_sampling.py). Only the rejection counters differ. Registered "
                        "here because every driver calls AddMobileArgs.")
    p.add_argument("--target-cache", default=None, metavar="DIR",
                   help="any scene, shelf placement: the target-grid cache (src/target_grid_cache.py). "
                        "read: load this grid's targets, checked against the tracked digests and "
                        "replayed against this run's own stream and acceptance test, refusing on "
                        "any disagreement; write: sample (resumably) and store them. Relative "
                        "paths are from the repository root.")
    p.add_argument("--target-cache-mode", choices=("read", "write"), default="read")
    p.add_argument("--target-cache-digests", default="data/target_grid_digests.json",
                   metavar="FILE", help="the tracked digests a read checks against")


def CheckMobileArgs(args):
    from src.mobile_base.pillars import IsMobileScene
    mobile = IsMobileScene(getattr(args, "scene", None))
    if mobile and args.base_start is None:
        raise SystemExit(f"--scene {args.scene} needs --base-start {{uniform,facing,home}}")
    if not mobile and args.base_start is not None:
        raise SystemExit("--base-start applies only under --scene mobile")
    if mobile:
        bad = [a for a in args.arms.split(",") if a not in ("learned", "numerical")]
        if bad:
            raise SystemExit(f"--scene mobile: only the learned and joint-space arms have a "
                             f"mobile formulation; refused {bad}")
        if getattr(args, "guess_filter", "none") != "none":
            raise SystemExit("--scene mobile: --guess-filter is an analytic-chart filter")
        ## Acceptance in the mobile room is ~1 in 9000 draws (Panda pose, measured
        ## 2026-11-25) against the hardened scene's 0.2-0.7%: at the fixed-base default of
        ## 50000 a 60-target grid would give up about one time in five. ../codebase's PR2
        ## (1 in 10500) used 2e6; so does this, unless the caller set a value.
        if args.max_target_rejections == MAX_CONSECUTIVE_REJECTIONS:
            args.max_target_rejections = (
                MOBILE_PILLAR_MAX_CONSECUTIVE_REJECTIONS if args.scene != "mobile"
                else MOBILE_MAX_CONSECUTIVE_REJECTIONS)
    return mobile


def MobileTagTokens(args):
    from src.mobile_base.pillars import IsMobileScene
    return [f"base{args.base_start}"] if IsMobileScene(args.scene) else []


def CheckMobileObstacles(args):
    """Spheres (`--obstacles per_target`) on the mobile base: plain `--scene mobile` only, the
    PROPOSED rule (OBST unchanged; the witness is the full generating configuration with the
    platform counted as robot). Spheres on a mobile pillar scene are not part of the plan."""
    from src.mobile_base.pillars import IsMobileScene
    if (IsMobileScene(getattr(args, "scene", None)) and args.scene != "mobile"
            and args.obstacles != "none"):
        raise SystemExit(f"--scene {args.scene} does not take --obstacles (one family per run)")


def MobileClass(robot, task, arm):
    from src.mobile_base.robots import MOBILE_CLASSES
    key = ("screw" if robot.startswith("screw") else "soft" if robot.startswith("soft")
           else "cusp" if robot.startswith("cusp") else robot)
    return MOBILE_CLASSES[(key, task, arm)]


class MobileSetup:
    def __init__(self, robot, sampler, args):
        self.sampler = sampler
        self.rule = args.base_start
        self.seed = args.seed
        wrist = SCENES[(robot, "pose")].wrist_frame
        self.grid = MobileGrid(
            sampler,
            lambda v: sampler.collision_free_constraint_eval.Eval(sampler.GridToPlantQ(v)) < 1,
            wrist)
        self.start_draws = []
        self.starts_in_collision = []
        self.Attach(sampler)      # the warm-up solve draws native particles on the sampler

    def Draw(self, rng):
        return self.grid.Draw(rng)

    @staticmethod
    def Regions(shelf_inset):
        return ShelfCompartmentRegions(shelf_inset, welds=MOBILE_SHELF_WELDS)

    def Guesses(self, target_qs, n_guesses):
        """`guesses[i][j]` = cell (i, j)'s `q_init` under the rule, each from its own stream."""
        plant, ctx = self.sampler.plant, self.sampler.plant_context
        guesses = []
        for i, q in enumerate(target_qs):
            plant.SetPositions(ctx, self.sampler.GridToPlantQ(q))
            X_WT = self.sampler.frame.CalcPoseInWorld(ctx)
            row = []
            for j in range(n_guesses):
                g, draws, free = self.grid.Start(self.rule, X_WT,
                                                 CellRng(self.seed, i, j, self.rule))
                row.append(g)
                self.start_draws.append(draws)
                if not free:
                    self.starts_in_collision.append([i, j])
            guesses.append(row)
        return guesses

    def Attach(self, program):
        """Give a per-cell program the cell's base-start rule (the swarm's native base draw)."""
        program.base_start_rule = self.rule
        program.base_start_grid = self.grid
        return program

    def Metadata(self):
        return dict(mobile_base=True, base_start=self.rule,
                    base_limits=[[float(v) for v in b] for b in self.sampler.BaseLimits()],
                    approach_axis_in_target=[float(v) for v in self.grid.approach_T],
                    median_start_draws=float(np.median(self.start_draws))
                    if self.start_draws else None,
                    starts_in_collision=self.starts_in_collision)
