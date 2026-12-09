"""The same shelf targets as `SampleShelfTargets`, drawn cheaper (Tommy, 2026-12-08).

The sampler fix, steps 1-3 (docs/notes-mobile-base.md), on every scene and robot (`--target-sampler fast`, the
default since 2026-12-08; `plain` keeps the old loop; fixed base too: Tommy, "apply sampler code speedups to
all experiments if applicable, so long as results don't change"). It returns EXACTLY the
targets the plain sampler
returns from the same generator, in the same order, and leaves the generator in the same
state -- a test pins all three (tests/test_fast_target_sampling.py), and the identity job
checks them on every robot and scene. A draw is accepted when it is collision-free AND its
containment point lies in a compartment AND (grasp) the mug screen passes; that is a
conjunction, so testing its parts in another order cannot change which draws pass. What
changes is the cost:

  1. cheap tests first: reach pre-reject, then the containment point, then the exact
     collision query, then the mug screen. The collision query -- the expensive one on the
     rigid arms -- now runs only on draws that land in a compartment.
  2. the reach pre-reject (mobile base): a draw whose arm base `A` is farther from every
     compartment than the arm's rigorous reach bound (src/mobile_base/reach.py) cannot land
     in one, so it is rejected before any FK. Necessary condition only: no draw that could
     pass is rejected. (On the fixed base every draw has the same base: nothing to gain.)
  3. batched FK (`block_points`, the soft PCS arm): containment points for a block of draws
     come from one vectorised map, tested against compartments PADDED by `pad` (1e-6 m); a
     draw outside every padded box is rejected, and EVERY other draw is decided by the exact
     single-draw path, so an accepted target never depends on the batched values -- and a
     stored target is the draw itself, not an FK output. A batched point can differ from the
     single-draw one only in the last bits (reduction order); the first draw of every block
     is recomputed through the single-draw path and the sampler RAISES if the two differ by
     more than pad / 10, so a rejection by the batch is always one the exact path makes too.
     The block is drawn ahead, so the generator state is saved first and, once the last
     target is found, restored and advanced by exactly the draws used.

What does change: the rejection counters. A draw is charged to the FIRST test it fails, so
`collision_rejected` counts only draws that were already inside a compartment, and a new
`reach_rejected` appears; `accept_rate_of_collision_free` cannot be computed (most draws are
never collision-checked) and is omitted. `sampler: "fast"` marks such stats.
"""

import os
import time

import numpy as np

from src.shelf_regions import PaddedShelfCompartments, PointInShelfCompartments


def SampleShelfTargetsFast(n, rng, draw, collision_free, target_pose, regions, screen=None,
                           max_consecutive_rejections=None, label="", progress=None,
                           reach_ok=None, block_points=None, block=1024, pad=1e-6,
                           resume=None, on_block=None, record=None):
    """`draw()` -> a candidate, drawing ONLY from `rng` (the plain sampler's own `draw`; its
    state is saved and restored around blocks).
    `reach_ok(q)` -> False only if q's containment point cannot be in a compartment.
    `block_points(list of q)` -> (len, 3) approximate containment points (to within `pad`).
    Resumable (the target-grid cache's builds, src/target_grid_cache.py): `on_block(snap)` is
    called after every WHOLE block with the sampler's complete state, `resume` is such a snap
    to continue from; a block boundary is a point where the stream has advanced exactly
    `drawn` draws, so a resumed run is the uninterrupted one. `record`, a dict, receives
    `indices`: each accepted draw's 0-based position in the stream.
    Returns (qs, stats) like SampleShelfTargets."""
    if regions is None:
        raise ValueError("the fast sampler needs shelf regions (there is nothing to pre-reject)")
    if max_consecutive_rejections is None:
        from src.target_screening import MAX_CONSECUTIVE_REJECTIONS
        max_consecutive_rejections = MAX_CONSECUTIVE_REJECTIONS
    padded = PaddedShelfCompartments(regions, pad) if block_points is not None else None
    qs = []
    stats = dict(drawn=0, reach_rejected=0, containment_rejected=0, collision_rejected=0,
                 penetration_rejected=0, accepted=0, sampler="fast")
    consecutive = 0
    indices = []
    seconds_before = 0.0
    if resume is not None:
        qs = [np.array(q, dtype=float) for q in resume["qs"]]
        stats = dict(resume["stats"])
        consecutive = int(resume["consecutive"])
        indices = [int(i) for i in resume["indices"]]
        seconds_before = float(resume.get("seconds", 0.0))
        rng.bit_generator.state = resume["rng_state"]
        if not (len(qs) == len(indices) == stats["accepted"] < n):
            raise ValueError(f"{label}: an inconsistent resume point "
                             f"({len(qs)} targets, {len(indices)} indices, n = {n})")
    tally = float(os.environ.get("LIK_TARGET_TALLY_SECONDS", "0") or 0)
    t0 = time.monotonic()
    t_next = t0 + tally
    while len(qs) < n:
        state = rng.bit_generator.state
        cands = [draw() for _ in range(block)]
        near = [reach_ok is None or reach_ok(q) for q in cands]
        pts = None
        if block_points is not None:
            idx = [k for k, ok in enumerate(near) if ok]
            pts = dict(zip(idx, block_points([cands[k] for k in idx]))) if idx else {}
            if idx:   # the guard: one draw per block through the exact single-draw path
                err = float(np.linalg.norm(pts[idx[0]]
                                           - np.asarray(target_pose(cands[idx[0]]).translation())))
                stats["batch_fk_max_err"] = max(stats.get("batch_fk_max_err", 0.0), err)
                if not err <= pad / 10:
                    raise RuntimeError(f"{label}: batched FK differs from the single-draw path "
                                       f"by {err:.3e} m (> pad / 10 = {pad / 10:.1e})")
        for k, q in enumerate(cands):
            stats["drawn"] += 1
            if tally > 0 and stats["drawn"] % 1000 == 0 and time.monotonic() >= t_next:
                t_next += tally
                el = time.monotonic() - t0
                print("target tally %s: %.0f s, %d drawn, %d accepted (%d reach, %d shelf, "
                      "%d collision, %d penetrating), %.0f draws/s"
                      % (label or "SampleShelfTargetsFast", el, stats["drawn"],
                         stats["accepted"], stats["reach_rejected"],
                         stats["containment_rejected"], stats["collision_rejected"],
                         stats["penetration_rejected"], stats["drawn"] / el), flush=True)
            rejected = None
            if not near[k]:
                rejected = "reach_rejected"
            elif pts is not None and not PointInShelfCompartments(pts[k], padded):
                rejected = "containment_rejected"
            else:
                X = target_pose(q)
                if not PointInShelfCompartments(X.translation(), regions):
                    rejected = "containment_rejected"
                elif not collision_free(q):
                    rejected = "collision_rejected"
                elif screen is not None and screen(X):
                    rejected = "penetration_rejected"
            if rejected is not None:
                stats[rejected] += 1
                consecutive += 1
                if consecutive > max_consecutive_rejections:
                    raise RuntimeError(
                        "%s: %d consecutive candidates rejected (%d by reach, %d outside "
                        "every shelf compartment, %d on collision, %d penetrating the scene). "
                        "Accepted %d of %d targets from %d draws. Either the inset is too deep "
                        "for this robot or the guard is too tight -- see "
                        "scripts/probe_shelf_acceptance.py, which prints the trip probability "
                        "for each inset."
                        % (label or "SampleShelfTargetsFast", consecutive,
                           stats["reach_rejected"], stats["containment_rejected"],
                           stats["collision_rejected"], stats["penetration_rejected"],
                           len(qs), n, stats["drawn"]))
                continue
            consecutive = 0
            stats["accepted"] += 1
            qs.append(q)
            indices.append(stats["drawn"] - 1)
            if progress is not None:
                progress.update(1)
            if len(qs) == n:
                ## Leave the generator exactly where the plain sampler would: k + 1 draws
                ## into this block, not `block`.
                rng.bit_generator.state = state
                for _ in range(k + 1):
                    draw()
                break
        else:
            if on_block is not None:
                on_block(dict(qs=qs, stats=dict(stats), consecutive=consecutive,
                              indices=list(indices), rng_state=rng.bit_generator.state,
                              seconds=seconds_before + time.monotonic() - t0))
    if record is not None:
        record["indices"] = indices
        record["seconds"] = seconds_before + time.monotonic() - t0
    if progress is not None:
        progress.close()
    if tally > 0:
        stats["sampling_seconds"] = seconds_before + time.monotonic() - t0
    stats["accept_rate"] = stats["accepted"] / max(stats["drawn"], 1)
    return qs, stats


## ----------------------------- the drivers' entry point ----------------------------- ##

def SampleTargets(program, mobile_setup, rng, frame_name, args, n, **kw):
    """Every driver's target-sampling call: `SampleShelfTargets(n, **kw)`, or under
    `--target-sampler fast` (and shelf placement) the same targets drawn by
    `SampleShelfTargetsFast` with what this program supports: the reach pre-reject on a mobile
    base, batched FK on the soft PCS arm. `kw` is the plain sampler's keyword set; its `draw`
    must draw from `rng` only (every driver's does)."""
    from src.target_screening import SampleShelfTargets
    qs, stats = _Sample(program, mobile_setup, rng, frame_name, args, n, kw)
    if float(os.environ.get("LIK_TARGET_TALLY_SECONDS", "0") or 0) > 0:
        ## Opt-in (the probes and the identity check): where the generator stands after the
        ## grid, so plain and fast can be shown to leave it in the same place.
        import hashlib
        stats["rng_state_after"] = hashlib.sha1(
            repr(rng.bit_generator.state).encode()).hexdigest()[:16]
    return qs, stats


def _Sample(program, mobile_setup, rng, frame_name, args, n, kw):
    from src.target_screening import SampleShelfTargets
    from src.target_grid_cache import CacheFromArgs, KeyDoc
    cache = CacheFromArgs(args)
    if cache is not None:
        if kw.get("regions") is None:
            raise SystemExit("--target-cache needs shelf placement (the cached grids are shelf grids)")
        doc = KeyDoc(args, rng, n, frame_name)
        if cache.mode == "read":
            regions, target_pose = kw["regions"], kw["target_pose"]
            collision_free, screen = kw["collision_free"], kw.get("screen")
            from src.shelf_regions import PointInShelfCompartments

            def accepts(q):
                X = target_pose(q)
                return bool(PointInShelfCompartments(X.translation(), regions)
                            and collision_free(q) and not (screen is not None and screen(X)))
            if kw.get("progress") is not None:
                kw["progress"].close()
            return cache.Load(doc, rng, kw["draw"], accepts, kw.get("max_consecutive_rejections"))
        if getattr(args, "target_sampler", "plain") != "fast":
            raise SystemExit("--target-cache-mode write needs --target-sampler fast (resumable)")
        return cache.Build(doc, rng, lambda resume, on_block, record: _SampleFast(
            program, mobile_setup, frame_name, n, dict(kw, resume=resume, on_block=on_block,
                                                       record=record), rng))
    if getattr(args, "target_sampler", "plain") != "fast" or kw.get("regions") is None:
        return SampleShelfTargets(n, **kw)
    return _SampleFast(program, mobile_setup, frame_name, n, kw, rng)


def _SampleFast(program, mobile_setup, frame_name, n, kw, rng):
    frame = program.plant.GetFrameByName(frame_name)
    reach_ok, bound = None, None
    if mobile_setup is not None:
        from src.mobile_base.reach import REACH_MARGIN, ReachBound
        from src.shelf_regions import DistanceToShelfCompartments
        bound = ReachBound(program, frame) + REACH_MARGIN
        regions = kw["regions"]

        def reach_ok(v):
            b, _ = program.SplitPlantQ(v)
            return DistanceToShelfCompartments(program.X_WA(b).translation(), regions) <= bound
    qs, stats = SampleShelfTargetsFast(
        n, rng, kw.pop("draw"), kw.pop("collision_free"), kw.pop("target_pose"),
        kw.pop("regions"), reach_ok=reach_ok,
        block_points=SoftBlockPoints(program, frame, mobile_setup is not None), **kw)
    if bound is not None:
        stats["reach_bound"] = bound
    return qs, stats


def SoftBlockPoints(program, frame, mobile):
    """Containment points of a block of grid vectors on the soft PCS arm -- one vectorised
    strain map, then the plant's own FK per draw on a context of its own -- or None on a robot
    whose FK is Drake's (nothing to batch)."""
    from src.soft_arm.params import SoftArmSpec
    if not isinstance(getattr(program, "spec", None), SoftArmSpec):
        return None
    if getattr(program, "fk_surrogate", None) is not None:
        return None
    import torch
    plant = program.plant
    context = plant.CreateDefaultContext()
    n_arm = program.num_arm_dof
    if mobile:
        def plant_qs(V):
            with torch.no_grad():
                F = program._mobile_map(torch.as_tensor(V[:, :3 + n_arm],
                                                        dtype=torch.float64)).numpy()
            return [program._Plant(V[i, :3], F[i]) for i in range(len(V))]
    else:
        fmap = program.TorchConfigToPlantQ()

        def plant_qs(V):
            with torch.no_grad():
                return list(fmap(torch.as_tensor(V, dtype=torch.float64)).numpy())

    def points(vs):
        qs = plant_qs(np.asarray(vs, dtype=float))
        out = np.empty((len(qs), 3))
        for i, q in enumerate(qs):
            plant.SetPositions(context, q)
            out[i] = frame.CalcPoseInWorld(context).translation()
        return out
    return points
