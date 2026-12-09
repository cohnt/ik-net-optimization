"""The target-grid cache is the regenerated grid, and refuses anything else (src/target_grid_cache.py).

Toy problem of tests/test_fast_target_sampling.py, no plant:
  * a build interrupted at a checkpoint and resumed is the uninterrupted build;
  * build -> collect -> load hands back the regenerated targets (the same objects' values) and
    leaves the generator where regeneration does, with the PCG64 jump and with full replay;
  * the load REFUSES a tampered npz, an untracked key, a changed draw, a changed acceptance
    test, a cap the stream's longest rejection run exceeds, and a disagreeing grid_hash.

Tiers (tests/_tiers.py): `fast` only, ~2 s on one CPU core.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _tiers                                                             # noqa: E402
from test_fast_target_sampling import (REGIONS, _Pose, _collision_free, _draw,   # noqa: E402
                                       _point, _reach_ok, _screen)
from src.fast_target_sampling import SampleShelfTargetsFast                # noqa: E402
from src.shelf_regions import PointInShelfCompartments                     # noqa: E402
from src import target_grid_cache as tgc                                   # noqa: E402

N = 6
CAP = 10**6


def _args(**kw):
    a = dict(task="mug", scene="mobile", seed=3, targets=N, guesses=8, base_start="uniform",
             arms="learned", solver="svgd", overrides=["svgd_rho=1e5", "flow_cuda_graph=True"],
             target_cache=None, target_cache_mode="read",
             target_cache_digests="unused")
    a.update(kw)
    return argparse.Namespace(**a)


def _sample(rng, draw=_draw, collision_free=_collision_free, **extra):
    return lambda resume, on_block, record: SampleShelfTargetsFast(
        N, rng, lambda: draw(rng), collision_free, lambda q: _Pose(_point(q)), REGIONS,
        screen=_screen, max_consecutive_rejections=CAP, reach_ok=_reach_ok, block=97,
        resume=resume, on_block=on_block, record=record, **extra)


def _accepts(collision_free=_collision_free):
    def f(q):
        X = _Pose(_point(q))
        return bool(PointInShelfCompartments(X.translation(), REGIONS) and collision_free(q)
                    and not _screen(X))
    return f


def _draw_variable(rng):
    """Consumes a varying number of outputs: no jump possible, full replay."""
    q = _draw(rng)
    while rng.uniform() < 0.3:
        pass
    return q


def _regenerate(seed, draw=_draw):
    rng = np.random.default_rng(seed)
    qs, stats = _sample(rng, draw)(None, None, {})
    return qs, stats, rng.bit_generator.state


def test_resume_is_the_uninterrupted_run():
    qs0, st0, state0 = _regenerate(3)
    snaps = []
    rng = np.random.default_rng(3)
    _sample(rng)(None, lambda s: snaps.append(json.loads(json.dumps(
        dict(s, qs=[list(map(float, q)) for q in s["qs"]])))), {})
    assert len(snaps) >= 3, len(snaps)
    for snap in (snaps[0], snaps[len(snaps) // 2], snaps[-1]):
        rng = np.random.default_rng(12345)          # resume sets the state itself
        rec = {}
        qs, st = _sample(rng)(snap, None, rec)[0], None
        assert all(np.array_equal(a, b) for a, b in zip(qs0, qs))
        assert rng.bit_generator.state == state0
    print(f"PASS a resumed build is the uninterrupted one ({len(snaps)} block snapshots)")


def _build(tmp, seed=3, draw=_draw, interrupt_after=None):
    root, digests = os.path.join(tmp, "cache"), os.path.join(tmp, "digests.json")
    os.environ["LIK_TARGET_CHECKPOINT_SECONDS"] = "0"
    cache = tgc.GridCache(root, "write", digests)
    args = _args(seed=seed)
    rng = np.random.default_rng(seed)
    doc = tgc.KeyDoc(args, rng, N, "between_fingers", driver="toy")
    sample = _sample(rng, draw)
    if interrupt_after is not None:
        calls = [0]

        def sample(resume, on_block, record, inner=sample):
            def ob(s):
                on_block(s)
                calls[0] += 1
                if calls[0] >= interrupt_after:
                    raise KeyboardInterrupt
            return inner(resume, ob, record)
        try:
            cache.Build(doc, rng, sample)
            raise AssertionError("the interrupt never came")
        except KeyboardInterrupt:
            pass
        rng = np.random.default_rng(seed)
        doc = tgc.KeyDoc(args, rng, N, "between_fingers", driver="toy")
        sample = _sample(rng, draw)
    qs, st = cache.Build(doc, rng, sample)
    cache.CheckGrid(args, st, "abc123-mug")
    tgc.CollectEntries(root, digests)
    return root, digests, tgc.Key(doc), qs, rng.bit_generator.state


def _load(root, digests, seed=3, draw=_draw, accepts=None, cap=CAP, args=None):
    cache = tgc.GridCache(root, "read", digests)
    args = args or _args(seed=seed)
    rng = np.random.default_rng(seed)
    doc = tgc.KeyDoc(args, rng, N, "between_fingers", driver="toy")
    qs, st = cache.Load(doc, rng, lambda: draw(rng), accepts or _accepts(), cap)
    return qs, st, rng, cache, args


def test_build_collect_load_is_regeneration():
    tmp = tempfile.mkdtemp()
    try:
        for draw, jumped in ((_draw, True), (_draw_variable, False)):
            for interrupt in (None, 2):
                shutil.rmtree(tmp)
                os.makedirs(tmp)
                qs0, _, state0 = _regenerate(3, draw)
                root, digests, key, qb, sb = _build(tmp, draw=draw, interrupt_after=interrupt)
                assert all(np.array_equal(a, b) for a, b in zip(qs0, qb)) and sb == state0
                assert not os.path.exists(os.path.join(root, key, "checkpoint.json"))
                qs, st, rng, cache, args = _load(root, digests, draw=draw)
                assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(qs0, qs))
                assert rng.bit_generator.state == state0
                assert st["cache"]["mode"] == "read" and st["cache"]["jumped"] is jumped, st
                assert st["cache"]["spot_checked"] > 100
                cache.CheckGrid(args, st, "abc123-mug")
                assert st["cache"]["grid_hash_checked"] is True
                ## A guess layout no build recorded is not checked, and says so.
                st2 = dict(st, cache=dict(st["cache"]))
                cache.CheckGrid(_args(base_start="facing"), st2, "zzz-mug")
                assert st2["cache"]["grid_hash_checked"] is False
                ## Items differing only in solve-only arguments share the grid.
                _load(root, digests, draw=draw, args=_args(arms="numerical", solver="ipopt",
                                                           base_start="facing", guesses=2,
                                                           overrides=["max_iter=5"]))
        print("PASS build (also interrupted and resumed) -> collect -> load is the regenerated "
              "grid, jumping or replaying, and solve-only arguments share it")
    finally:
        shutil.rmtree(tmp)


def _refuses(fn, needle):
    try:
        fn()
    except RuntimeError as exc:
        assert needle in str(exc), (needle, str(exc))
        return
    raise AssertionError(f"no refusal ({needle})")


def test_load_refuses_anything_else():
    tmp = tempfile.mkdtemp()
    try:
        root, digests, key, qb, _ = _build(tmp)
        _refuses(lambda: _load(root, digests, seed=4), "is not in")
        _refuses(lambda: _load(root, digests, args=_args(scene="mobile_pillars_r120")), "is not in")
        _refuses(lambda: _load(root, digests, draw=lambda r: _draw(r) * 1.0000001),
                 "is not target")
        _refuses(lambda: _load(root, digests, accepts=_accepts(
            lambda q: _collision_free(q) and not np.array_equal(q, qb[0]))), "acceptance test now")
        ## A test that now ACCEPTS draws the build rejected (here: containment dropped).
        _refuses(lambda: _load(root, digests, accepts=lambda q: bool(_collision_free(q))),
                 "acceptance test now accepts")
        with open(digests) as fh:
            gap = json.load(fh)["entries"][key]["max_gap"]
        _refuses(lambda: _load(root, digests, cap=gap - 1), "regenerating would raise")
        _load(root, digests, cap=gap)
        _, st, _, cache, args = _load(root, digests)
        _refuses(lambda: cache.CheckGrid(args, st, "other-mug"), "a building run recorded")
        npz = os.path.join(root, key, "targets.npz")
        with np.load(npz) as z:
            t, i = z["targets"].copy(), z["indices"]
        t[0, 0] += 1e-15
        np.savez(npz, targets=t, indices=i)
        _refuses(lambda: _load(root, digests), "digest disagrees")
        ## Collecting a disagreeing build refuses too.
        with open(os.path.join(root, key, "entry.json")) as fh:
            e = json.load(fh)
        e["targets_sha256"] = "0" * 64
        with open(os.path.join(root, key, "entry.json"), "w") as fh:
            json.dump(e, fh)
        _refuses(lambda: tgc.CollectEntries(root, digests), "disagrees with the tracked")
        print("PASS the load refuses a tampered npz, an untracked key, a changed draw or "
              "acceptance test, an exceeded cap and a disagreeing grid_hash")
    finally:
        shutil.rmtree(tmp)


GROUPS = {"fast": [test_resume_is_the_uninterrupted_run, test_build_collect_load_is_regeneration,
                   test_load_refuses_anything_else]}

if __name__ == "__main__":
    sys.exit(_tiers.run(GROUPS))
