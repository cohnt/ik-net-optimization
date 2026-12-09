"""The target-grid cache: draw each grid's targets once, reuse them in every item that poses it.

Tommy, 2026-12-08: "You can build the grid cache". It must be BIT-IDENTICAL to regenerating
the grid, and it follows ../codebase's design where that design applies: sha256 digests of the
targets in a TRACKED json (`data/target_grid_digests.json`, as ../codebase's `meta["inputs"]`),
and a refusal on any disagreement. ../codebase's per-target streams are NOT adopted: they would
change which targets the grids hold, and the record's grids come from one sequential stream.

What is cached is exactly what target sampling hands the driver: the targets, the generator
state after them (fixed-base guesses are drawn from the same stream next), and the sampling
stats. Each grid lives in `<cache>/<key>/`:

    targets.npz   targets (n, nq) float64, indices (n,) int64: each target's draw position
    entry.json    the key's inputs, digests, generator states, stats (written by the build)
    grid_<label>.json   the grid_hash a building run computed for that guess layout
    checkpoint.npz/.json  a build in progress (resumable at block boundaries)

THE KEY is the inputs that decide the targets: the driver, every driver argument except the
solve-only ones (KEY_EXCLUDED_ARGS -- arms, solver, base-start rule, guesses, sphere obstacles,
shard, ...), `--set` overrides except the solve-only families, and the generator state before
sampling. An argument missing from the exclusions only stops two items from sharing a grid
(the load then refuses: no such key), never makes them share a wrong one.

LOADING (`--target-cache DIR`, mode read) checks, and RAISES on any failure:
  1. the key is in the tracked json, and the npz's targets and indices have its sha256 digests;
  2. replaying the run's own `draw()` from the run's own generator reproduces every target
     bit for bit at its recorded position, and ends in the tracked post-sampling state. A draw
     that consumes a fixed number of 64-bit outputs is replayed by jumping the PCG64 there
     (`advance`); otherwise every draw is replayed;
  3. the run's own acceptance test (containment, collision, mug screen -- the plain sampler's
     exact path) accepts every target and rejects SPOT_CHECKS other draws of the stream: a
     changed scene, robot or region set shows up as a disagreement;
  4. the run's rejection cap: if the longest run of rejections in the stream exceeds it, the
     regenerating sampler would have raised, so the load raises;
  5. the driver's grid_hash, for every guess layout a building run recorded (`CheckGrid`).
Then the generator is left in the post-sampling state, as regeneration leaves it.

BUILDING (mode write) samples as usual (the fast sampler), checkpointing every
LIK_TARGET_CHECKPOINT_SECONDS (default 300) so a build longer than a job's wall resumes in the
next job, and writes the entry. `scripts/collect_target_grid_cache.py` merges the entries copied
back from a cluster into the tracked json. Cluster files are DATA: npz loads with
allow_pickle=False, and the tracked digests are what the load trusts.
"""

import hashlib
import json
import os
import sys
import time

import numpy as np

CACHE_VERSION = 1
DEFAULT_DIGESTS = "data/target_grid_digests.json"
SPOT_CHECKS = 2000
SPOT_SEED = 0x67726964   # "grid": which non-accepted draws the load re-tests

#: Driver arguments that do not decide the targets: they shape the solve or the guesses only.
KEY_EXCLUDED_ARGS = frozenset({
    "arms", "base_start", "cells", "cell_timeout", "compile", "guesses", "guess_filter",
    "obstacle_count", "obstacles", "prepare_only", "shard", "solver", "start", "tag",
    "task_tol", "wall_time", "target_sampler", "target_cache", "target_cache_mode",
    "target_cache_digests", "max_target_rejections", "overrides"})
#: `--set` families that configure a solver, never the sampler's program.
SOLVE_ONLY_OVERRIDE_PREFIXES = ("svgd_", "ipopt_", "snopt_", "nlopt_")
SOLVE_ONLY_OVERRIDES = frozenset({"flow_cuda_graph", "correction_cost_weight", "max_iter"})


## ------------------------------- digests ------------------------------------------ ##

def InputDigest(value):
    """sha256 over an array's dtype, shape and bytes (../codebase `src/results_io.py`)."""
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def StateDigest(state):
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def _RepoDir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _StagedCommit():
    try:
        with open(os.path.join(_RepoDir(), ".staged-commit")) as fh:
            return fh.read().strip()
    except OSError:
        return None


def _AtomicWrite(path, write):
    tmp = f"{path}.tmp.{os.getpid()}"
    write(tmp)
    os.replace(tmp, path)


def _WriteJson(path, doc):
    def w(tmp):
        with open(tmp, "w") as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
    _AtomicWrite(path, w)


def _WriteNpz(path, **arrays):
    def w(tmp):
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
    _AtomicWrite(path, w)


def _LoadNpz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


## --------------------------------- the key ---------------------------------------- ##

def KeyDoc(args, rng, n, frame_name, driver=None):
    """The inputs that decide a grid's targets (see the module docstring)."""
    fields = {k: (v if isinstance(v, (int, float, bool, type(None))) else str(v))
              for k, v in sorted(vars(args).items()) if k not in KEY_EXCLUDED_ARGS}
    overrides = sorted(o for o in getattr(args, "overrides", [])
                       if not (o.split("=", 1)[0].startswith(SOLVE_ONLY_OVERRIDE_PREFIXES)
                               or o.split("=", 1)[0] in SOLVE_ONLY_OVERRIDES))
    return dict(version=CACHE_VERSION,
                driver=driver or os.path.basename(sys.argv[0]),
                args=fields, overrides=overrides, n=int(n), frame=str(frame_name),
                rng_before=StateDigest(rng.bit_generator.state))


def Key(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:20]


def GridLabel(args):
    """The guess layout a grid_hash depends on beyond the targets."""
    return f"g{args.guesses}_{getattr(args, 'base_start', None) or 'fixed'}"


def MaxGap(indices):
    """The longest run of rejections before an acceptance (the plain sampler's counter)."""
    prev, gap = -1, 0
    for i in indices:
        gap = max(gap, int(i) - prev - 1)
        prev = int(i)
    return gap


## -------------------------------- the store --------------------------------------- ##

class GridCache:
    def __init__(self, root, mode, digests=DEFAULT_DIGESTS):
        if mode not in ("read", "write"):
            raise ValueError(f"target cache mode {mode!r}")
        self.root = root if os.path.isabs(root) else os.path.join(_RepoDir(), root)
        self.mode = mode
        self.digests_path = digests if os.path.isabs(digests) else os.path.join(_RepoDir(), digests)

    def dir(self, key):
        return os.path.join(self.root, key)

    def Tracked(self, key):
        try:
            with open(self.digests_path) as fh:
                entries = json.load(fh)["entries"]
        except FileNotFoundError:
            raise RuntimeError(f"target cache: no tracked digests at {self.digests_path}")
        if key not in entries:
            raise RuntimeError(
                f"target cache: grid {key} is not in {self.digests_path} -- build it "
                "(--target-cache-mode write), collect it, commit the digests")
        return entries[key]

    ## ------------------------------- build ------------------------------------ ##

    def Build(self, doc, rng, sample):
        """Sample (resuming a checkpoint if one is there) and write the entry.
        `sample(resume, on_block, record)` -> (qs, stats), drawing from `rng`."""
        key = Key(doc)
        d = self.dir(key)
        os.makedirs(d, exist_ok=True)
        ck_json, ck_npz = os.path.join(d, "checkpoint.json"), os.path.join(d, "checkpoint.npz")
        resume = None
        if os.path.exists(ck_json) and os.path.exists(ck_npz):
            with open(ck_json) as fh:
                meta = json.load(fh)
            arrays = _LoadNpz(ck_npz)
            if meta.get("key") != key or InputDigest(arrays["qs"]) != meta["qs_sha256"]:
                raise RuntimeError(f"target cache: checkpoint in {d} does not belong to this key")
            resume = dict(meta["snap"], qs=list(arrays["qs"]), indices=list(arrays["indices"]))
            print(f"target cache {key}: resuming at {len(resume['qs'])} targets, "
                  f"{resume['stats']['drawn']} draws", flush=True)
        every = float(os.environ.get("LIK_TARGET_CHECKPOINT_SECONDS", "300") or 300)
        last = [time.monotonic()]

        def on_block(snap):
            if time.monotonic() - last[0] < every:
                return
            last[0] = time.monotonic()
            qs = (np.array(snap["qs"], dtype=float) if snap["qs"]
                  else np.zeros((0, 0)))
            _WriteNpz(ck_npz, qs=qs, indices=np.array(snap["indices"], dtype=np.int64))
            rest = {k: v for k, v in snap.items() if k not in ("qs", "indices")}
            _WriteJson(ck_json, dict(key=key, qs_sha256=InputDigest(qs), snap=rest))

        record = {}
        qs, stats = sample(resume, on_block, record)
        targets = np.array(qs, dtype=float)
        indices = np.array(record["indices"], dtype=np.int64)
        entry = dict(key=key, doc=doc, n=len(qs), nq=int(targets.shape[1]),
                     targets_sha256=InputDigest(targets), indices_sha256=InputDigest(indices),
                     rng_after=StateDigest(rng.bit_generator.state),
                     max_gap=MaxGap(indices), drawn=int(stats["drawn"]),
                     stats=dict(stats),
                     seconds=record.get("seconds"), commit=_StagedCommit(),
                     job=os.environ.get("SLURM_JOB_ID"))
        old = os.path.join(d, "entry.json")
        if os.path.exists(old):
            with open(old) as fh:
                prev = json.load(fh)
            for f in ("targets_sha256", "indices_sha256", "rng_after"):
                if prev.get(f) != entry[f]:
                    raise RuntimeError(f"target cache {key}: this build's {f} differs from the "
                                       "entry already written -- two regenerations disagree")
        else:
            _WriteNpz(os.path.join(d, "targets.npz"), targets=targets, indices=indices)
            _WriteJson(old, entry)
        for p in (ck_json, ck_npz):
            if os.path.exists(p):
                os.remove(p)
        stats["cache"] = dict(key=key, mode="write")
        return qs, stats

    ## -------------------------------- load ------------------------------------ ##

    def Load(self, doc, rng, draw, accepts, max_consecutive_rejections):
        """The checked load (module docstring, steps 1-4). `accepts(q)` -> bool is the plain
        sampler's exact acceptance test."""
        key = Key(doc)
        t0 = time.monotonic()
        tr = self.Tracked(key)
        arrays = _LoadNpz(os.path.join(self.dir(key), "targets.npz"))
        targets, indices = arrays["targets"], arrays["indices"]
        for name, arr, want in (("targets", targets, tr["targets_sha256"]),
                                ("indices", indices, tr["indices_sha256"])):
            if InputDigest(arr) != want:
                raise RuntimeError(f"target cache {key}: {name} digest disagrees with the tracked one")
        if len(targets) != doc["n"] or len(indices) != doc["n"]:
            raise RuntimeError(f"target cache {key}: {len(targets)} targets, the run wants {doc['n']}")
        cap = max_consecutive_rejections
        if cap is None:
            from src.target_screening import MAX_CONSECUTIVE_REJECTIONS
            cap = MAX_CONSECUTIVE_REJECTIONS
        gap = MaxGap(indices)
        if gap > cap:
            raise RuntimeError(f"target cache {key}: {gap} consecutive candidates rejected "
                               f"before an acceptance (> cap {cap}); regenerating would raise")
        last = int(indices[-1])
        spot = np.random.default_rng(SPOT_SEED).integers(0, last + 1, size=SPOT_CHECKS)
        spot = sorted(set(int(i) for i in spot) - set(int(i) for i in indices))
        wanted = dict.fromkeys(spot, "reject")
        wanted.update({int(i): j for j, i in enumerate(indices)})
        drawn, jumped = self._Replay(rng, draw, wanted, last + 1, tr["rng_after"])
        if StateDigest(rng.bit_generator.state) != tr["rng_after"]:
            raise RuntimeError(f"target cache {key}: the replayed stream ends in a different "
                               "generator state than the build's")
        for i, j in wanted.items():
            if j == "reject":
                continue
            if not np.array_equal(np.asarray(drawn[i], dtype=float), targets[j]):
                raise RuntimeError(f"target cache {key}: draw {i} is not target {j} -- the "
                                   "stream or the draw changed since the build")
        bad = [j for j in range(len(targets)) if not accepts(targets[j])]
        if bad:
            raise RuntimeError(f"target cache {key}: the acceptance test now rejects targets {bad}")
        flipped = [i for i in spot if accepts(drawn[i])]
        if flipped:
            raise RuntimeError(f"target cache {key}: the acceptance test now accepts draws "
                               f"{flipped[:10]} that the build rejected")
        stats = dict(tr["stats"])
        stats["cache"] = dict(key=key, mode="read", spot_checked=len(spot), jumped=jumped,
                              load_seconds=time.monotonic() - t0)
        ## The replayed draws themselves (bit-equal to the stored targets, checked above), so
        ## the driver gets exactly the objects regeneration hands it.
        return [drawn[int(i)] for i in indices], stats

    @staticmethod
    def _Replay(rng, draw, wanted, total, want_after=None):
        """Draw `wanted` positions from `rng` (which stands at the stream's start) and leave it
        `total` draws in. Jumps (PCG64 `advance`) when each of the first PROBE draws consumes
        the same number of 64-bit outputs; if the jump then does not end in `want_after` (a
        draw whose consumption varies later), replays every draw instead."""
        bg = rng.bit_generator
        s0 = bg.state
        step = None
        if type(bg).__name__ == "PCG64" and not s0.get("has_uint32"):
            steps = set()
            prev = bg.state
            for _ in range(min(16, total)):
                draw()
                cur = bg.state
                c = _AdvanceBetween(bg, prev, cur)
                if c is None:
                    break
                steps.add(c)
                prev = cur
            else:
                if len(steps) == 1:
                    step = steps.pop()
            bg.state = s0
        if step is not None:
            out = {}
            for i in sorted(wanted):
                bg.state = s0
                bg.advance(step * i)
                out[i] = draw()
            bg.state = s0
            bg.advance(step * total)
            if want_after is None or StateDigest(bg.state) == want_after:
                return out, True
            bg.state = s0
        out = {}
        for i in range(total):
            q = draw()
            if i in wanted:
                out[i] = q
        return out, False

    ## ------------------------------ grid hashes ------------------------------- ##

    def CheckGrid(self, args, stats, grid_hash):
        c = stats.get("cache")
        if not c:
            return
        label = GridLabel(args)
        if c["mode"] == "write":
            _WriteJson(os.path.join(self.dir(c["key"]), f"grid_{label}.json"),
                       dict(label=label, grid_hash=grid_hash, job=os.environ.get("SLURM_JOB_ID"),
                            commit=_StagedCommit()))
            return
        want = self.Tracked(c["key"]).get("grid_hashes", {}).get(label)
        c["grid_hash_checked"] = want is not None
        if want is not None and want != grid_hash:
            raise RuntimeError(f"target cache {c['key']}: grid_hash {grid_hash} for {label}, "
                               f"a building run recorded {want}")


def _AdvanceBetween(bg, a, b, limit=256):
    """How many 64-bit outputs lead from state `a` to `b` (None if more than `limit`)."""
    keep = bg.state
    try:
        for c in range(1, limit + 1):
            bg.state = a
            bg.advance(c)
            if bg.state == b:
                return c
        return None
    finally:
        bg.state = keep


def CacheFromArgs(args):
    root = getattr(args, "target_cache", None)
    if not root:
        return None
    return GridCache(root, args.target_cache_mode, args.target_cache_digests)


def CheckCachedGrid(args, stats, grid_hash):
    """Every driver, right after its grid_hash: record it (build) or check it (load)."""
    cache = CacheFromArgs(args)
    if cache is not None:
        cache.CheckGrid(args, stats, grid_hash)


## ----------------------------- collecting builds ---------------------------------- ##

TRACKED_FIELDS = ("doc", "n", "nq", "targets_sha256", "indices_sha256", "rng_after", "max_gap",
                  "drawn", "stats", "seconds", "commit", "job")


def CollectEntries(root, digests_path):
    """Merge the builds under `root` (entry.json + grid_*.json per key; DATA copied back from a
    cluster, json only) into the tracked digests. Refuses when a key's digests or a label's
    grid_hash disagree with what is already tracked. Returns (added, grids_added)."""
    try:
        with open(digests_path) as fh:
            tracked = json.load(fh)
    except FileNotFoundError:
        tracked = dict(version=CACHE_VERSION, entries={})
    entries = tracked["entries"]
    added = grids = 0
    for key in sorted(os.listdir(root)):
        d = os.path.join(root, key)
        path = os.path.join(d, "entry.json")
        if not os.path.isfile(path):
            continue
        with open(path) as fh:
            e = json.load(fh)
        if e.get("key") != key or Key(e["doc"]) != key:
            raise RuntimeError(f"{path}: its key does not match its directory / its inputs")
        new = {f: e[f] for f in TRACKED_FIELDS}
        old = entries.get(key)
        if old is None:
            entries[key] = dict(new, grid_hashes={})
            added += 1
        else:
            for f in ("targets_sha256", "indices_sha256", "rng_after", "n", "max_gap"):
                if old[f] != new[f]:
                    raise RuntimeError(f"{key}: {f} {new[f]} disagrees with the tracked {old[f]}")
        gh = entries[key].setdefault("grid_hashes", {})
        for name in sorted(os.listdir(d)):
            if not (name.startswith("grid_") and name.endswith(".json")):
                continue
            with open(os.path.join(d, name)) as fh:
                g = json.load(fh)
            if gh.get(g["label"], g["grid_hash"]) != g["grid_hash"]:
                raise RuntimeError(f"{key}: grid_hash {g['grid_hash']} for {g['label']} disagrees "
                                   f"with the tracked {gh[g['label']]}")
            if g["label"] not in gh:
                gh[g["label"]] = g["grid_hash"]
                grids += 1
    tracked["version"] = CACHE_VERSION
    _WriteJson(digests_path, tracked)
    return added, grids
