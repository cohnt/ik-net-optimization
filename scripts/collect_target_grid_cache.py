"""Merge target-grid cache builds into the tracked digests (src/target_grid_cache.py).

    python scripts/collect_target_grid_cache.py DIR [--digests data/target_grid_digests.json]

DIR holds `<key>/entry.json` and `<key>/grid_*.json` (copied back from a cluster: json DATA
only, never the npz). Refuses on any disagreement with what is already tracked.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.target_grid_cache import CollectEntries, DEFAULT_DIGESTS   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--digests", default=DEFAULT_DIGESTS)
a = ap.parse_args()
added, grids = CollectEntries(a.root, a.digests)
print(f"{a.digests}: {added} new grid(s), {grids} new grid_hash label(s)")
