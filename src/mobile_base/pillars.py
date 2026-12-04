"""Family PILLAR on the mobile base: the fixed rule re-anchored to the openings a moving base uses.

PROPOSED, NOT YET DECIDED (Thomas decides D1-D3 before any run; docs/notes-mobile-base.md). Opt-in
only: nothing reaches these scenes unless `--scene mobile_pillars_rXXX` is named.

THE FIXED RULE (src/obstacles/pillars.py) puts each pillar on the segment from the robot's base
(the world origin) to the unit's BASE-FACING opening, its surface 0.05 m from that opening's centre.
On the KMR room (src/mobile_base/generate_scenes.py) the base drives outside the central table and
reaches the shelves through their OUTWARD openings (an inward opening is ~2 m from any base pose), so
the base-facing opening is the outward one, and the segment from "the base" to it becomes the
outward normal through it:

* for each unit in `MOBILE_SHELF_WELDS`, with t = (tx, ty) and local x axis u = (cos yaw, sin yaw),
  the outward sign is s = sign(u . t) and the outward opening centre is o = t + s * 0.15 * u;
* the pillar is a vertical cylinder of radius r, z 0 to 2 m, its axis on the ray from the room
  centre through o, at distance (0.05 + r) beyond o -- so its SURFACE is 0.05 m from o.

The same radii as the fixed ladder (`PILLAR_RADII`); the pillars notch into the table's edge (both
anchored: Drake generates no candidates between them, so it changes nothing) and, new on a mobile
base, stand in the platform's way at floor level.
"""

import numpy as np

from src.obstacles.pillars import GAP, PILLAR_RADII, SHELF_HALF_DEPTH, PillarSceneName
from src.shelf_regions import MOBILE_SHELF_WELDS

MOBILE_PILLAR_SCENES = tuple("mobile_" + PillarSceneName(r) for r in PILLAR_RADII)


def IsMobileScene(scene):
    """Every scene of the mobile base: `mobile` and its pillar rungs."""
    return scene == "mobile" or scene in MOBILE_PILLAR_SCENES


def MobilePillarRadius(scene):
    """The pillar radius of a mobile pillar scene (metres), None on plain `mobile`."""
    if scene in MOBILE_PILLAR_SCENES:
        return PILLAR_RADII[MOBILE_PILLAR_SCENES.index(scene)]
    return None


def MobilePillarCentres(r):
    """The four pillar axis points (x, y), in `MOBILE_SHELF_WELDS` order."""
    out = []
    for _, tx, ty, _tz, yaw_deg in MOBILE_SHELF_WELDS:
        t = np.array([tx, ty])
        u = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))])
        s = 1.0 if float(u @ t) > 0 else -1.0
        o = t + s * SHELF_HALF_DEPTH * u
        d = o / np.linalg.norm(o)
        out.append(o + (GAP + r) * d)
    return np.array(out)
