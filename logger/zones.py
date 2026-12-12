"""
Direction zones per camera, in normalised image coordinates (0-1, origin top-left).

Each detected vehicle's box centre is assigned to SG->JB, JB->SG, or "unassigned".
Zones were drawn from peak-time samples (Fri 18:30 outbound jam, Sun 21:00 and
Mon 07:00 inbound) in docs/samples/. Check docs/samples/annotated/ after changes.

Rule types:
  ("line", (x1, y1), (x2, y2), neg_dir, pos_dir)
      Splits the image along a line by the sign of (x2-x1)*(y-y1) - (y2-y1)*(x-x1).
      Easiest to verify on the annotated images rather than by hand.
  ("yline", [(x, y), ...], above_dir, below_dir)
      A bent line (points sorted by x, extended past the ends); points above it
      on screen -> above_dir.
  ("xsplit", x, left_dir, right_dir)
  ("poly", [(x, y), ...], dir)  points inside -> dir, outside -> unassigned
  ("both",)                     cannot split this view
"""
from __future__ import annotations

SG_JB, JB_SG, NONE = "sg_to_jb", "jb_to_sg", "unassigned"
DIRECTIONS = (SG_JB, JB_SG, NONE)

ZONES = {
    # Causeway, camera looks north to Johor. Outbound lanes on the water side (upper-left),
    # inbound lanes beside the railway (lower-right).
    "2701": ("yline", [(0.45, 0.85), (0.70, 0.567), (0.95, 0.385)], SG_JB, JB_SG),
    # View from the checkpoint towards BKE: left road goes to BKE (arrivals),
    # centre/right roads and ramp go to the Causeway (departures).
    "2702": ("xsplit", 0.33, JB_SG, SG_JB),
    # BKE towards checkpoint: centre carriageway is the outbound approach queue.
    "2704": ("poly", [(0.36, 1.0), (0.38, 0.25), (0.50, 0.25), (1.0, 0.95), (1.0, 1.0)], SG_JB),
    # Second Link bridge + Tuas plaza: both directions mixed in this view (not split yet).
    "4703": ("both",),
    # AYE after Tuas West Rd: big left carriageway to Johor, upper-right carriageway to City.
    "4712": ("line", (0.37, 0.07), (1.0, 0.60), JB_SG, SG_JB),
    # Tuas checkpoint: curved road on the right goes to Johor; left road comes out to AYE.
    "4713": ("xsplit", 0.65, JB_SG, SG_JB),
}


def _inside(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def direction(camera_id: str, x: float, y: float) -> str:
    rule = ZONES.get(camera_id)
    if not rule or rule[0] == "both":
        return NONE
    kind = rule[0]
    if kind == "xsplit":
        return rule[2] if x < rule[1] else rule[3]
    if kind == "line":
        (x1, y1), (x2, y2) = rule[1], rule[2]
        side = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        return rule[3] if side < 0 else rule[4]
    if kind == "yline":
        pts = rule[1]
        for i in range(len(pts) - 1):
            (x1, y1), (x2, y2) = pts[i], pts[i + 1]
            if x <= x2 or i == len(pts) - 2:
                ly = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
                return rule[2] if y < ly else rule[3]
    if kind == "poly":
        return rule[2] if _inside(x, y, rule[1]) else NONE
    return NONE


def splits(camera_id: str) -> bool:
    rule = ZONES.get(camera_id)
    return bool(rule) and rule[0] != "both"
