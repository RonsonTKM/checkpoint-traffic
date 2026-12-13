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
  ("polys", [(poly, dir), ...])  first polygon containing the point wins, else unassigned
  ("both",)                     cannot split this view
"""
from __future__ import annotations

SG_JB, JB_SG, NONE = "sg_to_jb", "jb_to_sg", "unassigned"
DIRECTIONS = (SG_JB, JB_SG, NONE)

ZONES = {
    # Causeway, camera looks north to Johor. Outbound lanes on the water side (upper-left),
    # inbound lanes beside the railway (lower-right). Confirmed against checkpoint.sg labels.
    "2701": ("yline", [(0.45, 0.85), (0.70, 0.567), (0.95, 0.385)], SG_JB, JB_SG),
    # View from the checkpoint towards BKE: left road goes to BKE (arrivals),
    # centre/right roads and ramp go to the Causeway (departures).
    "2702": ("xsplit", 0.33, JB_SG, SG_JB),
    # BKE towards checkpoint: centre carriageway is the outbound approach queue.
    "2704": ("poly", [(0.36, 1.0), (0.38, 0.25), (0.50, 0.25), (1.0, 0.95), (1.0, 1.0)], SG_JB),
    # Second Link at Tuas. Confirmed against checkpoint.sg labels (12/12/2026): the right-hand plaza
    # queue is arrivals into SG; the curved ramp (lower left) carries departures up onto the bridge.
    # The bridge itself is left unassigned: lanes there get contraflowed at peaks.
    "4703": ("polys", [
        ([(0.12, 0.86), (0.12, 0.72), (0.38, 0.58), (0.46, 0.45), (0.62, 0.45), (0.66, 0.60), (0.55, 0.86)], SG_JB),
        ([(0.64, 0.24), (1.0, 0.24), (1.0, 0.80), (0.78, 0.80), (0.68, 0.45)], JB_SG),
    ]),
    # AYE after Tuas West Rd: big left carriageway to Johor, upper-right carriageway to City.
    "4712": ("yline", [(0.20, 0.02), (0.3125, 0.12), (0.625, 0.389), (0.885, 0.63), (1.0, 0.73)], JB_SG, SG_JB),  # split on the median: far road=to city, near road=to Tuas checkpoint (re-checked 13/12/2026)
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
    if kind == "polys":
        for poly, d in rule[1]:
            if _inside(x, y, poly):
                return d
        return NONE
    return NONE


def splits(camera_id: str) -> bool:
    rule = ZONES.get(camera_id)
    return bool(rule) and rule[0] != "both"
