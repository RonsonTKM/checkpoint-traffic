"""
Queue lanes per camera and direction: the road area where a queue for that direction builds up
(normalised x, y polygons; 0,0 = top-left). Used by the jammed-lane check (logger/jam_check.py).

Only lanes BEFORE that direction's immigration are listed, because a busy road after immigration means
traffic is flowing out, not queuing. Drawn on 13/12/2026 daytime frames.
"""
SG_JB, JB_SG = "sg_to_jb", "jb_to_sg"

LANES = {
    # Causeway (camera at Woodlands looking towards Johor)
    "2701": {
        JB_SG: [(0.45, 0.85), (0.70, 0.567), (0.95, 0.385), (0.95, 0.425), (0.70, 0.627), (0.45, 0.94)],   # railway side
        SG_JB: [(0.45, 0.70), (0.55, 0.60), (0.70, 0.47), (0.85, 0.36), (0.95, 0.30),
                (0.95, 0.385), (0.70, 0.567), (0.45, 0.85)],                                               # water side
    },
    # Woodlands Checkpoint approach: roads towards the Causeway (right of the BKE split)
    "2702": {SG_JB: [(0.36, 1.0), (0.42, 0.55), (0.60, 0.40), (0.98, 0.95), (0.98, 1.0)]},
    # BKE Woodlands Flyover, lanes towards the checkpoint
    "2704": {SG_JB: [(0.36, 1.0), (0.38, 0.25), (0.50, 0.25), (1.0, 0.95), (1.0, 1.0)]},
    # Second Link: curved ramp = to JB; arrival plaza = to SG (bridge lanes are contraflowed, left out)
    "4703": {
        SG_JB: [(0.12, 0.86), (0.12, 0.72), (0.38, 0.58), (0.46, 0.45), (0.62, 0.45), (0.66, 0.60), (0.55, 0.86)],
        JB_SG: [(0.64, 0.24), (1.0, 0.24), (1.0, 0.80), (0.78, 0.80), (0.68, 0.45)],
    },
    # Tuas Checkpoint: departure queue towards Johor (right side)
    "4713": {SG_JB: [(0.65, 0.45), (0.72, 0.25), (0.80, 0.15), (0.88, 0.15), (0.86, 0.30), (0.97, 0.55),
                     (0.97, 0.66), (0.85, 0.66), (0.70, 0.56)]},
    # AYE after Tuas West Rd: near road towards the checkpoint
    "4712": {SG_JB: [(0.17, 0.08), (0.30, 0.08), (0.62, 0.38), (1.0, 0.72), (1.0, 1.0), (0.19, 1.0)]},
}

# Cameras from the border outward, per direction: if the outer ones are jammed, the queue reaches back that far.
CHAINS = {
    ("woodlands", SG_JB): [("2701", "the Causeway"), ("2702", "the checkpoint approach"), ("2704", "the BKE flyover")],
    ("woodlands", JB_SG): [("2701", "the Causeway")],
    ("tuas", SG_JB): [("4703", "the Second Link ramp"), ("4713", "Tuas Checkpoint"), ("4712", "the AYE")],
    ("tuas", JB_SG): [("4703", "the Tuas arrival plaza")],
}
