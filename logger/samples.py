#!/usr/bin/env python3
"""Save sample images from every logged camera at a few peak times into docs/samples/ (for drawing lane zones)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect, backfill, datetime as dt

TIMES = ["05/12/2026 07:00", "04/12/2026 18:30", "06/12/2026 21:00", "07/12/2026 07:00"]  # Sat AM, Fri PM, Sun PM, Mon AM
_req = collect.ROOT / "samples" / "request.txt"
_extra = [l.strip() for l in (_req.read_text().splitlines() if _req.exists() else []) if l.strip()[:2].isdigit() and "/" in l]
if _extra:  # request.txt can list extra times (DD/MM/YYYY HH:MM, SGT) to sample
    TIMES = _extra
out = collect.ROOT / "docs" / "samples"
out.mkdir(parents=True, exist_ok=True)
for t in (TIMES if len(sys.argv) == 1 or (len(sys.argv) > 1 and _extra) else []):
    at = dt.datetime.strptime(t, "%d/%m/%Y %H:%M").replace(tzinfo=collect.SGT)
    for cid, info in backfill.snapshot(at).items():
        r = collect.session.get(info["url"], timeout=30)
        if r.ok:
            (out / f"{cid}_{at:%Y%m%d_%H%M}.jpg").write_bytes(r.content)
            print("saved", cid, t)


def annotate() -> None:
    """Draw detections coloured by direction onto every sample (docs/samples/annotated/)."""
    from PIL import Image, ImageDraw
    import zones
    det = collect.Detector()
    colours = {zones.SG_JB: (255, 60, 60), zones.JB_SG: (40, 120, 255), zones.NONE: (180, 180, 180)}
    ann = out / "annotated"
    ann.mkdir(exist_ok=True)
    for f in sorted(out.glob("*.jpg")):
        if (ann / f.name).exists():  # already annotated
            continue
        cid = f.name.split("_")[0]
        try:
            dets, w, h = det.detect(f.read_bytes())
        except OSError as e:  # truncated download: drop it rather than stop the whole run
            print("skipping", f.name, e)
            f.unlink()
            continue
        im = Image.open(f).convert("RGB")
        d = ImageDraw.Draw(im)
        rule = zones.ZONES.get(cid, ("both",))
        if rule[0] == "line":
            (x1, y1), (x2, y2) = rule[1], rule[2]
            d.line([(x1 * w, y1 * h), (x2 * w, y2 * h)], fill=(255, 255, 0), width=4)
        elif rule[0] == "yline":
            d.line([(x * w, y * h) for x, y in rule[1]], fill=(255, 255, 0), width=4)
        elif rule[0] == "xsplit":
            d.line([(rule[1] * w, 0), (rule[1] * w, h)], fill=(255, 255, 0), width=4)
        elif rule[0] == "poly":
            d.polygon([(x * w, y * h) for x, y in rule[1]], outline=(255, 255, 0), width=4)
        elif rule[0] == "polys":
            for poly, _ in rule[1]:
                d.polygon([(x * w, y * h) for x, y in poly], outline=(255, 255, 0), width=4)
        tally = {k: 0 for k in colours}
        for cls, cx, cy, box in dets:
            k = zones.direction(cid, cx, cy)
            tally[k] += 1
            d.rectangle(box, outline=colours[k], width=3)
        d.rectangle([0, h - 60, w, h], fill=(0, 0, 0))
        d.text((10, h - 50), f"{f.stem}   RED SG->JB: {tally[zones.SG_JB]}   BLUE JB->SG: {tally[zones.JB_SG]}"
               f"   GREY unassigned: {tally[zones.NONE]}", fill=(255, 255, 255))
        im.resize((w // 2, h // 2)).save(ann / f.name, quality=80)
        print("annotated", f.name, tally)


if len(sys.argv) > 1 and sys.argv[1] == "annotate":
    annotate()
