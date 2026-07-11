"""Generate a small synthetic eval dataset and ingest it.

Creates 6 images, each with a distinctive shape+color combo, plus a
queries.jsonl mapping known queries to their target image_ids (which we
collect via the API after ingestion).
"""
import asyncio
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw

SAMPLE_DIR = Path("/tmp/seg_eval_samples")
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = [
    # (filename, descriptor used in expected query, draw_fn)
    ("red_circle_on_blue.jpg",  "red circle",
     lambda d: d.ellipse([200, 150, 440, 350], fill=(220, 50, 50))),
    ("yellow_rectangle_on_gray.jpg", "yellow rectangle",
     lambda d: d.rectangle([120, 100, 520, 380], fill=(230, 210, 60))),
    ("green_triangle_on_white.jpg", "green triangle",
     lambda d: d.polygon([(320, 80), (120, 400), (520, 400)], fill=(40, 180, 60))),
    ("purple_star_on_black.jpg", "purple star",
     None),  # filled below
    ("orange_diamond_on_navy.jpg", "orange diamond",
     lambda d: d.polygon([(320, 80), (560, 240), (320, 400), (80, 240)],
                          fill=(255, 140, 30))),
    ("cyan_grid_on_white.jpg",  "cyan grid",
     None),
]

backgrounds = {
    "red_circle_on_blue.jpg":     (40, 90, 160),
    "yellow_rectangle_on_gray.jpg":(120, 120, 120),
    "green_triangle_on_white.jpg":(245, 245, 245),
    "purple_star_on_black.jpg":   (10, 10, 30),
    "orange_diamond_on_navy.jpg": (15, 30, 80),
    "cyan_grid_on_white.jpg":     (250, 250, 250),
}


def draw_star(draw):
    pts = []
    import math
    cx, cy, r1, r2 = 320, 240, 180, 80
    for i in range(10):
        angle = -math.pi / 2 + i * math.pi / 5
        r = r1 if i % 2 == 0 else r2
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(pts, fill=(160, 80, 200))


def draw_grid(draw):
    for i in range(60, 580, 60):
        draw.line([(i, 40), (i, 440)], fill=(30, 180, 200), width=4)
    for j in range(40, 460, 60):
        draw.line([(40, j), (600, j)], fill=(30, 180, 200), width=4)


def main():
    for fname, _, fn in SAMPLES:
        img = Image.new("RGB", (640, 480), backgrounds[fname])
        draw = ImageDraw.Draw(img)
        if fname == "purple_star_on_black.jpg":
            draw_star(draw)
        elif fname == "cyan_grid_on_white.jpg":
            draw_grid(draw)
        else:
            fn(draw)
        img.save(SAMPLE_DIR / fname, quality=92)
        print(f"  wrote {fname}")
    print(f"\nSamples in {SAMPLE_DIR}/")


if __name__ == "__main__":
    main()
