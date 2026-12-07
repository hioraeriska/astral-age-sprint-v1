# SCHEDULE — ASTRAL AGE, 60s vertical pilot, 1080x1920 @24fps, 8 scenes x 7.5s:
# 1 ASTRAL AGE (0.0-7.5s) ringed planet + traveller on chrome ridge
# 2 NEBULA SEA (7.5-15s) traveller on floating shard, aurora ribbons
# 3 CHROME PYRAMID (15-22.5s) giant chrome pyramid, stairs of light
# 4 SIGIL GATE (22.5-30s) glowing ring sigil, traveller raises staff
# 5 STAR WHALE (30-37.5s) luminous whale glides, traveller watches
# 6 CRYSTAL FOREST (37.5-45s) glowing crystals, traveller walks
# 7 TWIN MOONS (45-52.5s) two moons, constellation dragon, chrome plain
# 8 THE STAR REMEMBERS (52.5-60s) finale close-up, traveller faces portal
# Audio: GLM-designed pads Fmaj7 Gadd9 Am7 Cmaj9 (15s each), sparkle melody,
# 60% saw / 40% triangle, attack 1.5s, release 3.5s, +-12 cents, peak -6 dBFS.
# Deterministic: fixed seed 20261207 everywhere. Run: python3 generate_video.py
# Writes video.mp4 (H.264 + AAC, 60.0s, 1080x1920) and prints its path.
"""ASTRAL AGE — procedural generator for the 60-second vertical pilot.

Everything is drawn from scratch with numpy + PIL: nebula skies, chrome
geometry, glowing sigils, one consistent hooded traveller, and a synth-pad
soundtrack. No borrowed footage, art, music or images. Frames are piped
raw to ffmpeg; audio is synthesised with numpy and muxed in the same pass.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 20261207
W, H = 1080, 1920
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)
SCENE_LEN = 7.5
NSCENES = 8
PAD = 20  # overscan for slow camera drift
BW, BH = W + 2 * PAD, H + 2 * PAD

TITLE_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SUB_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"

GOLD = (255, 209, 102)
AMBER = (255, 176, 32)
CYAN = (55, 224, 255)
TEAL = (25, 227, 214)
MAGENTA = (255, 47, 136)
PINK = (255, 122, 217)
VIOLET = (42, 10, 74)
INDIGO = (27, 16, 53)
SILVER = (200, 208, 220)
WHITE = (255, 255, 255)


def hx(rgb):
    return "#%02x%02x%02x" % rgb


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def vgrad(w, h, top, bottom):
    """Vertical gradient as a PIL image."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top_a = np.array(top, dtype=np.float32)[None, None, :]
    bot_a = np.array(bottom, dtype=np.float32)[None, None, :]
    arr = (top_a * (1.0 - t) + bot_a * t).astype(np.uint8)
    arr = np.repeat(arr, w, axis=1)
    return Image.fromarray(arr, "RGB")


def nebula(w, h, blobs, rng, base_brightness=1.0):
    """Soft coloured gas clouds: sum of radial gaussians at half resolution."""
    hw, hh = w // 2, h // 2
    yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
    xx /= hw
    yy /= hh
    acc = np.zeros((hh, hw, 3), dtype=np.float32)
    for (cx, cy, r, color, amp) in blobs:
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
        g = np.exp(-d2 * 4.0) * amp
        acc += g[:, :, None] * np.array(color, dtype=np.float32)[None, None, :]
    acc = np.clip(acc * base_brightness, 0, 255).astype(np.uint8)
    img = Image.fromarray(acc, "RGB").resize((w, h), Image.LANCZOS)
    return img


def radial_sphere(size, light, dark, highlight=(255, 255, 255)):
    """A shaded sphere with a soft highlight, RGBA."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cx, cy = s * 0.5, s * 0.5
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (s * 0.5)
    inside = (r <= 1.0).astype(np.float32)
    shade = np.clip(1.0 - r * 0.75, 0, 1)
    hx_, hy_ = s * 0.32, s * 0.30
    hr = np.sqrt((xx - hx_) ** 2 + (yy - hy_) ** 2) / (s * 0.28)
    hi = np.clip(1.0 - hr, 0, 1) ** 2 * 0.55
    light_a = np.array(light, dtype=np.float32)
    dark_a = np.array(dark, dtype=np.float32)
    hi_a = np.array(highlight, dtype=np.float32)
    rgb = dark_a[None, None, :] + (light_a - dark_a)[None, None, :] * shade[:, :, None]
    rgb = rgb * (1 - hi[:, :, None]) + hi_a[None, None, :] * hi[:, :, None]
    alpha = (inside * 255).astype(np.uint8)
    out = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha])
    return Image.fromarray(out, "RGBA")


def glow_sprite(size, color, core=0.55):
    """Radial glow disc, RGBA, fading to transparent."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    r = np.sqrt((xx - s / 2) ** 2 + (yy - s / 2) ** 2) / (s / 2)
    a = np.clip(1.0 - r, 0, 1) ** 2
    a = np.where(r < core, 1.0, a)
    rgb = np.array(color, dtype=np.float32)
    out = np.zeros((s, s, 4), dtype=np.uint8)
    out[:, :, 0:3] = rgb.astype(np.uint8)
    out[:, :, 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def draw_stars(draw, rng, w, h, n, bright=1.0, y0=0, y1=None):
    """Deterministic starfield: dots plus a few 4-point sparkles."""
    y1 = h if y1 is None else y1
    for _ in range(n):
        x = float(rng.uniform(0, w))
        y = float(rng.uniform(y0, y1))
        b = float(rng.uniform(0.35, 1.0)) * bright
        r = float(rng.uniform(0.8, 2.2))
        c = (int(255 * b), int(250 * b), int(255 * b))
        if rng.random() < 0.12:
            c = (int(255 * b), int(215 * b), int(140 * b))
        elif rng.random() < 0.12:
            c = (int(170 * b), int(220 * b), int(255 * b))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
        if r > 1.9:
            draw.line([x - r * 3, y, x + r * 3, y], fill=c, width=1)
            draw.line([x, y - r * 3, x, y + r * 3], fill=c, width=1)


def text_layer(w, h, text, font_path, size, color, glow_color, tracking=6):
    """Title on its own RGBA layer, letterspaced, with a soft glow."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = ImageFont.truetype(font_path, size)
    widths = [d.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = (w - total) / 2
    y = 0
    for ch, cw in zip(text, widths):
        d.text((x, y), ch, font=font, fill=glow_color + (255,))
        x += cw + tracking
    glow = layer.filter(ImageFilter.GaussianBlur(9))
    d = ImageDraw.Draw(layer)
    x = (w - total) / 2
    for ch, cw in zip(text, widths):
        d.text((x, y), ch, font=font, fill=color + (255,))
        x += cw + tracking
    out = Image.alpha_composite(glow, layer)
    return out


def paste_faded(base, layer, fade):
    """Paste an RGBA layer onto an RGB base with a global alpha factor."""
    if fade <= 0.0:
        return base
    if fade < 1.0:
        a = layer.split()[3].point(lambda v: int(v * fade))
        layer = layer.copy()
        layer.putalpha(a)
    base.paste(layer, (0, 0), layer)
    return base


def draw_traveller(d, cx, base_y, h, facing="front", staff_side="right",
                   bob=0.0, rim=(255, 209, 102)):
    """The hooded traveller: indigo robe, gold trim, amber eyes, crescent staff.

    cx: centre x of the figure. base_y: ground y (robe hem). h: total height.
    """
    top = base_y - h + bob
    robe_w_top = h * 0.16
    robe_w_bot = h * 0.21
    shoulder_y = top + h * 0.16
    hood_r = h * 0.095
    head_cx = cx
    head_cy = top + h * 0.075
    # staff (behind robe, drawn first)
    sx = cx + (h * 0.20 if staff_side == "right" else -h * 0.20)
    staff_top = top - h * 0.16 + bob
    d.line([sx, staff_top + h * 0.10, sx, base_y - h * 0.02], fill=(58, 40, 90), width=max(3, int(h * 0.012)))
    # crescent moon on staff top
    cr = h * 0.045
    d.ellipse([sx - cr, staff_top, sx + cr, staff_top + 2 * cr], fill=GOLD)
    d.ellipse([sx - cr * 0.55, staff_top + cr * 0.15, sx + cr * 1.15, staff_top + cr * 1.75],
              fill=(27, 16, 53))
    d.ellipse([sx - cr * 0.55, staff_top + cr * 0.55, sx + cr * 0.45, staff_top + cr * 1.55],
              fill=AMBER)
    # robe
    robe = [(cx - robe_w_top, shoulder_y), (cx + robe_w_top, shoulder_y),
            (cx + robe_w_bot, base_y), (cx - robe_w_bot, base_y)]
    d.polygon(robe, fill=INDIGO)
    # rim light on one side
    d.line([cx + robe_w_top, shoulder_y, cx + robe_w_bot, base_y], fill=rim, width=max(2, int(h * 0.008)))
    # gold hem trim
    d.line([cx - robe_w_bot, base_y - h * 0.012, cx + robe_w_bot, base_y - h * 0.012],
           fill=GOLD, width=max(2, int(h * 0.010)))
    # hood: peaked hood over a dark face
    d.polygon([(cx - hood_r * 1.25, head_cy + hood_r * 0.4),
               (cx - hood_r * 0.95, head_cy - hood_r * 1.35),
               (cx + hood_r * 0.15, head_cy - hood_r * 1.75),
               (cx + hood_r * 1.05, head_cy - hood_r * 0.9),
               (cx + hood_r * 1.2, head_cy + hood_r * 0.5)],
              fill=(34, 20, 66))
    d.ellipse([cx - hood_r * 0.82, head_cy - hood_r * 0.82,
               cx + hood_r * 0.82, head_cy + hood_r * 0.82], fill=(8, 4, 18))
    if facing == "front":
        er = max(2.0, h * 0.008)
        d.ellipse([cx - hood_r * 0.38 - er, head_cy - er, cx - hood_r * 0.38 + er, head_cy + er], fill=AMBER)
        d.ellipse([cx + hood_r * 0.38 - er, head_cy - er, cx + hood_r * 0.38 + er, head_cy + er], fill=AMBER)
        # chest sigil: gold circle + triangle
        sy = shoulder_y + h * 0.10
        sr = h * 0.028
        d.ellipse([cx - sr, sy - sr, cx + sr, sy + sr], outline=GOLD, width=max(2, int(h * 0.006)))
        d.polygon([(cx, sy - sr * 0.6), (cx - sr * 0.55, sy + sr * 0.5),
                   (cx + sr * 0.55, sy + sr * 0.5)], outline=GOLD)


def scene_bg(idx, rng):
    """Build one scene's static background at overscan size. Returns PIL RGB."""
    w, h = BW, BH
    if idx == 0:  # ASTRAL AGE — ringed planet + chrome ridge
        bg = vgrad(w, h, (26, 6, 58), (58, 10, 74))
        nb = nebula(w, int(h * 0.62), [(0.2, 0.3, 0.45, (120, 30, 160), 0.9),
                                        (0.8, 0.2, 0.4, (200, 40, 120), 0.8),
                                        (0.55, 0.55, 0.5, (40, 90, 180), 0.7)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, int(h * 0.7), 650)
        planet = radial_sphere(560, (190, 140, 255), (60, 20, 120))
        bg.paste(planet, (w // 2 - 280, 130), planet)
        ring = Image.new("RGBA", (900, 300), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ring)
        rd.ellipse([20, 90, 880, 210], outline=(255, 209, 102, 230), width=10)
        rd.ellipse([60, 110, 840, 190], outline=(55, 224, 255, 160), width=5)
        ring = ring.rotate(-14, resample=Image.BICUBIC, expand=True)
        bg.paste(ring, (w // 2 - 480, 300), ring)
        # chrome ridge
        d.polygon([(0, h), (0, int(h * 0.82)), (w * 0.42, int(h * 0.74)),
                   (w * 0.62, int(h * 0.78)), (w, int(h * 0.84)), (w, h)], fill=(16, 10, 34))
        d.line([(0, int(h * 0.82)), (w * 0.42, int(h * 0.74))], fill=GOLD, width=4)
        d.line([(w * 0.42, int(h * 0.74)), (w * 0.62, int(h * 0.78))], fill=(140, 200, 255), width=3)
        for gx in (0.12, 0.3, 0.55, 0.78, 0.92):
            x0 = int(w * gx)
            d.line([(x0, int(h * 0.86)), (x0 + 26, h)], fill=(70, 60, 120), width=2)
        return bg
    if idx == 1:  # NEBULA SEA — aurora ribbons over a cloud sea
        bg = vgrad(w, h, (10, 8, 52), (60, 16, 96))
        nb = nebula(w, h, [(0.25, 0.3, 0.55, (20, 180, 170), 1.0),
                            (0.75, 0.45, 0.6, (220, 40, 140), 1.0),
                            (0.5, 0.8, 0.55, (90, 40, 190), 0.9)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, h, 800)
        # aurora ribbons
        for k, (base_y, col, amp) in enumerate([(int(h * 0.30), TEAL, 46),
                                                (int(h * 0.38), MAGENTA, 60),
                                                (int(h * 0.46), CYAN, 38)]):
            pts = []
            for x in range(0, w + 20, 20):
                y = base_y + int(amp * math.sin(x / 260.0 + k * 1.7))
                pts.append((x, y))
            d.line(pts, fill=col, width=14)
        # floating chrome shard
        d.polygon([(w * 0.30, int(h * 0.78)), (w * 0.72, int(h * 0.78)),
                   (w * 0.60, int(h * 0.88)), (w * 0.40, int(h * 0.88))], fill=(24, 16, 52))
        d.line([(w * 0.30, int(h * 0.78)), (w * 0.72, int(h * 0.78))], fill=SILVER, width=5)
        d.line([(w * 0.40, int(h * 0.88)), (w * 0.60, int(h * 0.88))], fill=GOLD, width=3)
        return bg
    if idx == 2:  # CHROME PYRAMID — giant faceted pyramid, stairs of light
        bg = vgrad(w, h, (20, 8, 64), (74, 18, 92))
        nb = nebula(w, int(h * 0.55), [(0.7, 0.25, 0.5, (150, 40, 170), 0.8),
                                        (0.2, 0.4, 0.45, (40, 100, 190), 0.7)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, int(h * 0.6), 600)
        # pyramid facets
        apex = (w // 2, int(h * 0.16))
        d.polygon([apex, (w * 0.14, int(h * 0.74)), (w * 0.50, int(h * 0.74))], fill=(214, 222, 235))
        d.polygon([apex, (w * 0.50, int(h * 0.74)), (w * 0.88, int(h * 0.74))], fill=(128, 138, 158))
        d.polygon([apex, (w * 0.30, int(h * 0.74)), (w * 0.50, int(h * 0.74))], fill=(168, 178, 198))
        d.line([apex, (w * 0.14, int(h * 0.74))], fill=GOLD, width=5)
        d.line([apex, (w * 0.88, int(h * 0.74))], fill=GOLD, width=5)
        d.line([apex, (w * 0.50, int(h * 0.74))], fill=(255, 240, 200), width=3)
        for f in (0.25, 0.45, 0.65):
            y = int(h * (0.16 + 0.58 * f))
            x0 = int(w * (0.5 - 0.36 * f))
            x1 = int(w * (0.5 + 0.38 * f))
            d.line([(x0, y), (x1, y)], fill=(255, 255, 255), width=2)
        # stairs of light ascending to the apex
        for i in range(9):
            y = int(h * (0.74 - i * 0.055))
            x0 = int(w * (0.50 - 0.10 - i * 0.012))
            x1 = int(w * (0.50 + 0.10 + i * 0.012))
            d.line([(x0, y), (x1, y)], fill=GOLD, width=7)
        # ground
        d.polygon([(0, h), (0, int(h * 0.74)), (w, int(h * 0.74)), (w, h)], fill=(14, 8, 32))
        return bg
    if idx == 3:  # SIGIL GATE — giant glowing ring sigil
        bg = vgrad(w, h, (24, 8, 60), (66, 14, 88))
        nb = nebula(w, int(h * 0.6), [(0.3, 0.3, 0.5, (200, 50, 130), 0.8),
                                       (0.75, 0.5, 0.5, (40, 120, 200), 0.7)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, h, 700)
        cx, cy, r = w // 2, int(h * 0.34), 330
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=GOLD, width=9)
        d.ellipse([cx - r * 0.78, cy - r * 0.78, cx + r * 0.78, cy + r * 0.78], outline=CYAN, width=5)
        d.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], outline=(255, 240, 200), width=4)
        tri = [(cx, cy - r * 0.48), (cx - r * 0.42, cy + r * 0.30), (cx + r * 0.42, cy + r * 0.30)]
        d.polygon(tri, outline=GOLD, width=5)
        d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=WHITE)
        for k in range(12):
            a = k * math.pi / 6
            x0 = cx + int(math.cos(a) * r * 1.08)
            y0 = cy + int(math.sin(a) * r * 1.08)
            x1 = cx + int(math.cos(a) * r * 1.18)
            y1 = cy + int(math.sin(a) * r * 1.18)
            d.line([(x0, y0), (x1, y1)], fill=GOLD, width=4)
        # light beam down from the gate (soft, translucent)
        beam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bd.polygon([(cx - 45, cy + int(r * 0.7)), (cx + 45, cy + int(r * 0.7)),
                    (cx + 110, int(h * 0.86)), (cx - 110, int(h * 0.86))],
                   fill=(255, 220, 140, 70))
        bg.paste(Image.alpha_composite(bg.convert("RGBA"), beam).convert("RGB"), (0, 0))
        d = ImageDraw.Draw(bg)
        # ground
        d.polygon([(0, h), (0, int(h * 0.86)), (w, int(h * 0.86)), (w, h)], fill=(15, 9, 34))
        return bg
    if idx == 4:  # STAR WHALE — luminous whale across the sky
        bg = vgrad(w, h, (8, 10, 48), (52, 16, 92))
        nb = nebula(w, int(h * 0.7), [(0.2, 0.6, 0.55, (30, 120, 190), 0.9),
                                       (0.8, 0.25, 0.5, (210, 50, 150), 0.9)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, h, 850)
        # whale body: big smooth silhouette, upper half, fully in frame
        wx, wy = w // 2, int(h * 0.30)
        d.ellipse([wx - 400, wy - 140, wx + 400, wy + 140], fill=(38, 30, 92))
        # tail flukes (right end, inside the frame)
        d.polygon([(wx + 360, wy - 30), (wx + 540, wy - 200), (wx + 500, wy - 10)], fill=(38, 30, 92))
        d.polygon([(wx + 360, wy + 30), (wx + 540, wy + 190), (wx + 500, wy + 10)], fill=(38, 30, 92))
        # pectoral fin (below body, left of centre)
        d.polygon([(wx - 120, wy + 90), (wx - 260, wy + 250), (wx - 60, wy + 120)], fill=(38, 30, 92))
        # lighter belly
        d.ellipse([wx - 400, wy + 10, wx + 400, wy + 140], fill=(74, 60, 150))
        # glowing outline + belly stars
        d.ellipse([wx - 400, wy - 140, wx + 400, wy + 140], outline=CYAN, width=5)
        draw_stars(d, rng, wx + 400, wy + 140, 90)
        # eye (front-left) + smile line
        d.ellipse([wx - 320, wy - 70, wx - 292, wy - 42], fill=(255, 240, 200))
        d.arc([wx - 330, wy - 40, wx - 240, wy + 10], start=20, end=160, fill=(200, 230, 255), width=3)
        # stardust trail behind the tail (whale swims left, head at left)
        for i in range(26):
            tx = wx + 400 + i * 16
            ty = wy + int(60 * math.sin(i * 0.5)) + int(rng.uniform(-30, 30))
            rr = max(1.0, 4.0 - i * 0.12)
            d.ellipse([tx - rr, ty - rr, tx + rr, ty + rr], fill=(200, 230, 255))
        # cliff bottom-left
        d.polygon([(0, h), (0, int(h * 0.84)), (w * 0.34, int(h * 0.80)),
                   (w * 0.44, int(h * 0.88)), (w * 0.30, h)], fill=(12, 8, 30))
        return bg
    if idx == 5:  # CRYSTAL FOREST — glowing shards
        bg = vgrad(w, h, (16, 10, 56), (70, 20, 100))
        nb = nebula(w, int(h * 0.5), [(0.5, 0.25, 0.55, (140, 40, 180), 0.8),
                                       (0.15, 0.6, 0.4, (30, 170, 170), 0.7)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, int(h * 0.55), 550)
        crystals = [(0.08, 0.52, 150, (25, 227, 214)), (0.20, 0.66, 210, (180, 90, 255)),
                    (0.34, 0.44, 130, (255, 122, 217)), (0.52, 0.72, 230, (25, 227, 214)),
                    (0.68, 0.50, 160, (255, 209, 102)), (0.82, 0.68, 210, (180, 90, 255)),
                    (0.94, 0.46, 140, (55, 224, 255))]
        for (fx, fh, cw, col) in crystals:
            x = int(w * fx)
            top = int(h * (0.86 - fh))
            base = int(h * 0.86)
            d.polygon([(x - cw // 2, base), (x, top), (x + cw // 2, base)], fill=col)
            d.polygon([(x - cw // 2, base), (x, top), (x + cw // 6, base)], fill=(255, 255, 255))
            d.line([(x, top), (x, base)], fill=(255, 255, 255), width=3)
        d.polygon([(0, h), (0, int(h * 0.86)), (w, int(h * 0.86)), (w, h)], fill=(13, 8, 30))
        # light motes
        for _ in range(60):
            mx = float(rng.uniform(0, w))
            my = float(rng.uniform(int(h * 0.4), int(h * 0.85)))
            rr = float(rng.uniform(1.5, 4.0))
            d.ellipse([mx - rr, my - rr, mx + rr, my + rr], fill=(255, 240, 190))
        return bg
    if idx == 6:  # TWIN MOONS — two moons + constellation dragon
        bg = vgrad(w, h, (18, 8, 58), (64, 16, 94))
        nb = nebula(w, int(h * 0.55), [(0.25, 0.3, 0.5, (170, 50, 160), 0.8),
                                        (0.8, 0.5, 0.5, (50, 110, 200), 0.7)], rng)
        bg.paste(nb, (0, 0))
        d = ImageDraw.Draw(bg)
        draw_stars(d, rng, w, h, 750)
        moon1 = radial_sphere(330, (255, 214, 120), (150, 90, 20))
        bg.paste(moon1, (int(w * 0.15), 140), moon1)
        moon2 = radial_sphere(210, (200, 220, 255), (90, 110, 180))
        bg.paste(moon2, (int(w * 0.65), 250), moon2)
        # constellation dragon arcing across the sky
        pts = [(int(w * 0.08), int(h * 0.42)), (int(w * 0.22), int(h * 0.36)),
               (int(w * 0.36), int(h * 0.40)), (int(w * 0.50), int(h * 0.33)),
               (int(w * 0.64), int(h * 0.37)), (int(w * 0.78), int(h * 0.30)),
               (int(w * 0.92), int(h * 0.35))]
        d.line(pts, fill=(170, 220, 255), width=3)
        for (px, py) in pts:
            d.ellipse([px - 9, py - 9, px + 9, py + 9], outline=GOLD, width=3)
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=WHITE)
        # chrome plain with reflection lines + moon glow streaks
        d.polygon([(0, h), (0, int(h * 0.80)), (w, int(h * 0.80)), (w, h)], fill=(15, 9, 33))
        for i in range(7):
            y = int(h * (0.82 + i * 0.022))
            d.line([(0, y), (w, y)], fill=(90, 80, 140), width=2)
        for mx, col in [(int(w * 0.31), (255, 214, 120)), (int(w * 0.75), (170, 200, 255))]:
            d.line([(mx, int(h * 0.80)), (mx, h)], fill=col, width=10)
            d.line([(mx, int(h * 0.80)), (mx, h)], fill=(255, 255, 255), width=3)
        return bg
    # idx == 7: THE STAR REMEMBERS — finale portal
    bg = vgrad(w, h, (30, 8, 66), (70, 16, 96))
    nb = nebula(w, h, [(0.5, 0.35, 0.6, (220, 50, 140), 1.0),
                        (0.2, 0.7, 0.5, (40, 120, 200), 0.8),
                        (0.85, 0.65, 0.45, (150, 40, 180), 0.8)], rng)
    bg.paste(nb, (0, 0))
    d = ImageDraw.Draw(bg)
    draw_stars(d, rng, w, h, 800)
    cx, cy, r = w // 2, int(h * 0.37), 380
    # portal swirl inside the ring
    for k in range(5):
        rr = r * (0.15 + 0.16 * k)
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=(255, 120 + k * 20, 200 - k * 15), width=4)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=GOLD, width=12)
    d.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82], outline=CYAN, width=6)
    d.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=WHITE)
    # ground
    d.polygon([(0, h), (0, int(h * 0.88)), (w, int(h * 0.88)), (w, h)], fill=(14, 8, 32))
    return bg


SCENE_TITLES = ["ASTRAL AGE", "NEBULA SEA", "CHROME PYRAMID", "SIGIL GATE",
                "STAR WHALE", "CRYSTAL FOREST", "TWIN MOONS", "ASTRAL AGE"]
SCENE_SUBS = ["ONE MINUTE OF STAR MAGIC", "", "", "", "", "", "",
              "EPISODE ONE — THE FIRST LIGHT"]

# traveller placement per scene: (cx_frac, ground_y_frac, height, facing)
TRAVELLER = [(0.50, 0.78, 600, "front"),
             (0.51, 0.79, 300, "front"),
             (0.50, 0.745, 260, "front"),
             (0.50, 0.865, 420, "front"),
             (0.16, 0.845, 170, "front"),
             (0.47, 0.865, 330, "front"),
             (0.50, 0.805, 500, "front"),
             (0.50, 0.885, 620, "back")]


def render_frame(bg, scene_idx, t_in_scene, frame_no, rng_twinkle, title_layer, sub_layer):
    """Render one frame: drifted crop of the bg + animated elements + title."""
    # slow camera drift
    dx = int(PAD + 14 * math.sin(frame_no * 0.004 + scene_idx))
    dy = int(PAD + 10 * math.sin(frame_no * 0.0031 + scene_idx * 2.0))
    frame = bg.crop((dx, dy, dx + W, dy + H)).convert("RGB")
    d = ImageDraw.Draw(frame)
    # twinkling stars: a few dozen bright points that breathe
    for (sx, sy, base_r, phase, speed) in rng_twinkle:
        a = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(frame_no * speed + phase))
        r = base_r * (0.7 + 0.5 * a)
        c = (int(255 * a), int(245 * a), int(255 * a))
        d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=c)
    # staff orb glow pulse (scenes with the traveller)
    cx_f, gy_f, th, facing = TRAVELLER[scene_idx]
    cx = int(W * cx_f)
    gy = int(H * gy_f)
    bob = 4.0 * math.sin(frame_no * 0.11 + scene_idx)
    pulse = 0.75 + 0.25 * math.sin(frame_no * 0.09)
    staff_x = cx + (th * 0.20 if scene_idx != 7 else -th * 0.20)
    orb = glow_sprite(150, (255, 200, 90))
    orb = orb.resize((int(150 * pulse), int(150 * pulse)), Image.LANCZOS)
    ox = int(staff_x - orb.width / 2)
    oy = int(gy - th * 1.16 + bob - orb.height / 2)
    frame.paste(orb, (ox, oy), orb)
    # portal glow pulse in the finale
    if scene_idx == 7:
        pg = glow_sprite(560, (255, 120, 200))
        pg = pg.resize((int(560 * (0.9 + 0.1 * pulse)),) * 2, Image.LANCZOS)
        frame.paste(pg, (W // 2 - pg.width // 2, int(H * 0.37) - pg.height // 2), pg)
    draw_traveller(d, cx, gy, th, facing=facing,
                   staff_side="left" if scene_idx == 7 else "right", bob=bob)
    # title fade in/out (scene 1 and 8 titles hold longer)
    hold = 2.2 if scene_idx in (0, 7) else 1.0
    fade_in = min(1.0, t_in_scene / 0.8)
    fade_out = 1.0 if scene_idx in (0, 7) else max(0.0, min(1.0, (SCENE_LEN - t_in_scene - 0.6) / 0.8))
    fade = min(fade_in, fade_out)
    if title_layer is not None and fade > 0:
        layer = title_layer.copy()
        layer.putalpha(layer.split()[3].point(lambda v: int(v * fade)))
        frame.paste(layer, (0, 0), layer)
    if sub_layer is not None and fade > 0:
        layer = sub_layer.copy()
        layer.putalpha(layer.split()[3].point(lambda v: int(v * fade)))
        frame.paste(layer, (0, 0), layer)
    return frame


def synth_audio(path, seconds=DUR, sr=44100):
    """GLM-designed soundtrack: pads + sparkle melody + sub, peak -6 dBFS."""
    chords = [  # (name, [freqs Hz]) one chord per 15 s
        ("Fmaj7", [174.61, 220.00, 261.63, 329.63]),
        ("Gadd9", [196.00, 246.94, 293.66, 440.00]),
        ("Am7", [220.00, 261.63, 329.63, 392.00]),
        ("Cmaj9", [261.63, 329.63, 392.00, 493.88]),
    ]
    melody = [440.00, 659.25, 493.88, 880.00, 523.25, 659.25, 587.33, 783.99]
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    mix = np.zeros((2, n), dtype=np.float32)

    def wave(kind, freq, tt, phase=0.0):
        # band-limited-ish saw (10 harmonics, 1/k) or triangle (odd harmonics)
        out = np.zeros_like(tt)
        if kind == "saw":
            for k in range(1, 11):
                out += np.sin(2 * np.pi * freq * k * tt + phase) / k
            return out * 0.55
        for k in range(1, 12, 2):
            out += ((-1) ** ((k - 1) // 2)) * np.sin(2 * np.pi * freq * k * tt + phase) / (k * k)
        return out * 0.85

    seg = n // 4
    for ci, (name, freqs) in enumerate(chords):
        s0, s1 = ci * seg, (ci + 1) * seg if ci < 3 else n
        tt = t[s0:s1]
        local = np.arange(s1 - s0, dtype=np.float32) / sr
        # pad envelope: attack 1.5 s, release 3.5 s, sustain between
        # (capped at half the segment so short previews still work)
        env = np.ones_like(local)
        atk = min(int(1.5 * sr), len(local) // 2)
        rel = min(int(3.5 * sr), len(local) // 2)
        env[:atk] = np.linspace(0, 1, atk)
        env[-rel:] = np.linspace(1, 0, rel)
        # 1.2 s crossfade with the previous chord
        if ci > 0:
            xf = min(int(1.2 * sr), len(local) // 2)
            env[:xf] *= np.linspace(0, 1, xf)
        pad = np.zeros(s1 - s0, dtype=np.float32)
        for f in freqs:
            for det in (-12, 12):  # +-12 cents, two oscillators
                fd = f * (2 ** (det / 1200.0))
                pad += 0.30 * wave("saw", fd, local) + 0.20 * wave("tri", fd, local)
        pad *= env * 0.085
        # sub root (one octave below the chord root)
        pad += 0.05 * np.sin(2 * np.pi * (freqs[0] / 2.0) * local) * env
        # stereo width: left detune -12c, right +12c is baked in; add slight
        # channel decorrelation via a slow tremolo in opposite phase
        trem = 1.0 + 0.06 * np.sin(2 * np.pi * 0.07 * local)
        mix[0, s0:s1] += pad * trem
        mix[1, s0:s1] += pad * (2.0 - trem)
        # sparkle melody: one note per 1.875 s, sine with exp decay
        for mi, mf in enumerate(melody):
            ns = s0 + int(mi * 1.875 * sr)
            ne = min(ns + int(1.8 * sr), s1)
            if ns >= s1:
                break
            lt = np.arange(ne - ns, dtype=np.float32) / sr
            note = np.sin(2 * np.pi * mf * lt) * np.exp(-lt * 2.2) * 0.16
            pan = 0.65 if mi % 2 == 0 else 0.35
            mix[0, ns:ne] += note * pan
            mix[1, ns:ne] += note * (1.0 - pan)
    # master: peak -6 dBFS (0.501 linear)
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix *= (0.501 / peak)
    pcm = np.clip(mix, -1.0, 1.0)
    inter = np.empty((n * 2,), dtype=np.int16)
    inter[0::2] = (pcm[0] * 32767).astype(np.int16)
    inter[1::2] = (pcm[1] * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())
    return path


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else DUR
    nframes = int(seconds * FPS)
    rng = np.random.default_rng(SEED)
    # twinkle stars (shared across scenes, deterministic)
    twinkle = []
    for _ in range(70):
        twinkle.append((float(rng.uniform(60, W - 60)), float(rng.uniform(60, H - 60)),
                        float(rng.uniform(1.2, 2.6)), float(rng.uniform(0, 6.28)),
                        float(rng.uniform(0.05, 0.16))))
    # audio first (ffmpeg takes it as a second input)
    audio_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_audio.wav")
    synth_audio(audio_path, seconds=seconds)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-i", audio_path,
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-threads", "1",
           "-c:a", "aac", "-b:a", "160k",
           "-metadata", "creation_time=", "-movflags", "+faststart",
           "-t", str(seconds), out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fno in range(nframes):
            scene_idx = min(NSCENES - 1, int(fno / (FPS * SCENE_LEN)))
            t_in = (fno / FPS) - scene_idx * SCENE_LEN
            if fno == 0 or int((fno - 1) / (FPS * SCENE_LEN)) != scene_idx:
                bg = scene_bg(scene_idx, rng)
                title = SCENE_TITLES[scene_idx]
                tsize = 96 if scene_idx in (0, 7) else 72
                title_layer = text_layer(W, H, title, TITLE_FONT, tsize, GOLD, (255, 120, 60))
                # move the title layer to the top band
                tl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                tl.paste(title_layer, (0, 130))
                title_layer = tl
                sub = SCENE_SUBS[scene_idx]
                if sub:
                    sl = text_layer(W, H, sub, SUB_FONT, 34, (255, 240, 200), (255, 120, 60))
                    sll = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    sll.paste(sl, (0, 130 + tsize + 26))
                    sub_layer = sll
                else:
                    sub_layer = None
            frame = render_frame(bg, scene_idx, t_in, fno, twinkle, title_layer, sub_layer)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    os.remove(audio_path)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    print(out_path)


if __name__ == "__main__":
    main()
