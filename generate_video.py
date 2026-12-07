#!/usr/bin/env python3
"""Astral Age Sprint — procedural 60s vertical video generator (re-build).

Re-build for provenance: same proven design (8 distinct scenes, one hooded
traveller, 80s New Age palette, gold serif titles, finale close-up), all code
written fresh in this session. Deterministic: fixed seed, no clock, no
network. Renders 1440 frames (540x960) + synthesised audio, muxes to
1080x1920 H.264/AAC video.mp4, then builds keyframes.jpg with the exact
ffmpeg commands from the kit RULES.txt.

Design (Rule 1 pattern): 8 DISTINCT scenes; the same hooded traveller
(indigo robe, gold trim, amber eyes, crescent staff, gold chest sigil) in
the first and last shot; gold serif scene titles; 80s palette
(violet/magenta/teal/chrome/gold); memorable finale close-up.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 20261207
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)          # 1440
NSCENES = 8
SCENE_FRAMES = NFRAMES // NSCENES  # 180 frames = 7.5 s per scene
FW, FH = 540, 960                 # internal render size (upscaled by ffmpeg)
CW, CH = 600, 1060                # scene canvas (a little larger: camera pan)
OUT_W, OUT_H = 1080, 1920
SR = 44100                        # audio sample rate

REPO = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = "/tmp/astral-frames"
STILLS_DIR = "/tmp/astral-stills"

# --- palette (80s New Age) ---
INDIGO = (27, 27, 77)
DEEP = (10, 10, 36)
VIOLET = (123, 47, 190)
MAGENTA = (255, 46, 136)
TEAL = (0, 229, 204)
CHROME = (192, 200, 216)
CHROME_HI = (232, 236, 244)
GOLD = (255, 209, 102)
AMBER = (255, 159, 28)
WHITE = (255, 255, 255)
ROBE = (42, 42, 110)
ROBE_DARK = (24, 24, 66)
ROBE_HI = (74, 74, 150)

SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"


def note_freq(semi_from_a4):
    """Equal-temperament frequency, A4 = 440 Hz."""
    return 440.0 * (2.0 ** (semi_from_a4 / 12.0))


# Chords (15 s each): note name -> semitones from A4. Values verified
# against equal temperament (F3 174.61, A3 220.00, C4 261.63, E4 329.63,
# G3 196.00, B3 246.94, D4 293.66, G4 392.00, D5 587.33).
CHORDS = [
    ("Fmaj7", [("F3", -16), ("A3", -12), ("C4", -9), ("E4", -5)]),
    ("Gadd9", [("G3", -14), ("B3", -10), ("D4", -7), ("A4", 0)]),
    ("Am7", [("A3", -12), ("C4", -9), ("E4", -5), ("G4", -2)]),
    ("Cmaj9", [("C4", -9), ("E4", -5), ("G4", -2), ("D5", 5)]),
]
# 8-note sparkle motif (semitones from A4): A5 C6 E6 D6 C6 A5 G5 E5.
MOTIF = [12, 15, 19, 17, 15, 12, 10, 7]
# Sub-bass roots, one per chord.
ROOTS = [-28, -26, -24, -21]  # F2, G2, A2, C3


def saw(phase):
    return 2.0 * (phase - np.floor(phase)) - 1.0


def tri(phase):
    return 2.0 * np.abs(2.0 * (phase - np.floor(phase + 0.5))) - 1.0


def make_audio(path):
    """Synthesise the 60 s pad + sparkle + sub-bass, peak -6 dBFS."""
    n = int(SR * DUR)
    t = np.arange(n, dtype=np.float64) / SR
    mix = np.zeros(n, dtype=np.float64)
    seg = int(SR * 15.0)
    for ci, (_name, notes) in enumerate(CHORDS):
        start = ci * seg
        end = min(n, start + seg + int(SR * 1.0))  # 1 s crossfade tail
        tt = t[start:end] - t[start]
        # Pad envelope: 1.5 s attack, 3.5 s release at chord end.
        env = np.ones_like(tt)
        atk = int(SR * 1.5)
        env[:atk] = np.linspace(0.0, 1.0, atk)
        rel = int(SR * 3.5)
        if len(tt) > rel:
            env[-rel:] = np.linspace(1.0, 0.0, rel)
        # 1 s crossfade in/out at the segment edges.
        cf = int(SR * 1.0)
        env[:cf] *= np.linspace(0.0, 1.0, cf)
        env[-cf:] *= np.linspace(1.0, 0.0, cf)
        chord = np.zeros_like(tt)
        for _nm, semi in notes:
            f0 = note_freq(semi)
            for det in (-12.0, 12.0):  # +/-12 cents detune
                f = f0 * (2.0 ** (det / 1200.0))
                ph = tt * f
                chord += 0.60 * saw(ph) + 0.40 * tri(ph)
        chord *= env * 0.055
        mix[start:end] += chord
        # Sub-bass root (sine, soft).
        rf = note_freq(ROOTS[ci])
        bass = 0.10 * np.sin(2.0 * np.pi * rf * tt) * env
        mix[start:end] += bass
        # Sparkle motif: 8 notes, 1.5 s apart, sine with fast decay.
        for k, semi in enumerate(MOTIF):
            ns = start + int(SR * (1.0 + k * 1.5))
            nd = int(SR * 1.4)
            if ns + nd > n:
                break
            nt = np.arange(nd, dtype=np.float64) / SR
            f = note_freq(semi)
            tone = np.sin(2.0 * np.pi * f * nt) * np.exp(-nt * 3.0)
            mix[ns:ns + nd] += 0.16 * tone
    peak = float(np.max(np.abs(mix)))
    mix *= (0.5 / peak)  # peak -6 dBFS
    mean_db = 20.0 * math.log10(float(np.mean(np.abs(mix))) + 1e-12)
    pcm = np.clip(mix, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        stereo = np.repeat(pcm16[:, None], 2, axis=1)
        w.writeframes(stereo.tobytes())
    return peak, mean_db


# ---------------------------------------------------------------- helpers
def vgrad(w, h, top, bottom):
    """Vertical gradient, numpy uint8 (h, w, 3)."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None, None]
    top_a = np.array(top, dtype=np.float64)[None, None, :]
    bot_a = np.array(bottom, dtype=np.float64)[None, None, :]
    img = top_a * (1.0 - t) + bot_a * t
    return np.repeat(img, w, axis=1).astype(np.uint8)


def blob_layer(w, h, rng, blobs, blur=70):
    """Soft nebula blobs: RGBA layer, ellipses blurred heavily."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (x, y, rx, ry, color, alpha) in blobs:
        d.ellipse([x - rx, y - ry, x + rx, y + ry],
                  fill=color + (alpha,))
    return layer.filter(ImageFilter.GaussianBlur(blur))


def glow_sprite(size, color):
    """Radial glow sprite (RGBA), white-hot centre fading to transparent."""
    s = max(8, size)
    yy, xx = np.mgrid[0:s, 0:s]
    cx = cy = (s - 1) / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (s / 2.0)
    a = np.clip(1.0 - r, 0.0, 1.0) ** 2.2
    arr = np.zeros((s, s, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def star_points(rng, w, h, n, ymin=0, ymax=None):
    ymax = h if ymax is None else ymax
    xs = rng.randint(0, w, size=n)
    ys = rng.randint(ymin, ymax, size=n)
    br = rng.uniform(0.35, 1.0, size=n)
    sz = rng.choice([1, 1, 2], size=n, p=[0.6, 0.3, 0.1])
    return list(zip(xs.tolist(), ys.tolist(), br.tolist(), sz.tolist()))


def draw_stars(draw, stars, color=(255, 255, 255)):
    for (x, y, b, s) in stars:
        v = int(255 * b)
        c = (v, v, min(255, v + 20))
        draw.ellipse([x - s, y - s, x + s, y + s], fill=c)


def draw_ground(draw, w, h, rng, base_y, jag=26, color=(8, 8, 28)):
    """Dark ridge silhouette along the bottom."""
    pts = [(0, h)]
    x = 0
    while x < w:
        pts.append((x, base_y + int(rng.randint(-jag, jag))))
        x += int(rng.randint(40, 90))
    pts.append((w, base_y + int(rng.randint(-jag, jag))))
    pts.append((w, h))
    draw.polygon(pts, fill=color)
    return pts


# ---------------------------------------------------------------- traveller
def draw_traveller(draw, cx, ground_y, h, pose="stand", rng=None):
    """Hooded traveller: indigo robe, gold trim, amber eyes, crescent staff.

    Canvas coords. Returns the staff-orb position (x, y) for the glow pulse.
    Poses: stand, raise (staff lifted), walk (robe kicked), back (from behind).
    """
    sw = 0.14 * h            # shoulder half-width
    hw = 0.24 * h            # hem half-width
    top_y = ground_y - h
    # Robe: tapered polygon, slightly asymmetric for walk.
    hem_l = cx - hw
    hem_r = cx + hw
    if pose == "walk":
        hem_l -= 0.06 * h
        hem_r += 0.02 * h
    robe = [(cx - sw, top_y + 0.10 * h), (cx + sw, top_y + 0.10 * h),
            (hem_r, ground_y), (hem_l, ground_y)]
    draw.polygon(robe, fill=ROBE)
    # Inner shading: a lighter centre panel.
    panel = [(cx - 0.55 * sw, top_y + 0.12 * h),
             (cx + 0.55 * sw, top_y + 0.12 * h),
             (cx + 0.55 * hw, ground_y - 2),
             (cx - 0.55 * hw, ground_y - 2)]
    draw.polygon(panel, fill=ROBE_HI)
    # Gold trim: hem line + centre seam.
    draw.line([(hem_l, ground_y - 4), (hem_r, ground_y - 4)],
              fill=GOLD, width=max(2, int(0.012 * h)))
    draw.line([(cx, top_y + 0.16 * h), (cx, ground_y - 6)],
              fill=GOLD, width=max(1, int(0.006 * h)))
    # Hood: rounded shape over the shoulders.
    hx, hy = cx, top_y + 0.10 * h
    hr = 0.16 * h
    draw.ellipse([hx - hr, hy - hr * 0.95, hx + hr, hy + hr * 0.75],
                 fill=ROBE_DARK)
    draw.polygon([(hx - hr, hy), (hx + hr, hy),
                  (hx + 0.55 * hr, top_y + 0.30 * h),
                  (hx - 0.55 * hr, top_y + 0.30 * h)], fill=ROBE_DARK)
    if pose != "back":
        # Face opening: dark, with two amber eyes.
        draw.ellipse([hx - 0.62 * hr, hy - 0.45 * hr,
                      hx + 0.62 * hr, hy + 0.45 * hr], fill=(5, 5, 18))
        er = max(2, int(0.022 * h))
        ey = hy - 0.05 * hr
        for ex in (hx - 0.28 * hr, hx + 0.28 * hr):
            draw.ellipse([ex - er, ey - er, ex + er, ey + er],
                         fill=AMBER)
            draw.ellipse([ex - er * 0.45, ey - er * 0.45,
                          ex + er * 0.45, ey + er * 0.45], fill=(255, 240, 200))
    # Chest sigil: small gold diamond.
    sx, sy = cx, top_y + 0.34 * h
    sr = max(3, int(0.035 * h))
    draw.polygon([(sx, sy - sr), (sx + sr, sy), (sx, sy + sr), (sx - sr, sy)],
                 fill=GOLD)
    # Staff: held to the traveller's right.
    if pose == "raise":
        bx, by = cx + 0.20 * h, ground_y - 0.55 * h
        tx, ty = cx + 0.52 * h, top_y - 0.28 * h
    elif pose == "back":
        bx, by = cx + 0.24 * h, ground_y
        tx, ty = cx + 0.30 * h, top_y - 0.10 * h
    else:
        bx, by = cx + 0.22 * h, ground_y
        tx, ty = cx + 0.26 * h, top_y - 0.14 * h
    draw.line([(bx, by), (tx, ty)], fill=(30, 22, 14),
              width=max(3, int(0.016 * h)))
    # Crescent at the staff top (gold arc, opening up-right).
    cr = 0.085 * h
    draw.arc([tx - cr, ty - cr, tx + cr, ty + cr],
             start=200, end=20, fill=GOLD, width=max(3, int(0.02 * h)))
    # Orb: bright amber-white disc at the crescent centre.
    orr = max(4, int(0.045 * h))
    draw.ellipse([tx - orr, ty - orr, tx + orr, ty + orr], fill=(255, 226, 160))
    draw.ellipse([tx - orr * 0.55, ty - orr * 0.55,
                  tx + orr * 0.55, ty + orr * 0.55], fill=(255, 248, 220))
    return (tx, ty)


def screen_blobs(base_img, layer):
    """Screen-blend a blurred-blob RGBA layer over a base RGB image."""
    from PIL import ImageChops
    black = Image.new("RGBA", base_img.size, (0, 0, 0, 255))
    blob_rgb = Image.alpha_composite(black, layer).convert("RGB")
    return ImageChops.screen(base_img.convert("RGB"), blob_rgb)


def fit_font(text, start_size, max_w):
    """Largest serif size (<= start_size) whose width fits max_w."""
    size = start_size
    while size > 24:
        f = ImageFont.truetype(SERIF, size)
        bbox = ImageDraw.Draw(Image.new("RGB", (8, 8))).textbbox((0, 0), text,
                                                                 font=f)
        if bbox[2] - bbox[0] <= max_w:
            return f
        size -= 2
    return ImageFont.truetype(SERIF, 24)


def make_title_layer(title, subtitle=None):
    """Pre-rendered title card (RGBA, frame size): gold serif on a dark
    pill, upper third, so it reads on any background (planet, portal)."""
    layer = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = fit_font(title, 46, 500)
    sub = fit_font(subtitle, 26, 460) if subtitle else None
    bbox = d.textbbox((0, 0), title, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if subtitle:
        bbox2 = d.textbbox((0, 0), subtitle, font=sub)
        tw2, th2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
    else:
        tw2, th2 = 0, 0
    pw = max(tw, tw2) + 44
    ph = th + (th2 + 10 if subtitle else 0) + 28
    px0, py0 = (FW - pw) // 2, 108
    d.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=14,
                        fill=(8, 6, 26, 120))
    d.text(((FW - tw) / 2, py0 + 12), title, font=font, fill=GOLD + (255,))
    if subtitle:
        d.text(((FW - tw2) / 2, py0 + 12 + th + 10), subtitle, font=sub,
               fill=GOLD + (255,))
    return layer


# ---------------------------------------------------------------- scenes
def base_canvas(rng, top, bottom, blobs, nstars=220):
    """Gradient + nebula blobs + static stars, as a PIL RGB image."""
    arr = vgrad(CW, CH, top, bottom)
    img = Image.fromarray(arr, "RGB")
    img = screen_blobs(img, blob_layer(CW, CH, rng, blobs, blur=70))
    d = ImageDraw.Draw(img)
    draw_stars(d, star_points(rng, CW, CH, nstars))
    return img


def build_scene(idx, rng):
    """Build one scene canvas (600x1060 RGB) + animation params.

    Returns dict: canvas, title, subtitle, orb (canvas xy or None),
    glow (color, size), sigil (xy or None), portal (xy or None),
    streaks (bool), pan (x0,y0,x1,y1), twinkle (list of x,y,phase,period).
    """
    tw = [(int(rng.randint(30, CW - 30)), int(rng.randint(40, 700)),
           float(rng.uniform(0, 6.28)), float(rng.uniform(1.5, 4.0)))
          for _ in range(18)]
    if idx == 0:  # THE ARRIVAL
        img = base_canvas(rng, (58, 20, 90), (16, 12, 58),
                          [(300, 760, 260, 90, VIOLET, 120),
                           (140, 700, 180, 70, MAGENTA, 90),
                           (460, 820, 200, 80, TEAL, 60)])
        d = ImageDraw.Draw(img)
        draw_ground(d, CW, CH, rng, 880)
        orb = draw_traveller(d, 300, 880, 380, "stand")
        return dict(canvas=img, title="THE ARRIVAL", subtitle=None,
                    orb=orb, glow=(AMBER, 190), sigil=None, portal=None,
                    streaks=False, pan=(0, 100, 60, 0), twinkle=tw)
    if idx == 1:  # THROUGH THE CRESCENT (POV framed by the staff)
        img = base_canvas(rng, (40, 10, 70), (10, 30, 70),
                          [(300, 420, 280, 200, MAGENTA, 120),
                           (120, 300, 180, 130, VIOLET, 100),
                           (480, 560, 220, 160, TEAL, 90),
                           (300, 900, 260, 120, (90, 30, 120), 90)])
        d = ImageDraw.Draw(img)
        # Foreground: the crescent staff head, large, lower-left.
        tx, ty = 170, 850
        d.line([(40, 1060), (tx, ty)], fill=(30, 22, 14), width=22)
        cr = 200
        d.arc([tx - cr, ty - cr, tx + cr, ty + cr],
              start=200, end=20, fill=GOLD, width=20)
        d.ellipse([tx - 38, ty - 38, tx + 38, ty + 38], fill=(255, 226, 160))
        d.ellipse([tx - 20, ty - 20, tx + 20, ty + 20], fill=(255, 248, 220))
        # A sliver of robe at the bottom edge, implying the holder.
        d.polygon([(0, 1060), (0, 990), (180, 1010), (260, 1060)],
                  fill=ROBE_DARK)
        return dict(canvas=img, title="THROUGH THE CRESCENT", subtitle=None,
                    orb=(tx, ty), glow=(AMBER, 260), sigil=None, portal=None,
                    streaks=False, pan=(60, 0, 0, 100), twinkle=tw)
    if idx == 2:  # CHROME GEOMETRY
        img = base_canvas(rng, (12, 20, 50), (8, 10, 30),
                          [(300, 300, 240, 150, (40, 60, 110), 90),
                           (480, 700, 180, 120, TEAL, 50)])
        d = ImageDraw.Draw(img)
        # Chrome monoliths: dark slabs with bright edges.
        for (x, wdt, top, bot) in [(70, 90, 260, 940), (250, 70, 420, 960),
                                   (430, 100, 200, 920)]:
            d.polygon([(x, bot), (x, top), (x + wdt, top - 30),
                       (x + wdt, bot)], fill=(52, 60, 96))
            d.line([(x + 8, top + 4), (x + 8, bot)], fill=(120, 132, 172),
                   width=3)
            d.line([(x + wdt, top - 30), (x + wdt, bot)],
                   fill=CHROME_HI, width=5)
            d.line([(x, top), (x + wdt, top - 30)], fill=CHROME, width=3)
        # Floating chrome rings.
        for (x, y, rx, ry) in [(300, 330, 150, 42), (180, 560, 90, 26)]:
            d.ellipse([x - rx, y - ry, x + rx, y + ry],
                      outline=CHROME_HI, width=5)
            d.arc([x - rx, y - ry, x + rx, y + ry], start=200, end=340,
                  fill=WHITE, width=3)
        draw_ground(d, CW, CH, rng, 920)
        orb = draw_traveller(d, 300, 920, 260, "stand")
        return dict(canvas=img, title="CHROME GEOMETRY", subtitle=None,
                    orb=orb, glow=(AMBER, 150), sigil=None, portal=None,
                    streaks=False, pan=(0, 0, 60, 100), twinkle=tw)
    if idx == 3:  # THE SIGIL WAKENS
        img = base_canvas(rng, (30, 16, 80), (12, 10, 44),
                          [(300, 520, 260, 200, VIOLET, 110),
                           (300, 520, 180, 140, GOLD, 45)])
        d = ImageDraw.Draw(img)
        # Sigil: concentric gold rings + tick marks behind the traveller.
        cx, cy = 300, 520
        for r, wdt in ((230, 5), (200, 3), (150, 3)):
            d.ellipse([cx - r, cy - r, cx + r, cy + r],
                      outline=GOLD, width=wdt)
        for k in range(24):
            a = k * math.pi / 12.0
            x1 = cx + 215 * math.cos(a)
            y1 = cy + 215 * math.sin(a)
            x2 = cx + 230 * math.cos(a)
            y2 = cy + 230 * math.sin(a)
            d.line([(x1, y1), (x2, y2)], fill=GOLD, width=3)
        d.polygon([(cx, cy - 120), (cx + 104, cy), (cx, cy + 120),
                   (cx - 104, cy)], outline=GOLD, width=3)
        draw_ground(d, CW, CH, rng, 880)
        orb = draw_traveller(d, 300, 880, 380, "raise")
        return dict(canvas=img, title="THE SIGIL WAKENS", subtitle=None,
                    orb=orb, glow=(GOLD, 230), sigil=(cx, cy), portal=None,
                    streaks=False, pan=(60, 100, 0, 0), twinkle=tw)
    if idx == 4:  # CRYSTAL FIELD
        img = base_canvas(rng, (24, 14, 70), (10, 28, 60),
                          [(300, 300, 260, 160, VIOLET, 100),
                           (120, 700, 180, 120, TEAL, 80),
                           (480, 750, 200, 120, MAGENTA, 60)])
        d = ImageDraw.Draw(img)
        # Crystals: spiky translucent polygons with bright edges.
        for (x, base, hgt, wdt, col) in [
                (90, 960, 260, 70, TEAL), (180, 960, 380, 90, (120, 80, 220)),
                (300, 960, 300, 80, TEAL), (420, 960, 420, 100, (150, 90, 230)),
                (510, 960, 240, 70, MAGENTA), (40, 960, 180, 60, (90, 200, 190))]:
            pts = [(x - wdt // 2, base), (x, base - hgt),
                   (x + wdt // 2, base),
                   (x + wdt // 4, base - int(hgt * 0.55))]
            d.polygon(pts, fill=col)
            d.line([(x - wdt // 2, base), (x, base - hgt)], fill=WHITE, width=2)
            d.line([(x, base - hgt), (x + wdt // 2, base)], fill=WHITE, width=2)
        draw_ground(d, CW, CH, rng, 940)
        orb = draw_traveller(d, 330, 940, 280, "walk")
        return dict(canvas=img, title="CRYSTAL FIELD", subtitle=None,
                    orb=orb, glow=(AMBER, 150), sigil=None, portal=None,
                    streaks=False, pan=(0, 100, 60, 0), twinkle=tw)
    if idx == 5:  # THE RINGED WORLD
        img = base_canvas(rng, (10, 10, 40), (16, 12, 50),
                          [(300, 380, 300, 220, (120, 80, 140), 90)])
        d = ImageDraw.Draw(img)
        # Ringed planet: banded disc + tilted rings, upper half.
        # Smaller disc so the rings stick out into the dark sky on both sides.
        # Back ring arc first (behind the disc).
        px, py, pr = 300, 300, 240
        d.arc([px - 340, py - 85, px + 340, py + 85], start=195, end=345,
              fill=(220, 190, 150), width=8)
        d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(196, 150, 110))
        for i, (band, col) in enumerate([
                (0.75, (226, 190, 150)), (0.45, (180, 130, 110)),
                (0.15, (232, 200, 160)), (-0.15, (170, 120, 120)),
                (-0.45, (210, 175, 140)), (-0.72, (150, 110, 130))]):
            y0 = py + band * pr
            hh = int(pr * 0.13)
            # Clip the band to the disc: half-width of the circle at y0.
            hw = int(math.sqrt(max(0.0, pr * pr - (y0 - py) ** 2)))
            d.ellipse([px - hw, y0 - hh, px + hw, y0 + hh], fill=col)
        d.ellipse([px - pr, py - pr, px + pr, py + pr], outline=(240, 210, 170),
                  width=3)
        # Front ring arc (in front of the disc's lower half).
        d.arc([px - 340, py - 85, px + 340, py + 85], start=15, end=165,
              fill=(240, 210, 170), width=12)
        d.arc([px - 380, py - 100, px + 380, py + 100], start=15, end=165,
              fill=(200, 170, 130), width=6)
        draw_ground(d, CW, CH, rng, 920)
        orb = draw_traveller(d, 300, 920, 180, "stand")
        return dict(canvas=img, title="THE RINGED WORLD", subtitle=None,
                    orb=orb, glow=(AMBER, 110), sigil=None, portal=None,
                    streaks=False, pan=(60, 0, 0, 100), twinkle=tw)
    if idx == 6:  # STARFALL
        img = base_canvas(rng, (36, 16, 84), (12, 10, 46),
                          [(300, 400, 280, 200, VIOLET, 110),
                           (150, 750, 200, 130, MAGENTA, 80),
                           (470, 250, 200, 130, TEAL, 60)])
        d = ImageDraw.Draw(img)
        draw_ground(d, CW, CH, rng, 900)
        orb = draw_traveller(d, 300, 900, 430, "walk")
        return dict(canvas=img, title="STARFALL", subtitle=None,
                    orb=orb, glow=(AMBER, 190), sigil=None, portal=None,
                    streaks=True, pan=(0, 0, 60, 100), twinkle=tw)
    # idx == 7: THE FIRST LIGHT (finale close-up, from behind, portal)
    img = base_canvas(rng, (14, 10, 44), (20, 14, 52),
                      [(380, 480, 200, 300, GOLD, 90),
                       (300, 300, 240, 160, VIOLET, 90)])
    d = ImageDraw.Draw(img)
    # Portal: tall bright ellipse + concentric glow rings + light rays.
    px, py = 380, 520
    for (rx, ry, col, wdt) in [(150, 330, (255, 220, 130), 6),
                               (185, 380, (220, 180, 90), 4)]:
        d.ellipse([px - rx, py - ry, px + rx, py + ry], outline=col, width=wdt)
    d.ellipse([px - 110, py - 300, px + 110, py + 300],
              fill=(255, 240, 200))
    d.ellipse([px - 70, py - 240, px + 70, py + 240], fill=(255, 252, 235))
    for k in range(12):
        a = -math.pi / 2 + (k - 5.5) * 0.16
        x2 = px + 320 * math.cos(a)
        y2 = py + 320 * math.sin(a)
        d.line([(px, py), (x2, y2)], fill=(255, 220, 140), width=2)
    draw_ground(d, CW, CH, rng, 980)
    orb = draw_traveller(d, 250, 980, 620, "back")
    return dict(canvas=img, title="THE FIRST LIGHT",
                subtitle="ASTRAL AGE \u00b7 EPISODE ONE",
                orb=orb, glow=(GOLD, 260), sigil=None, portal=(px, py),
                streaks=False, pan=(60, 100, 0, 0), twinkle=tw)


# ---------------------------------------------------------------- frames
def fade_alpha(lt):
    """Title fade: in over 0.8 s, out over the last 0.8 s of the scene."""
    a = min(lt / 0.8, 1.0, (7.5 - lt) / 0.8)
    return max(0.0, min(1.0, a))


def streak_params(scene_idx):
    """Falling-light streaks for the STARFALL scene (deterministic)."""
    r = np.random.RandomState(SEED + 700 + scene_idx)
    out = []
    for _ in range(26):
        out.append((float(r.uniform(0, FW)), float(r.uniform(-100, FH)),
                    float(r.uniform(120, 260)), float(r.uniform(60, 140)),
                    int(r.randint(2, 4))))
    return out


def render_frames(scenes, title_layers):
    """Render all 1440 frames to FRAMES_DIR as JPEGs."""
    os.makedirs(FRAMES_DIR, exist_ok=True)
    glow_cache = {}
    for f in range(NFRAMES):
        si = f // SCENE_FRAMES
        local = f % SCENE_FRAMES
        lt = local / FPS
        sc = scenes[si]
        u = local / (SCENE_FRAMES - 1)
        x0, y0, x1, y1 = sc["pan"]
        cx = int(round(x0 + (x1 - x0) * u))
        cy = int(round(y0 + (y1 - y0) * u))
        crop = sc["canvas"].crop((cx, cy, cx + FW, cy + FH))
        frame = crop.convert("RGBA")
        # Staff-orb glow pulse.
        pulse = 1.0 + 0.18 * math.sin(2.0 * math.pi * lt * 0.9 + si)
        gcol, gsize = sc["glow"]
        key = (gcol, gsize)
        if key not in glow_cache:
            glow_cache[key] = glow_sprite(gsize, gcol)
        spr = glow_cache[key].resize((int(gsize * pulse), int(gsize * pulse)),
                                     Image.LANCZOS)
        ox, oy = sc["orb"]
        frame.alpha_composite(spr, (int(ox - cx - spr.width // 2),
                                    int(oy - cy - spr.height // 2)))
        # Sigil pulse (scene 4) and portal pulse (scene 8).
        extra = sc["sigil"] or sc["portal"]
        if extra:
            ex, ey = extra
            esize = 340 if sc["sigil"] else 460
            ekey = (GOLD, esize)
            if ekey not in glow_cache:
                glow_cache[ekey] = glow_sprite(esize, GOLD)
            ep = 1.0 + 0.12 * math.sin(2.0 * math.pi * lt * 0.6 + 1.0)
            espr = glow_cache[ekey].resize((int(esize * ep), int(esize * ep)),
                                           Image.LANCZOS)
            frame.alpha_composite(espr, (int(ex - cx - espr.width // 2),
                                         int(ey - cy - espr.height // 2)))
        # Falling streaks (scene 7).
        if sc["streaks"]:
            d = ImageDraw.Draw(frame)
            for (sx, sy, spd, ln, wd) in streak_params(si):
                yy = (sy + spd * lt) % (FH + 200) - 100
                xx = sx - 0.35 * (yy - sy)
                d.line([(xx, yy), (xx - 25, yy + ln)], fill=(255, 220, 140, 90),
                       width=wd + 2)
                d.line([(xx, yy), (xx - 25, yy + ln)], fill=(255, 250, 230, 220),
                       width=wd)
        # Twinkling bright stars.
        d = ImageDraw.Draw(frame)
        for (tx, ty, ph, per) in sc["twinkle"]:
            sx, sy = tx - cx, ty - cy
            if 0 <= sx < FW and 0 <= sy < FH:
                rr = 1.0 + 1.6 * (0.5 + 0.5 * math.sin(2.0 * math.pi * lt / per + ph))
                r = int(round(rr))
                d.ellipse([sx - r, sy - r, sx + r, sy + r],
                          fill=(255, 244, 200, 230))
        # Title with fade.
        a = fade_alpha(lt)
        if a > 0.0:
            tl = title_layers[si]
            alpha = tl.split()[3].point(lambda v: int(v * a))
            tl2 = tl.copy()
            tl2.putalpha(alpha)
            frame.alpha_composite(tl2)
        frame.convert("RGB").save(
            os.path.join(FRAMES_DIR, "frame-%04d.jpg" % f), quality=92)
        if f % 180 == 0:
            print("frame %d / %d (scene %d)" % (f, NFRAMES, si + 1),
                  flush=True)


def run(cmd, **kw):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, **kw)
    if r.returncode != 0:
        raise SystemExit("command failed (%d): %s" % (r.returncode, cmd))
    return r


def mux_video():
    """Frames + audio -> 1080x1920 H.264/AAC video.mp4 (single-threaded)."""
    audio = "/tmp/astral-audio.wav"
    peak, mean_db = make_audio(audio)
    print("audio peak %.3f (target 0.500), mean %.1f dBFS" % (peak, mean_db),
          flush=True)
    out = os.path.join(REPO, "video.mp4")
    run(["ffmpeg", "-y", "-threads", "1",
         "-framerate", str(FPS), "-i",
         os.path.join(FRAMES_DIR, "frame-%04d.jpg"),
         "-i", audio,
         "-vf", "scale=%d:%d:flags=lanczos" % (OUT_W, OUT_H),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-preset", "medium", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k",
         "-shortest", "-movflags", "+faststart", out])
    return out


def make_keyframes():
    """Sheet with the EXACT ffmpeg commands from the kit RULES.txt."""
    import hashlib
    os.makedirs(STILLS_DIR, exist_ok=True)
    video = os.path.join(REPO, "video.mp4")
    out = os.path.join(REPO, "keyframes.jpg")
    script = (
        'set -e\n'
        'D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "%s")\n'
        'for i in 0 1 2 3 4 5 6 7; do\n'
        '  T=$(awk -v i=$i -v d="$D" \'BEGIN { printf "%%.3f", (i + 0.5) * d / 8 }\')\n'
        '  ffmpeg -v error -y -ss "$T" -i "%s" -frames:v 1 '
        '-vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" "%s/still-$i.png"\n'
        'done\n'
        'ffmpeg -v error -y -i "%s/still-%%d.png" '
        '-vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 "%s"\n'
    ) % (video, video, STILLS_DIR, STILLS_DIR, out)
    run(["bash", "-c", script])
    size = os.path.getsize(out)
    im = Image.open(out)
    print("keyframes.jpg: %dx%d, %d bytes" % (im.width, im.height, size),
          flush=True)
    if size > 1048576:
        print("over 1 MiB, re-tiling at -q:v 8", flush=True)
        run(["bash", "-c",
             'ffmpeg -v error -y -i "%s/still-%%d.png" '
             '-vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 8 "%s"'
             % (STILLS_DIR, out)])
        size = os.path.getsize(out)
        print("keyframes.jpg now %d bytes" % size, flush=True)
    return out


def main():
    rng = np.random.RandomState(SEED)
    scenes = [build_scene(i, rng) for i in range(NSCENES)]
    title_layers = [make_title_layer(s["title"], s["subtitle"])
                    for s in scenes]
    for i, s in enumerate(scenes):
        print("scene %d: %s (pan %s)" % (i + 1, s["title"], s["pan"]),
              flush=True)
    render_frames(scenes, title_layers)
    video = mux_video()
    kf = make_keyframes()
    import hashlib
    sha = hashlib.sha256(open(video, "rb").read()).hexdigest()
    print("video.mp4: %d bytes, sha256 %s" % (os.path.getsize(video), sha),
          flush=True)
    print("keyframes.jpg: %d bytes" % os.path.getsize(kf), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
