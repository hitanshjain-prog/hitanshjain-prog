"""Build portrait-data.js for the Living ASCII Portrait from a cut-out photo.

Usage:  python3 tools/build_portrait_data.py [photo.png] [out.js]

The photo must be a PNG with a transparent background (a cut-out). The engine
(wallpaper.js) animates the regions this script tags: hair, face, eyes, body.

Adapted from https://github.com/mishratanya2311/Living-ASCII-Portrait
"""
import sys, json, math, os
from PIL import Image, ImageFilter
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'source-photo.png')
OUT_JS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'portrait-data.js')

COLS, ROWS = 220, 92
W, H = 1024, 576
CW, CH = W / COLS, H / ROWS
R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_BODY = 1, 2, 3, 4, 7
RAMP = " .,:;-~=+*!?#%@08&$"

# --- placement of the photo on the 1024x576 canvas -------------------------
SCALE = 1.55
SRC_FACE = (540, 700)      # face centre in the photo (px)
DST_FACE = (660, 240)      # where it lands on the canvas

def to_canvas(x, y):
    return (DST_FACE[0] + (x - SRC_FACE[0]) * SCALE, DST_FACE[1] + (y - SRC_FACE[1]) * SCALE)

# --- regions, traced in photo coordinates ----------------------------------
FACE_SRC = [(492,630),(535,620),(585,636),(600,672),(612,690),(616,730),(600,752),
            (588,775),(566,800),(548,830),(520,830),(506,800),(488,772),(476,745),
            (462,735),(458,695),(472,684),(478,660)]
FACE_POLY = [to_canvas(*p) for p in FACE_SRC]
EYE_L_SRC = dict(cx=505, cy=678, rx=17, ry=7.5, tilt=-0.03)
EYE_R_SRC = dict(cx=563, cy=678, rx=17, ry=7.5, tilt=0.03)

def eye_canvas(e):
    cx, cy = to_canvas(e['cx'], e['cy'])
    return dict(cx=cx, cy=cy, rx=e['rx'] * SCALE, ry=e['ry'] * SCALE, tilt=e['tilt'])
EYE_L, EYE_R = eye_canvas(EYE_L_SRC), eye_canvas(EYE_R_SRC)

def point_in_poly(x, y, poly):
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]; xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside

def dist_to_poly_edges(x, y, poly):
    best = 1e9
    for i in range(len(poly)):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % len(poly)]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = 0 if l2 < 1e-9 else max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / l2))
        best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
    return best

def eye_local(x, y, e):
    dx, dy = x - e['cx'], y - e['cy']
    ct, st = math.cos(e['tilt']), math.sin(e['tilt'])
    u = (dx * ct + dy * st) / e['rx']
    v = (-dx * st + dy * ct) / e['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6))
    return None

# --- compose the photo onto the canvas -------------------------------------
src = Image.open(IMG_PATH).convert('RGBA')
sw, sh = src.size
scaled = src.resize((round(sw * SCALE), round(sh * SCALE)), Image.LANCZOS)
rgb = Image.new('RGB', (W, H), (0, 0, 0))
alpha = Image.new('L', (W, H), 0)
px0 = round(DST_FACE[0] - SRC_FACE[0] * SCALE)
py0 = round(DST_FACE[1] - SRC_FACE[1] * SCALE)
black = Image.new('RGBA', scaled.size, (0, 0, 0, 255)); black.alpha_composite(scaled)
rgb.paste(black.convert('RGB'), (px0, py0))
alpha.paste(scaled.split()[3], (px0, py0))
g8 = np.array(rgb.convert('L'), dtype=np.uint8)
# local contrast so eyes, brows, nose, mouth and fabric folds survive the ASCII ramp
g8 = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 5)).apply(g8)
blur = cv2.GaussianBlur(g8, (0, 0), 3.0)
g8 = cv2.addWeighted(g8, 1.7, blur, -0.7, 0)   # unsharp: crisper eyes, brows, lips
gray = g8.astype(float)
smooth = np.array(Image.fromarray(g8).filter(ImageFilter.GaussianBlur(1.2)), dtype=float)
amask = np.array(alpha, dtype=float) / 255.0

def block(a, r, c):
    return a[int(r * CH):max(int(r * CH) + 1, int((r + 1) * CH)), int(c * CW):max(int(c * CW) + 1, int((c + 1) * CW))]

cells, counts = [], {}
subject = np.zeros((ROWS, COLS), dtype=bool)
for r in range(ROWS):
    for c in range(COLS):
        subject[r, c] = block(amask, r, c).mean() > 0.5

for r in range(ROWS):
    cy = (r + 0.5) * CH
    for c in range(COLS):
        if not subject[r, c]:
            continue
        cx = (c + 0.5) * CW
        raw = 0.5 * block(smooth, r, c).mean() + 0.35 * block(gray, r, c).mean() + 0.15 * np.percentile(block(gray, r, c), 90)

        el, er = eye_local(cx, cy, EYE_L), eye_local(cx, cy, EYE_R)
        if el is not None:
            region, uv = R_EYE_L, el
        elif er is not None:
            region, uv = R_EYE_R, er
        elif point_in_poly(cx, cy, FACE_POLY):
            region, uv = R_FACE, None
        elif cy < to_canvas(0, 800)[1]:
            region, uv = R_HAIR, None
        else:
            region, uv = R_BODY, None

        if region == R_HAIR:
            # dark curls: lift contrast so the texture shows on black
            v = 165.0 * (min(255.0, max(raw, 0)) / 200.0) ** 0.7
            v = max(v, 34.0) if raw > 4 else v
            threshold = 14.0
        elif region in (R_EYE_L, R_EYE_R):
            v = min(255.0, max(0.0, (raw - 4.0) * 1.5 + 30))
            threshold = -1.0
        elif region == R_FACE:
            v = 255.0 * (min(255.0, max(0.0, raw)) / 255.0) ** 2.0 * 1.05
            threshold = 12.0
        else:
            v = 255.0 * (min(255.0, max(0.0, raw)) / 255.0) ** 1.4 * 0.9
            threshold = 12.0
        if v < threshold:
            continue

        hw = hs = hz = 0
        edge = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            hw = max(0.10, min(0.55, d_face / 160.0))      # curls: gentle sway only
            hz = 0
            hs = int(cx / 30) % 8
            oc = max(0, c - 2) if cx < DST_FACE[0] else min(COLS - 1, c + 2)
            edge = 1 if (not subject[r, oc]) and cy > 25 else 0

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))
        if region in (R_EYE_L, R_EYE_R):
            u_i, v_i = int(round(uv[0] * 100)), int(round(uv[1] * 100))
        else:
            u_i, v_i = edge, 0
        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_i, v_i])
        counts[region] = counts.get(region, 0) + 1

fc = (DST_FACE[0] / W, (DST_FACE[1] + 4) / H)
payload = {
    'cols': COLS, 'rows': ROWS, 'srcW': W, 'srcH': H, 'ramp': RAMP, 'faceCenter': list(fc),
    'eyes': {k: {'cx': e['cx'] / W, 'cy': e['cy'] / H, 'rx': e['rx'] / W, 'ry': e['ry'] / H}
             for k, e in (('left', EYE_L), ('right', EYE_R))},
    'cells': cells,
}
with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated by tools/build_portrait_data.py (220x92 grid)\nwindow.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')
print('cells', len(cells), counts, round(os.path.getsize(OUT_JS) / 1024, 1), 'KB')
