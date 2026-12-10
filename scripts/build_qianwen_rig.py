#!/usr/bin/env python3
"""
Build the complete schema:2 Live2D character pack for Miss Qwen (千问大小姐)
from pixel-locked Nano Banana 3 native RGBA source sheets.

Outputs:
  public/characters/qianwen/parts/*.png
  public/characters/qianwen/rig.json
  public/characters/qianwen/avatar.png
  assets-src/qianwen/verify_composite.png (4-panel visual QA sheet)
"""
import json
import math
import os
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

REPO = Path("/root/qianwen-live2d-studio")
SRC = REPO / "assets-src" / "qianwen"
OUT_DIR = REPO / "public" / "characters" / "qianwen"
PARTS_DIR = OUT_DIR / "parts"

W, H = 864, 1152
MID_X = 432


def load_rgba(name: str) -> np.ndarray:
    p = SRC / name
    im = Image.open(p).convert("RGBA")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    arr = np.array(im, dtype=np.uint8)
    # Strip invisible 1-2 alpha dust outside silhouette
    arr[arr[:, :, 3] <= 2] = 0
    return arr


def empty() -> np.ndarray:
    return np.zeros((H, W, 4), dtype=np.uint8)


def alpha_over(dst: np.ndarray, src: np.ndarray, opacity: float = 1.0) -> None:
    sa = (src[:, :, 3].astype(np.float32) / 255.0) * opacity
    da = dst[:, :, 3].astype(np.float32) / 255.0
    oa = sa + da * (1.0 - sa)
    mask = oa > 1e-5
    for c in range(3):
        num = src[:, :, c].astype(np.float32) * sa + dst[:, :, c].astype(np.float32) * da * (1.0 - sa)
        dst[:, :, c] = np.where(mask, np.clip(np.round(num / np.maximum(oa, 1e-5)), 0, 255), 0).astype(np.uint8)
    dst[:, :, 3] = np.clip(np.round(oa * 255.0), 0, 255).astype(np.uint8)


def mirror_x(layer: np.ndarray, axis_x: float = 432.0) -> np.ndarray:
    """Mirror a full-canvas RGBA layer horizontally around axis_x."""
    out = empty()
    # For x_dst, x_src = round(2 * axis_x - x_dst)
    xs = np.arange(W)
    src_xs = np.round(2.0 * axis_x - xs).astype(np.int32)
    valid = (src_xs >= 0) & (src_xs < W)
    out[:, xs[valid]] = layer[:, src_xs[valid]]
    return out


def crop_and_save(layer: np.ndarray, part_id: str, pad: int = 6):
    ys, xs = np.where(layer[:, :, 3] > 6)
    if len(xs) == 0:
        x0, y0, x1, y1 = MID_X - 2, 200, MID_X + 2, 204
    else:
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(W - 1, int(xs.max()) + pad)
        y1 = min(H - 1, int(ys.max()) + pad)
    cw = max(2, x1 - x0 + 1)
    ch = max(2, y1 - y0 + 1)
    cropped = layer[y0 : y0 + ch, x0 : x0 + cw]
    Image.fromarray(cropped, "RGBA").save(PARTS_DIR / f"{part_id}.png")
    return {"x": x0, "y": y0, "w": cw, "h": ch}


def split_face_and_body(s1: np.ndarray):
    """
    Surgically separate Sheet 1 into:
      - face_base: spotless earless/featureless oval head above chin line (nose highlight patched)
      - body_inner: extended neck (up to y=196) + upper bodice (down to y=445 behind skirt) + extended ankles/shoes
      - skirt_pleated: full waist-sash/bow + white cloud panel + blue pleated skirt + ruffled petticoat
      - neck_shadow: soft dynamic chin shadow clipped to body_inner
    """
    # 1. Trace exact jawline / chin bottom y for x in [370..494]
    # In s1, the jawline dark outline sits between y=185 and y=224.
    # Above y=224, outside neck x in [412..452], alpha drops to 0 right below jawline.
    # Inside neck x in [412..452], detect the dark jawline curve pixels!
    chin_y = np.full(W, 222.0, dtype=np.float32)
    # Piecewise exact chin contour measured from grid_s1_upper.png:
    # (372,184), (382,194), (394,205), (406,213), (418,218), (432,222.5), (446,218), (458,213), (470,205), (482,194), (492,184)
    pts = [
        (360, 175.0),
        (376, 189.0),
        (390, 202.0),
        (404, 212.0),
        (418, 218.5),
        (432, 222.8),
        (446, 218.5),
        (460, 212.0),
        (474, 202.0),
        (488, 189.0),
        (504, 175.0),
    ]
    pxs = [p[0] for p in pts]
    pys = [p[1] for p in pts]
    for x in range(W):
        chin_y[x] = float(np.interp(x, pxs, pys))

    # Refine chin_y inside the neck band x=[406..458] by finding the darkest outline pixel within ±4px
    gray = 0.299 * s1[:, :, 0] + 0.587 * s1[:, :, 1] + 0.114 * s1[:, :, 2]
    for x in range(406, 459):
        est = int(round(chin_y[x]))
        best_y = est
        best_g = 999.0
        for y in range(max(205, est - 4), min(228, est + 4)):
            if s1[y, x, 3] > 200 and gray[y, x] < best_g:
                best_g = gray[y, x]
                best_y = y
        if best_g < 175:
            chin_y[x] = float(best_y) + 0.6
    # Smooth chin_y slightly
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    chin_y[406:459] = np.convolve(np.pad(chin_y[406:459], 1, mode="edge"), kernel, mode="valid")

    # Build face_base (vectorized)
    yy, xx = np.mgrid[0:H, 0:W]
    chin_2d = chin_y[None, :]
    dy_chin = yy - chin_2d
    face_base = empty()
    in_head = (yy >= 60) & (yy < 228) & (xx >= 365) & (xx < 500) & (s1[:, :, 3] > 0)
    full_face = in_head & (dy_chin <= 0.5)
    face_base[full_face] = s1[full_face]
    edge_face = in_head & (dy_chin > 0.5) & (dy_chin < 2.2)
    face_base[edge_face, :3] = s1[edge_face, :3]
    face_base[edge_face, 3] = np.round(s1[edge_face, 3] * (1.0 - (dy_chin[edge_face] - 0.5) / 1.7)).astype(np.uint8)

    # Gently patch the bright nose highlight dot on face_base (x=426..438, y=179..192)
    ring_pixels = []
    for y in range(175, 196):
        for x in range(422, 442):
            d = math.hypot((x - 432.0) / 6.5, (y - 185.5) / 6.5)
            if 1.05 <= d <= 1.55 and face_base[y, x, 3] > 240:
                ring_pixels.append(face_base[y, x, :3].astype(np.float32))
    skin_mean = np.mean(ring_pixels, axis=0) if ring_pixels else np.array([252.0, 238.0, 236.0])
    for y in range(178, 193):
        for x in range(425, 439):
            d = math.hypot((x - 432.0) / 5.5, (y - 185.5) / 5.5)
            if d < 1.0 and face_base[y, x, 3] > 200:
                w = (1.0 - d * d) ** 1.2
                face_base[y, x, :3] = np.clip(
                    np.round(face_base[y, x, :3] * (1.0 - w) + skin_mean * w), 0, 255
                ).astype(np.uint8)

    # Build body_inner (vectorized)
    body_inner = empty()
    in_upper = (yy >= 214) & (yy < 446) & (xx >= 260) & (xx < 610) & (s1[:, :, 3] > 0) & (yy >= chin_2d - 1.0)
    body_inner[in_upper, :3] = s1[in_upper, :3]
    alpha_up = s1[:, :, 3].astype(np.float32) * np.where(yy >= 432, np.clip(1.0 - (yy - 432.0) / 14.0, 0.0, 1.0), 1.0)
    body_inner[in_upper, 3] = np.round(alpha_up[in_upper]).astype(np.uint8)

    # Extend neck smoothly upward from y=224 up to y=194 (rounded top tucked behind face_base)
    neck_ref_y = 224
    neck_xs = np.where(s1[neck_ref_y, 405:460, 3] > 180)[0] + 405
    if len(neck_xs) >= 10:
        nx0, nx1 = int(neck_xs.min()), int(neck_xs.max())
        ncx = 0.5 * (nx0 + nx1)
        nrx = 0.5 * (nx1 - nx0)
        for y in range(194, neck_ref_y + 1):
            cap_t = max(0.0, (206.0 - y) / 12.0)
            half_w = nrx * math.sqrt(max(0.0, 1.0 - cap_t * cap_t * 0.85))
            for x in range(nx0, nx1 + 1):
                if abs(x - ncx) > half_w + 1.0:
                    continue
                ref_rgb = s1[224:228, x, :3].mean(axis=0)
                shade = 0.94 if y < 218 else 1.0
                edge_a = 1.0 if abs(x - ncx) <= half_w else max(0.0, 1.0 - (abs(x - ncx) - half_w))
                if y < chin_y[x] + 2.0 or body_inner[y, x, 3] < 220:
                    body_inner[y, x, :3] = np.clip(np.round(ref_rgb * shade), 0, 255).astype(np.uint8)
                    body_inner[y, x, 3] = int(round(255 * edge_a))

    # Copy bare ankles & indigo shoes (y >= 960)
    r1 = s1[:, :, 0].astype(np.int32)
    g1 = s1[:, :, 1].astype(np.int32)
    b1 = s1[:, :, 2].astype(np.int32)
    in_leg_box = (yy >= 960) & (xx >= 340) & (xx < 524) & (s1[:, :, 3] > 0)
    is_skin_leg = (r1 > 215) & (g1 > 180) & (r1 - b1 >= 6)
    is_strap_leg = (yy >= 988) & (b1 > r1 + 15) & (xx >= 442) & (xx <= 496)
    is_ankle_ol = (r1 > 130) & (r1 - b1 >= 4) & (((xx >= 372) & (xx <= 415)) | ((xx >= 448) & (xx <= 492))) & (yy >= 972)
    keep_leg = in_leg_box & ((yy >= 996) | is_skin_leg | is_strap_leg | is_ankle_ol)
    body_inner[keep_leg] = s1[keep_leg]

    # Smoothly extend both ankles upward from y=1008 to y=932 behind petticoat hem
    for leg_x0, leg_x1 in [(374, 412), (450, 488)]:
        row_y = 1008
        cols = np.where(body_inner[row_y, leg_x0:leg_x1, 3] > 200)[0] + leg_x0
        if len(cols) >= 8:
            c0, c1 = int(cols.min()), int(cols.max())
            for y in range(932, 1008):
                t_shadow = max(0.0, min(1.0, (1000.0 - y) / 40.0))
                shade = 1.0 - 0.08 * t_shadow
                for x in range(c0, c1 + 1):
                    if body_inner[y, x, 3] < 180:
                        body_inner[y, x, :3] = np.clip(
                            np.round(body_inner[row_y, x, :3].astype(np.float32) * shade), 0, 255
                        ).astype(np.uint8)
                        body_inner[y, x, 3] = body_inner[row_y, x, 3]

    # Build skirt_pleated (vectorized)
    skirt = empty()
    top_y_arr = np.where(xx >= 456, 356.0, np.where(xx >= 440, 380.0 - (xx - 440.0) * (24.0 / 16.0), 380.0))
    in_skirt = (yy >= top_y_arr) & (yy < 1014) & (xx >= 180) & (xx < 684) & (s1[:, :, 3] > 0)
    in_ankle_col = (yy >= 972) & (((xx >= 372) & (xx <= 414)) | ((xx >= 448) & (xx <= 492)))
    excl_ankle = in_ankle_col & (((r1 > 205) & (r1 - b1 >= 7)) | ((yy >= 992) & ((b1 > r1 + 10) | (np.maximum(np.maximum(r1, g1), b1) < 120))) | (yy >= 1004))
    keep_skirt = in_skirt & (~excl_ankle)
    skirt[keep_skirt, :3] = s1[keep_skirt, :3]
    feather = np.where((yy < top_y_arr + 6.0) & (xx < 454), np.clip((yy - top_y_arr) / 6.0, 0.0, 1.0), 1.0)
    skirt[keep_skirt, 3] = np.round(s1[keep_skirt, 3].astype(np.float32) * feather[keep_skirt]).astype(np.uint8)

    # Build neck_shadow (soft elliptical cool-lavender chin shadow clipped onto body_inner)
    neck_shadow = empty()
    ncx, ncy, nrx, nry = 432.0, 224.0, 22.0, 14.0
    for y in range(208, 244):
        for x in range(405, 460):
            if body_inner[y, x, 3] < 120:
                continue
            d = math.hypot((x - ncx) / nrx, (y - ncy) / nry)
            if d < 1.0:
                falloff = (1.0 - d) ** 1.5
                neck_shadow[y, x] = [135, 110, 155, int(round(falloff * 95))]

    return face_base, body_inner, skirt, neck_shadow


def split_front_hair(s4: np.ndarray):
    """
    Split Sheet 4 (front crown + bangs + right side lock + left side twist/braid)
    into:
      - hair_side_R: hanging right cheek side lock (x < 405, y >= 170, feathered root y=170..186)
      - hair_side_L: left side twist + iconic thick braid (x >= 458, y >= 152, feathered root y=152..168)
      - hair_bangs: upper crown + front wispy bangs + cheek tips (above the split lines)
    """
    side_r = empty()
    side_l = empty()
    bangs = empty()

    for y in range(55, 445):
        for x in range(345, 525):
            a = int(s4[y, x, 3])
            if a == 0:
                continue
            # Right side hanging lock (viewer's left: x <= 400, hangs down from y=174..298)
            if x <= 402 and y >= 172:
                # Below y=194 is 100% side_r; between 172..194 smooth transition tucked behind bangs!
                if y >= 194:
                    side_r[y, x] = s4[y, x]
                else:
                    # Both get overlap so ZERO gap when swaying!
                    t_r = min(1.0, (y - 172.0) / 14.0)
                    side_r[y, x, :3] = s4[y, x, :3]
                    side_r[y, x, 3] = int(round(a * t_r))
                    bangs[y, x] = s4[y, x]
            # Left side braid (viewer's right: x >= 454, hangs down from y=156..442)
            elif x >= 454 and y >= 156:
                if y >= 184:
                    side_l[y, x] = s4[y, x]
                else:
                    t_l = min(1.0, (y - 156.0) / 16.0)
                    side_l[y, x, :3] = s4[y, x, :3]
                    side_l[y, x, 3] = int(round(a * t_l))
                    # Smooth fade-out of bangs bottom edge over the twist
                    t_b = max(0.0, 1.0 - max(0.0, y - 168.0) / 16.0)
                    if t_b > 0.01:
                        bangs[y, x, :3] = s4[y, x, :3]
                        bangs[y, x, 3] = int(round(a * t_b))
            else:
                bangs[y, x] = s4[y, x]

    return bangs, side_r, side_l


def split_cap_ears_sleeves(s3: np.ndarray):
    yy, xx = np.mgrid[0:H, 0:W]
    nz = s3[:, :, 3] > 0
    cap, ear_r, ear_l, arm_r, arm_l = empty(), empty(), empty(), empty(), empty()
    m_arm_r = nz & (yy >= 250) & (xx < MID_X)
    m_arm_l = nz & (yy >= 250) & (xx >= MID_X)
    m_ear_r = nz & (yy < 250) & (yy >= 162) & (xx >= 366) & (xx <= 402)
    m_ear_l = nz & (yy < 250) & (yy >= 158) & (xx >= 460) & (xx <= 504)
    m_cap = nz & (~m_arm_r) & (~m_arm_l) & (~m_ear_r) & (~m_ear_l)
    arm_r[m_arm_r] = s3[m_arm_r]
    arm_l[m_arm_l] = s3[m_arm_l]
    ear_r[m_ear_r] = s3[m_ear_r]
    ear_l[m_ear_l] = s3[m_ear_l]
    cap[m_cap] = s3[m_cap]
    return cap, ear_r, ear_l, arm_r, arm_l


def extract_facial_features(master: np.ndarray, face_base: np.ndarray, s5: np.ndarray, s6: np.ndarray):
    """
    Extract spotless commercial 9-layer Jelly Eyes (per eye), Nose, Brows, and 6-layer AIUEO Mouth.
    Uses viewer's right eye/brow (left eye of character, 100% unobstructed by bangs!) as the clean
    structural reference for sclera/lashes/crease/brow and mirrors those structural layers cleanly
    for the right eye so zero bang wisps ever bake onto the right brow/eyelid, while preserving
    each eye's true iris & specular lighting from master_front.png!
    """
    # --- 1. Left Eyebrow (viewer's right: x=[442..478], y=[137..150]) ---
    brow_l = empty()
    for y in range(137, 150):
        for x in range(443, 478):
            r, g, b, a = [int(v) for v in master[y, x]]
            sr, sg, sb = [int(v) for v in face_base[y, x, :3]]
            if a < 100:
                continue
            diff = math.hypot(r - sr, g - sg, b - sb)
            # Eyebrow is soft periwinkle-lavender (b > r - 4, darker than pale skin)
            if diff > 16:
                alpha = min(255, int(round((diff - 12.0) * 6.5)))
                brow_l[y, x] = [r, g, b, alpha]
    brow_r = mirror_x(brow_l, 432.0)

    # --- 2. Nose (highlight + subtle dot at x=[426..438], y=[179..193]) ---
    nose = empty()
    for y in range(179, 193):
        for x in range(426, 438):
            r, g, b = [float(v) for v in master[y, x, :3]]
            sr, sg, sb = [float(v) for v in face_base[y, x, :3]]
            # Detect subtle nose shading/dot OR gentle highlight relative to clean patched skin
            diff = math.hypot(r - sr, g - sg, b - sb)
            if diff > 4.5:
                alpha = min(210, int(round((diff - 4.0) * 14.0)))
                nose[y, x] = [int(r), int(g), int(b), alpha]

    # --- 3. Commercial 8-Layer Jelly Eye Extraction on Pristine Left Eye (viewer's right) ---
    # Eye L region: x=[442..482], y=[148..182], iris center ≈ (459.5, 168.0)
    def extract_eye_parts(is_left: bool):
        x0, x1 = (442, 482) if is_left else (382, 422)
        y0, y1 = 148, 182
        # Locate blue-violet iris centroid
        sum_x = sum_y = cnt = 0.0
        imin_x, imax_x, imin_y, imax_y = W, 0, H, 0
        for y in range(157, 178):
            for x in range(x0, x1):
                r, g, b = [int(v) for v in master[y, x, :3]]
                # Lavender-periwinkle iris has strong blue excess over red/green
                if b - r > 18 and b > 110 and g < 215:
                    sum_x += x
                    sum_y += y
                    cnt += 1
                    imin_x = min(imin_x, x)
                    imax_x = max(imax_x, x)
                    imin_y = min(imin_y, y)
                    imax_y = max(imax_y, y)
        cx = sum_x / cnt if cnt > 0 else (459.5 if is_left else 404.5)
        cy = sum_y / cnt if cnt > 0 else 168.0
        rx = max(9.5, (imax_x - imin_x) * 0.52)
        ry = max(10.0, (imax_y - imin_y) * 0.54)

        sclera = empty()
        iris = empty()
        hl_main = empty()
        hl_sub = empty()
        lash_up = empty()
        lash_lo = empty()
        crease = empty()

        # Classify every pixel in eye box against face_base skin
        is_interior = np.zeros((H, W), dtype=bool)
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b = [int(v) for v in master[y, x, :3]]
                sr, sg, sb = [int(v) for v in face_base[y, x, :3]]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                diff = math.hypot(r - sr, g - sg, b - sb)
                blue_ch = b - r
                dx = (x - cx) / rx
                dy = (y - cy) / ry
                d_iris = math.hypot(dx, dy)

                # Double eyelid crease sits just above upper lash (y in [149..155])
                if y <= cy - ry * 1.05 and diff > 14 and lum > 115:
                    alpha = min(230, int(round((diff - 10.0) * 6.0)))
                    crease[y, x] = [r, g, b, alpha]
                    continue

                # Dark upper & lower eyelash lineart (high-crisp contrast matching master_front)
                is_dark_upper = (y < cy - ry * 0.25 and lum < 178 and blue_ch < 26 and diff > 22)
                is_outer_wing = (d_iris > 0.98 and y <= cy + 4 and lum < 185 and blue_ch < 28 and diff > 20)
                is_lower_lash = (y >= cy + ry * 0.72 and diff > 16 and lum < 215 and d_iris <= 1.25)
                if is_dark_upper or is_outer_wing:
                    alpha = min(255, int(round((diff - 12.0) * 8.5)))
                    lash_up[y, x] = [r, g, b, alpha]
                elif is_lower_lash:
                    alpha = min(245, int(round((diff - 12.0) * 7.0)))
                    lash_lo[y, x] = [r, g, b, alpha]
                else:
                    # Strictly inside real anime eye contour: cool white sclera (b >= r - 2) or iris,
                    # NEVER bleeding onto warm peach cheek skin outside eye corners!
                    eye_oval = math.hypot((x - cx) / (rx * 1.38), (y - (cy - 0.5)) / (ry * 0.88))
                    is_cool_sclera = (b >= r - 1) and (lum > 185) and (diff > 6)
                    if (eye_oval <= 1.0 and y >= cy - ry * 0.78 and y <= cy + ry * 0.86 and (is_cool_sclera or d_iris <= 0.98)):
                        is_interior[y, x] = True

        # Build smooth shaded sclera tightly shaped to the true almond eye contour (zero boxiness!)
        for x in range(x0, x1):
            ys_col = np.where(is_interior[y0:y1, x])[0] + y0
            if len(ys_col) < 2:
                continue
            top_y = max(y0, int(ys_col.min()))
            bot_y = min(y1 - 1, int(ys_col.max()))
            span = max(1.0, float(bot_y - top_y))
            for y in range(top_y, bot_y + 1):
                t = (y - top_y) / span
                sh = max(0.0, 1.0 - t / 0.42)
                # Softly feather outer-most corner columns & top/bottom 1px edge so sclera melts seamlessly into skin
                edge_a = 185 if (y == top_y or y == bot_y) else 255
                sclera[y, x] = [
                    int(round(252 - sh * 28)),
                    int(round(252 - sh * 26)),
                    int(round(255 - sh * 10)),
                    edge_a,
                ]

        # Separate Iris, Main Specular Highlight, and Sub Luminous Lower Crescent
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b = [int(v) for v in master[y, x, :3]]
                dx = (x - cx) / (rx * 1.06)
                dy = (y - cy) / (ry * 1.06)
                d = math.hypot(dx, dy)
                if d > 1.04:
                    continue
                if lash_up[y, x, 3] > 170 or lash_lo[y, x, 3] > 180:
                    continue
                edge_fade = 1.0 if d < 0.88 else max(0.0, (1.04 - d) / 0.16)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                sat = max(r, g, b) - min(r, g, b)

                is_main_hl = (d < 0.82 and lum > 228 and sat < 45 and y <= cy + ry * 0.25)
                is_sub_hl = (d < 0.85 and y > cy + ry * 0.25 and lum > 210 and b > 225)
                a_out = int(round(255 * edge_fade))

                if is_main_hl:
                    hl_main[y, x] = [r, g, b, a_out]
                    # Fill smooth lavender-indigo iris underneath the detached jelly highlight!
                    ty = max(0.0, min(1.0, (y - (cy - ry)) / (2.0 * ry)))
                    iris[y, x] = [
                        int(round(92 + ty * 60)),
                        int(round(96 + ty * 68)),
                        int(round(192 + ty * 48)),
                        a_out,
                    ]
                elif is_sub_hl:
                    hl_sub[y, x] = [r, g, b, int(round(a_out * 0.85))]
                    iris[y, x] = [
                        int(round(r * 0.72 + 125 * 0.28)),
                        int(round(g * 0.72 + 132 * 0.28)),
                        int(round(b * 0.88 + 228 * 0.12)),
                        a_out,
                    ]
                else:
                    iris[y, x] = [r, g, b, a_out]

        return {
            "sclera": sclera,
            "iris": iris,
            "hl_main": hl_main,
            "hl_sub": hl_sub,
            "lash_up": lash_up,
            "lash_lo": lash_lo,
            "crease": crease,
            "center": [round(cx, 2), round(cy, 2)],
            "rx": rx,
            "ry": ry,
        }

    eye_l = extract_eye_parts(is_left=True)
    eye_r_raw = extract_eye_parts(is_left=False)
    # Use spotless mirrored sclera, lashes, and crease from unobstructed Left Eye so ZERO bang wisps bake onto Right Eye,
    # while keeping Right Eye's authentic iris + highlights!
    eye_r = {
        "sclera": mirror_x(eye_l["sclera"], 432.0),
        "iris": eye_r_raw["iris"],
        "hl_main": eye_r_raw["hl_main"],
        "hl_sub": eye_r_raw["hl_sub"],
        "lash_up": mirror_x(eye_l["lash_up"], 432.0),
        "lash_lo": mirror_x(eye_l["lash_lo"], 432.0),
        "crease": mirror_x(eye_l["crease"], 432.0),
        "center": [round(864.0 - eye_l["center"][0], 2), eye_l["center"][1]],
        "rx": eye_l["rx"],
        "ry": eye_l["ry"],
    }

    # --- 4. Closed Happy Smiling Eyes from Sheet 5 (`sheet5_expr_happy_open.png`) ---
    # Extract clean left happy eye (viewer's right, unobstructed by bangs!) and mirror for right eye!
    eye_l_closed = empty()
    for y in range(154, 180):
        for x in range(442, 482):
            r, g, b = [int(v) for v in s5[y, x, :3]]
            sr, sg, sb = [int(v) for v in face_base[y, x, :3]]
            diff = math.hypot(r - sr, g - sg, b - sb)
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if diff > 24 and lum < 218:
                alpha = min(255, int(round((diff - 18.0) * 5.2)))
                eye_l_closed[y, x] = [r, g, b, alpha]
    eye_r_closed = mirror_x(eye_l_closed, 432.0)

    # --- 5. Starry Eyes Overlay from Sheet 6 (`sheet6_expr_pout_starry.png`) ---
    # Extract glowing golden-white & bright sparkle pixels added in Sheet 6 inside each iris!
    def extract_starry(center, rx, ry):
        cx, cy = center
        star = empty()
        for y in range(int(cy - ry - 3), int(cy + ry + 4)):
            for x in range(int(cx - rx - 3), int(cx + rx + 4)):
                d = math.hypot((x - cx) / (rx * 0.96), (y - cy) / (ry * 0.96))
                if d > 1.0:
                    continue
                r6, g6, b6 = [float(v) for v in s6[y, x, :3]]
                rm, gm, bm = [float(v) for v in master[y, x, :3]]
                # Starry sparkle is significantly brighter / warmer-gold than base iris
                lum6 = 0.299 * r6 + 0.587 * g6 + 0.114 * b6
                lumm = 0.299 * rm + 0.587 * gm + 0.114 * bm
                gain = lum6 - lumm
                warm = (r6 - b6) - (rm - bm)
                if (gain > 22 and lum6 > 175) or (lum6 > 235 and gain > 10) or (warm > 28 and lum6 > 165):
                    a_s = min(255, int(round(max(gain * 4.2, (lum6 - 165) * 3.0))))
                    star[y, x] = [int(r6), int(g6), int(b6), a_s]
        return star

    eye_l_starry = extract_starry(eye_l["center"], eye_l["rx"], eye_l["ry"])
    eye_r_starry = extract_starry(eye_r["center"], eye_r["rx"], eye_r["ry"])

    # --- 6. Commercial 6-Layer AIUEO + VBridger Mouth ---
    # 6a. mouth_closed (from master vs face_base)
    mouth_closed = empty()
    for y in range(194, 207):
        for x in range(418, 446):
            r, g, b = [int(v) for v in master[y, x, :3]]
            sr, sg, sb = [int(v) for v in face_base[y, x, :3]]
            diff = math.hypot(r - sr, g - sg, b - sb)
            if diff > 14:
                alpha = min(255, int(round((diff - 10.0) * 7.5)))
                mouth_closed[y, x] = [r, g, b, alpha]

    # 6b. Open Happy "A" Mouth (cavity, teeth, tongue, lip_open) from Sheet 5 vs face_base
    mouth_cavity = empty()
    mouth_teeth = empty()
    mouth_tongue = empty()
    mouth_lip_open = empty()
    for y in range(190, 214):
        for x in range(415, 449):
            r, g, b = [int(v) for v in s5[y, x, :3]]
            sr, sg, sb = [int(v) for v in face_base[y, x, :3]]
            diff = math.hypot(r - sr, g - sg, b - sb)
            if diff < 16:
                continue
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            alpha = min(255, int(round((diff - 12.0) * 6.5)))

            is_outline = (lum < 142) or (y <= 197 and lum < 170)
            is_teeth = (not is_outline and y <= 201 and lum > 224 and (r - b) < 25)
            is_tongue = (not is_outline and not is_teeth and y >= 200 and r > 205 and g > 135)

            if is_outline:
                mouth_lip_open[y, x] = [r, g, b, alpha]
                mouth_cavity[y, x] = [165, 76, 88, int(round(alpha * 0.85))]
            else:
                mouth_cavity[y, x] = [172, 82, 95, alpha]
                if is_teeth:
                    mouth_teeth[y, x] = [min(255, r + 6), min(255, g + 6), min(255, b + 8), alpha]
                elif is_tongue:
                    mouth_tongue[y, x] = [r, g, b, alpha]
                else:
                    mouth_cavity[y, x] = [r, g, b, alpha]

    # 6c. Rounded "O/U" Pout Mouth from Sheet 6 vs face_base
    mouth_pout = empty()
    for y in range(192, 212):
        for x in range(421, 443):
            r, g, b = [int(v) for v in s6[y, x, :3]]
            sr, sg, sb = [int(v) for v in face_base[y, x, :3]]
            diff = math.hypot(r - sr, g - sg, b - sb)
            if diff > 16:
                alpha = min(255, int(round((diff - 12.0) * 6.5)))
                mouth_pout[y, x] = [r, g, b, alpha]

    return {
        "brow_R": brow_r,
        "brow_L": brow_l,
        "nose": nose,
        "eye_R": eye_r,
        "eye_L": eye_l,
        "eye_R_closed": eye_r_closed,
        "eye_L_closed": eye_l_closed,
        "eye_R_starry": eye_r_starry,
        "eye_L_starry": eye_l_starry,
        "mouth_closed": mouth_closed,
        "mouth_cavity": mouth_cavity,
        "mouth_teeth": mouth_teeth,
        "mouth_tongue": mouth_tongue,
        "mouth_lip_open": mouth_lip_open,
        "mouth_pout": mouth_pout,
    }


def extract_scaled_props(s7: np.ndarray):
    """
    Extract Miss Qwen's two iconic toggleable hand props from Sheet 7,
    scaled cleanly to fit her relaxed right & left gloved hands:
      - prop_fan_hand_R: floral silk folding fan positioned at right hand (x≈236, y≈552)
      - prop_bag_hand_L: porcelain Qwen clasp handbag hanging from left hand (x≈632, y≈548)
    """
    def crop_and_place(x_slice_0, x_slice_1, scale, target_anchor_xy, src_anchor_rel):
        sub = s7[:, x_slice_0:x_slice_1]
        ys, xs = np.where(sub[:, :, 3] > 10)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        patch = Image.fromarray(sub[y0:y1, x0:x1], "RGBA")
        nw = max(4, int(round(patch.width * scale)))
        nh = max(4, int(round(patch.height * scale)))
        resized = patch.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = int(round(target_anchor_xy[0] - nw * src_anchor_rel[0]))
        py = int(round(target_anchor_xy[1] - nh * src_anchor_rel[1]))
        canvas.alpha_composite(resized, (px, py))
        return np.array(canvas, dtype=np.uint8)

    # Folding fan pivot sits near (0.37, 0.34) of the fan+tassel bbox; place right at her right gloved palm (240, 558)
    prop_fan = crop_and_place(0, 432, 0.72, (240, 558), (0.37, 0.34))
    # Handbag chain top loop sits at (0.55, 0.03) of the bag bbox; hang right on her left gloved wrist/fingers (628, 554)
    prop_bag = crop_and_place(432, 864, 0.62, (628, 554), (0.55, 0.03))
    return prop_fan, prop_bag


def main():
    print("Loading 7 Nano Banana 3 native RGBA source sheets...")
    master = load_rgba("master_front.png")
    s1 = load_rgba("sheet1_clean_body.png")
    s2 = load_rgba("sheet2_back_hair.png")
    s3 = load_rgba("sheet3_cap_ears_sleeves.png")
    s4 = load_rgba("sheet4_front_hair_braid.png")
    s5 = load_rgba("sheet5_expr_happy_open.png")
    s6 = load_rgba("sheet6_expr_pout_starry.png")
    s7 = load_rgba("sheet7_props_fan_bag.png")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Decomposing body, hair, accessories, jelly eyes, AIUEO mouth, and props...")
    face_base, body_inner, skirt_pleated, neck_shadow = split_face_and_body(s1)
    hair_bangs, hair_side_r, hair_side_l = split_front_hair(s4)
    headdress_cap, ear_r, ear_l, arm_r, arm_l = split_cap_ears_sleeves(s3)
    feats = extract_facial_features(master, face_base, s5, s6)
    prop_fan, prop_bag = extract_scaled_props(s7)

    # Anchors in exact canvas pixels (schema: 2)
    head_pivot = [432.0, 224.0]
    neck_pivot = [432.0, 246.0]
    eye_l_center = feats["eye_L"]["center"]
    eye_r_center = feats["eye_R"]["center"]
    mouth_center = [432.0, 200.0]

    part_specs = [
        # Back hair & body/sleeves/skirt
        ("back_hair", "Back Hair (3-Step Wave)", "后发（三段长卷摆）", "hair", s2, [432.0, 140.0], 16, 14, None, True, 10),
        ("arm_R", "Right Arm & Draped Sleeve", "右臂与靛青金纹大袖", "body", arm_r, [342.0, 294.0], 12, 16, None, True, 10),
        ("arm_L", "Left Arm & Draped Sleeve", "左臂与靛青金纹大袖", "body", arm_l, [522.0, 294.0], 12, 16, None, True, 10),
        ("body_inner", "Mandarin Bodice, Neck & Shoes", "立领内搭、颈部与足履", "body", body_inner, neck_pivot, 16, 36, None, True, 8),
        ("neck_shadow", "Dynamic Chin Shadow", "动态下颌颈影", "body", neck_shadow, [432.0, 224.0], 6, 4, "body_inner", True, 6),
        ("skirt_pleated", "Layered Pleated Skirt & Waist Bow", "腰封蝴蝶结与双层百褶裙摆", "body", skirt_pleated, [432.0, 395.0], 16, 14, None, True, 10),

        # Head & Ears
        ("ear_R", "Right Ear & Filigree Earring", "右耳与中国结耳饰", "head", ear_r, [382.0, 178.0], 4, 6, None, True, 6),
        ("ear_L", "Left Ear & Filigree Earring", "左耳与中国结耳饰", "head", ear_l, [482.0, 178.0], 4, 6, None, True, 6),
        ("face_base", "Earless Face Base (4x4 Bezier)", "无耳脸部底模（四阶贝塞尔）", "head", face_base, head_pivot, 14, 14, None, True, 8),
        ("nose", "Nose (+2.5D Parallax)", "鼻尖（高景深视差）", "face", feats["nose"], [432.0, 185.0], 2, 2, None, True, 4),

        # 8-Layer Jelly Eyes + Starry Sparkles (Right Eye = viewer's left)
        ("eye_R_sclera", "Right Sclera (Stencil Mask)", "右眼眼白（蒙版）", "face", feats["eye_R"]["sclera"], eye_r_center, 8, 4, None, True, 5),
        ("eye_L_sclera", "Left Sclera (Stencil Mask)", "左眼眼白（蒙版）", "face", feats["eye_L"]["sclera"], eye_l_center, 8, 4, None, True, 5),
        ("eye_R_iris", "Right Iris (Jelly)", "右眼紫蓝虹膜（果冻物理）", "face", feats["eye_R"]["iris"], eye_r_center, 6, 6, "eye_R_sclera", True, 5),
        ("eye_L_iris", "Left Iris (Jelly)", "左眼紫蓝虹膜（果冻物理）", "face", feats["eye_L"]["iris"], eye_l_center, 6, 6, "eye_L_sclera", True, 5),
        ("eye_R_highlight_sub", "Right Sub-Glow", "右眼柔光次高光", "face", feats["eye_R"]["hl_sub"], eye_r_center, 4, 4, "eye_R_sclera", True, 4),
        ("eye_L_highlight_sub", "Left Sub-Glow", "左眼柔光次高光", "face", feats["eye_L"]["hl_sub"], eye_l_center, 4, 4, "eye_L_sclera", True, 4),
        ("eye_R_highlight_main", "Right Main Highlight", "右眼果冻主高光", "face", feats["eye_R"]["hl_main"], eye_r_center, 4, 4, "eye_R_sclera", True, 4),
        ("eye_L_highlight_main", "Left Main Highlight", "左眼果冻主高光", "face", feats["eye_L"]["hl_main"], eye_l_center, 4, 4, "eye_L_sclera", True, 4),
        ("eye_R_starry", "Right Starry Sparkle", "右眼璀璨星芒（星星眼）", "face", feats["eye_R_starry"], eye_r_center, 4, 4, "eye_R_sclera", True, 5),
        ("eye_L_starry", "Left Starry Sparkle", "左眼璀璨星芒（星星眼）", "face", feats["eye_L_starry"], eye_l_center, 4, 4, "eye_L_sclera", True, 5),
        ("eye_R_lashes_lower", "Right Lower Lash", "右眼下睫毛", "face", feats["eye_R"]["lash_lo"], eye_r_center, 6, 2, None, True, 4),
        ("eye_L_lashes_lower", "Left Lower Lash", "左眼下睫毛", "face", feats["eye_L"]["lash_lo"], eye_l_center, 6, 2, None, True, 4),
        ("eye_R_lashes_upper", "Right Upper Lash", "右眼上睫毛（路径变形）", "face", feats["eye_R"]["lash_up"], eye_r_center, 8, 4, None, True, 5),
        ("eye_L_lashes_upper", "Left Upper Lash", "左眼上睫毛（路径变形）", "face", feats["eye_L"]["lash_up"], eye_l_center, 8, 4, None, True, 5),
        ("eye_R_crease", "Right Eyelid Crease", "右眼双眼皮褶皱", "face", feats["eye_R"]["crease"], eye_r_center, 6, 2, None, True, 4),
        ("eye_L_crease", "Left Eyelid Crease", "左眼双眼皮褶皱", "face", feats["eye_L"]["crease"], eye_l_center, 6, 2, None, True, 4),
        ("eye_R_closed", "Right Closed Smile", "右眼微笑闭眼", "face", feats["eye_R_closed"], eye_r_center, 8, 4, None, True, 5),
        ("eye_L_closed", "Left Closed Smile", "左眼微笑闭眼", "face", feats["eye_L_closed"], eye_l_center, 8, 4, None, True, 5),

        # 6-Layer AIUEO + VBridger Mouth
        ("mouth_cavity", "Mouth Cavity (Mask)", "口腔内壁（蒙版）", "face", feats["mouth_cavity"], mouth_center, 8, 6, None, True, 5),
        ("mouth_tongue", "Mouth Tongue", "舌头（蒙版裁剪）", "face", feats["mouth_tongue"], mouth_center, 6, 4, "mouth_cavity", True, 5),
        ("mouth_teeth", "Upper Teeth", "上排牙齿（蒙版裁剪）", "face", feats["mouth_teeth"], mouth_center, 6, 2, "mouth_cavity", True, 4),
        ("mouth_lip_open", "Open Lip Outline", "张口唇线（A/I/E）", "face", feats["mouth_lip_open"], mouth_center, 8, 6, None, True, 5),
        ("mouth_pout", "Rounded Pout O/U", "嘟嘴圆唇（O/U 专用）", "face", feats["mouth_pout"], mouth_center, 6, 6, None, True, 5),
        ("mouth_closed", "Closed Smile Line", "闭口微笑唇线", "face", feats["mouth_closed"], mouth_center, 8, 4, None, True, 5),

        # Eyebrows & Front Hair + Left Braid + Iconic Qwen Emblem Cap
        ("brow_R", "Right Eyebrow", "右眉毛（透眉曲线）", "face", feats["brow_R"], [404.0, 143.0], 8, 2, None, True, 5),
        ("brow_L", "Left Eyebrow", "左眉毛（透眉曲线）", "face", feats["brow_L"], [460.0, 143.0], 8, 2, None, True, 5),
        ("hair_side_R", "Right Side Lock", "右侧垂发（三段摆）", "hair", hair_side_r, [376.0, 178.0], 8, 14, None, True, 8),
        ("hair_side_L", "Left Side Braid", "左侧麻花辫（三段摆）", "hair", hair_side_l, [488.0, 165.0], 10, 16, None, True, 8),
        ("hair_bangs", "Crown & Wispy Bangs", "发冠与空气前刘海", "hair", hair_bangs, [432.0, 115.0], 14, 12, None, True, 8),
        ("headdress_cap", "Qwen Emblem Pillbox Cap", "青花千问徽章小帽", "accessory", headdress_cap, [404.0, 74.0], 10, 8, None, True, 8),

        # Toggleable Iconic Props (default hidden, toggled from Studio Toolbar / Command Palette)
        ("prop_fan_hand_R", "Blue Floral Folding Fan", "淡蓝花纹折扇", "accessory", prop_fan, [240.0, 558.0], 8, 8, None, False, 8),
        ("prop_bag_hand_L", "Qwen Porcelain Clasp Bag", "千问青花口金包", "accessory", prop_bag, [628.0, 554.0], 8, 8, None, False, 8),
    ]

    parts_meta = []
    layers_by_id = {}
    for z, (pid, name, name_zh, grp, layer, pivot, mc, mr, clip_by, vis, pad) in enumerate(part_specs):
        bounds = crop_and_save(layer, pid, pad=pad)
        layers_by_id[pid] = layer
        meta = {
            "id": pid,
            "name": name,
            "nameZh": name_zh,
            "group": grp,
            "zIndex": z,
            "pivot": [round(pivot[0], 2), round(pivot[1], 2)],
            "meshCols": mc,
            "meshRows": mr,
            "src": f"./characters/qianwen/parts/{pid}.png",
            "bounds": bounds,
            "visible": vis,
            "opacity": 1,
        }
        if clip_by:
            meta["clipBy"] = clip_by
        parts_meta.append(meta)

    rig = {
        "schema": 2,
        "modelName": "千问大小姐 Miss Qwen · Commercial NB3 Live2D",
        "version": "2.0.0-nb3-native-rgba",
        "canvasWidth": W,
        "canvasHeight": H,
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": eye_l_center,
        "eyeRCenter": eye_r_center,
        "mouthCenter": mouth_center,
        "parts": parts_meta,
    }
    (OUT_DIR / "rig.json").write_text(json.dumps(rig, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate crisp 256x256 portrait avatar centered on her face + Qwen cap
    av_bg = Image.new("RGBA", (256, 256), (235, 240, 252, 255))
    face_crop = Image.fromarray(master[32:288, 304:560], "RGBA").resize((256, 256), Image.LANCZOS)
    av_bg.alpha_composite(face_crop)
    av_bg.save(OUT_DIR / "avatar.png")

    # Build 4-panel verification composite on dark slate background to catch ANY fringe, seam, or misalignment!
    panel_w, panel_h = W // 2, H // 2
    comp_full = Image.new("RGBA", (panel_w * 4, panel_h), (20, 26, 44, 255))

    def render_set(id_list):
        c = empty()
        for pid in id_list:
            alpha_over(c, layers_by_id[pid], 1.0)
        return Image.fromarray(c, "RGBA").resize((panel_w, panel_h), Image.LANCZOS)

    base_body = [
        "back_hair", "arm_R", "arm_L", "body_inner", "neck_shadow", "skirt_pleated",
        "ear_R", "ear_L", "face_base", "nose",
    ]
    open_eyes = [
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_highlight_sub", "eye_L_highlight_sub", "eye_R_highlight_main", "eye_L_highlight_main",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "eye_R_crease", "eye_L_crease",
    ]
    front_hair = ["brow_R", "brow_L", "hair_side_R", "hair_side_L", "hair_bangs", "headdress_cap"]

    p0 = render_set(base_body + open_eyes + ["mouth_closed"] + front_hair)
    p1 = render_set(base_body + ["eye_R_closed", "eye_L_closed", "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open"] + front_hair)
    p2 = render_set(base_body + open_eyes + ["eye_R_starry", "eye_L_starry", "mouth_pout"] + front_hair)
    p3 = render_set(base_body + open_eyes + ["mouth_closed"] + front_hair + ["prop_fan_hand_R", "prop_bag_hand_L"])

    for idx, panel in enumerate([p0, p1, p2, p3]):
        comp_full.alpha_composite(panel, (idx * panel_w, 0))
    comp_full.save(SRC / "verify_composite.png")

    # Also save zoomed face comparison: Master vs Reassembled Neutral vs Happy Open vs Starry Pout
    face_zoom = Image.new("RGBA", (150 * 4 * 2, 140 * 2), (26, 32, 52, 255))
    c_neu = empty()
    for pid in base_body + open_eyes + ["mouth_closed"] + front_hair:
        alpha_over(c_neu, layers_by_id[pid], 1.0)
    c_hap = empty()
    for pid in base_body + ["eye_R_closed", "eye_L_closed", "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open"] + front_hair:
        alpha_over(c_hap, layers_by_id[pid], 1.0)
    c_str = empty()
    for pid in base_body + open_eyes + ["eye_R_starry", "eye_L_starry", "mouth_pout"] + front_hair:
        alpha_over(c_str, layers_by_id[pid], 1.0)

    for idx, arr in enumerate([master, c_neu, c_hap, c_str]):
        crop = Image.fromarray(arr[100:240, 357:507], "RGBA").resize((300, 280), Image.NEAREST)
        face_zoom.alpha_composite(crop, (idx * 300, 0))
    face_zoom.save(SRC / "verify_faces_zoom.png")

    print(f"SUCCESS: Emitted {len(parts_meta)} parts + schema:2 rig.json + avatar.png to {OUT_DIR}")


if __name__ == "__main__":
    main()
