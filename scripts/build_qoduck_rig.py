#!/usr/bin/env python3
"""
Build the complete schema:2 Live2D character pack for Qoduck (Q 达鸭)
from pixel-locked Nano Banana 3 native RGBA source sheets.

Outputs:
  public/characters/qoduck/parts/*.png
  public/characters/qoduck/rig.json
  public/characters/qoduck/avatar.png
  assets-src/qoduck/verify_composite.png (4-panel visual QA sheet)
"""
import json
import math
import shutil
from pathlib import Path
import numpy as np
from PIL import Image

REPO = Path("/root/qianwen-live2d-studio")
SRC = REPO / "assets-src" / "qoduck"
OUT_DIR = REPO / "public" / "characters" / "qoduck"
PARTS_DIR = OUT_DIR / "parts"

W, H = 864, 1152
MID_X = 432


def load_rgba(name: str) -> np.ndarray:
    im = Image.open(SRC / name).convert("RGBA")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    arr = np.array(im, dtype=np.uint8)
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


def crop_and_save(layer: np.ndarray, part_id: str, pad: int = 8):
    ys, xs = np.where(layer[:, :, 3] > 6)
    if len(xs) == 0:
        x0, y0, x1, y1 = MID_X - 2, 500, MID_X + 2, 504
    else:
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(W - 1, int(xs.max()) + pad)
        y1 = min(H - 1, int(ys.max()) + pad)
    cw = max(2, x1 - x0 + 1)
    ch = max(2, y1 - y0 + 1)
    Image.fromarray(layer[y0 : y0 + ch, x0 : x0 + cw], "RGBA").save(PARTS_DIR / f"{part_id}.png")
    return {"x": x0, "y": y0, "w": cw, "h": ch}


def split_head_and_belly(s1: np.ndarray):
    """
    Split Sheet 1 (clean fuzzy yellow head + belly + webbed feet) along the natural plush head-belly crease:
      - face_base: plush round fuzzy head above crease (smooth 6px underside feather)
      - body_inner: fuzzy lower belly + orange webbed feet, extending upward ~55px behind face_base so zero seam ever appears!
      - neck_shadow: soft warm ochre head-contact shadow clipped onto body_inner
    """
    yy, xx = np.mgrid[0:H, 0:W]
    # Natural curved plush crease under the round duck head:
    # (150, 625) -> (245, 656) -> (340, 672) -> (432, 679) -> (524, 672) -> (619, 656) -> (714, 625)
    pts_x = [150, 245, 340, 432, 524, 619, 714]
    pts_y = [625.0, 656.0, 672.0, 679.0, 672.0, 656.0, 625.0]
    crease_y = np.interp(np.arange(W), pts_x, pts_y)[None, :]

    # 1. face_base (above crease)
    face_base = empty()
    in_head = (s1[:, :, 3] > 0) & (yy <= crease_y + 5.0)
    face_base[in_head, :3] = s1[in_head, :3]
    fade_head = np.where(yy <= crease_y - 1.0, 1.0, np.clip(1.0 - (yy - (crease_y - 1.0)) / 6.0, 0.0, 1.0))
    face_base[in_head, 3] = np.round(s1[in_head, 3].astype(np.float32) * fade_head[in_head]).astype(np.uint8)

    # 2. body_inner (belly + feet, extended cleanly upward behind the lower head crease up to y=605!)
    body_inner = empty()
    belly_top = crease_y - 54.0
    in_belly = (s1[:, :, 3] > 0) & (yy >= belly_top)
    # Keep belly x confined smoothly to the narrower belly silhouette above crease so head cheeks don't protrude on body_inner!
    # At y=680 belly x span is ~[256..608]; narrow smoothly upward to [286..578] at y=605
    t_up = np.clip((crease_y - yy) / 60.0, 0.0, 1.0)
    max_half_w = 190.0 - 34.0 * t_up
    in_neck_cone = (yy >= crease_y - 4.0) | (np.abs(xx - MID_X) <= max_half_w)
    keep_body = in_belly & in_neck_cone
    body_inner[keep_body, :3] = s1[keep_body, :3]
    top_fade = np.where(yy >= belly_top + 14.0, 1.0, np.clip((yy - belly_top) / 14.0, 0.0, 1.0))
    side_fade = np.where(
        yy >= crease_y - 4.0,
        1.0,
        np.clip((max_half_w - np.abs(xx - MID_X)) / 10.0, 0.0, 1.0),
    )
    body_inner[keep_body, 3] = np.round(
        s1[keep_body, 3].astype(np.float32) * top_fade[keep_body] * side_fade[keep_body]
    ).astype(np.uint8)

    # 3. neck_shadow (soft warm ochre plush head shadow onto upper belly, clipped by body_inner)
    neck_shadow = empty()
    d = np.hypot((xx - MID_X) / 148.0, (yy - 684.0) / 34.0)
    m_sh = (d < 1.0) & (body_inner[:, :, 3] > 100)
    falloff = np.power(np.clip(1.0 - d, 0.0, 1.0), 1.6)
    neck_shadow[m_sh, 0] = 185
    neck_shadow[m_sh, 1] = 128
    neck_shadow[m_sh, 2] = 32
    neck_shadow[m_sh, 3] = np.round(falloff[m_sh] * 78.0).astype(np.uint8)

    return face_base, body_inner, neck_shadow


def split_tufts_and_wings(s2: np.ndarray):
    yy, xx = np.mgrid[0:H, 0:W]
    nz = s2[:, :, 3] > 0
    ahoge, arm_r, arm_l = empty(), empty(), empty()
    m_ahoge = nz & (yy < 360)
    m_arm_r = nz & (yy >= 450) & (xx < MID_X)
    m_arm_l = nz & (yy >= 450) & (xx >= MID_X)
    ahoge[m_ahoge] = s2[m_ahoge]
    arm_r[m_arm_r] = s2[m_arm_r]
    arm_l[m_arm_l] = s2[m_arm_l]
    return ahoge, arm_r, arm_l


def extract_facial_features(master: np.ndarray, face_base: np.ndarray, s3: np.ndarray, s4: np.ndarray):
    yy, xx = np.mgrid[0:H, 0:W]
    mr, mg, mb = master[:, :, 0].astype(np.float32), master[:, :, 1].astype(np.float32), master[:, :, 2].astype(np.float32)
    fr, fg, fb = face_base[:, :, 0].astype(np.float32), face_base[:, :, 1].astype(np.float32), face_base[:, :, 2].astype(np.float32)
    diff_m = np.sqrt((mr - fr) ** 2 + (mg - fg) ** 2 + (mb - fb) ** 2)
    lum_m = 0.299 * mr + 0.587 * mg + 0.114 * mb

    # --- 1. Iconic Thick Black Eyebrows (brow_R & brow_L with solid 100% overlap at x=432 -> ZERO center seam!) ---
    brow_box = (yy >= 352) & (yy <= 434) & (xx >= 308) & (xx <= 556) & (diff_m > 38) & (lum_m < 145)
    brow_alpha = np.clip((diff_m - 32.0) * 3.8, 0.0, 255.0)
    brow_r = empty()
    brow_l = empty()
    mr_brow = brow_box & (xx <= MID_X + 5)
    ml_brow = brow_box & (xx >= MID_X - 5)
    fade_r = np.where(xx <= MID_X + 1, 1.0, np.clip((MID_X + 5 - xx) / 4.0, 0.0, 1.0))
    fade_l = np.where(xx >= MID_X - 1, 1.0, np.clip((xx - (MID_X - 5)) / 4.0, 0.0, 1.0))
    brow_r[mr_brow, :3] = master[mr_brow, :3]
    brow_r[mr_brow, 3] = np.round(brow_alpha[mr_brow] * fade_r[mr_brow]).astype(np.uint8)
    brow_l[ml_brow, :3] = master[ml_brow, :3]
    brow_l[ml_brow, 3] = np.round(brow_alpha[ml_brow] * fade_l[ml_brow]).astype(np.uint8)

    # --- 2. Glossy Black Oval Bean Eyes (sclera fur mask, iris, jelly specular highlight, starry, closed) ---
    def extract_bean_eye(x0, x1):
        box = (yy >= 420) & (yy <= 506) & (xx >= x0) & (xx <= x1)
        dark_eye = box & (lum_m < 115) & (diff_m > 55)
        ys, xs = np.where(dark_eye)
        cx = float(xs.mean()) if len(xs) else 0.5 * (x0 + x1)
        cy = float(ys.mean()) if len(ys) else 464.0
        rx = max(20.0, (xs.max() - xs.min()) * 0.52) if len(xs) else 25.0
        ry = max(28.0, (ys.max() - ys.min()) * 0.52) if len(ys) else 34.0

        # Sclera = seamless fuzzy yellow fur eye-socket mask (1.88x wider so black bean iris never clips on wide gaze turns!)
        sclera = empty()
        d_sc = np.hypot((xx - cx) / (rx * 1.88), (yy - cy) / (ry * 1.24))
        m_sc = (d_sc <= 1.0) & (face_base[:, :, 3] > 200)
        sc_a = np.where(d_sc < 0.85, 255.0, np.clip((1.0 - d_sc) / 0.15 * 255.0, 0.0, 255.0))
        sclera[m_sc, :3] = face_base[m_sc, :3]
        sclera[m_sc, 3] = np.round(sc_a[m_sc]).astype(np.uint8)

        # Iris + detached glossy white catchlight highlight_main
        iris = empty()
        hl_main = empty()
        d_ir = np.hypot((xx - cx) / (rx * 1.06), (yy - cy) / (ry * 1.06))
        m_ir = box & (d_ir <= 1.05) & (diff_m > 34) & (lum_m < 175)
        ir_a = np.clip((diff_m - 30.0) * 4.5, 0.0, 255.0)
        # Detect bright specular dot near upper-left inside the black bean eye
        m_hl = m_ir & (d_ir < 0.82) & (lum_m > 52) & (yy < cy - ry * 0.05) & (xx < cx + rx * 0.25)
        iris[m_ir, :3] = master[m_ir, :3]
        iris[m_ir, 3] = np.round(ir_a[m_ir]).astype(np.uint8)
        # Smooth dark glossy black under the detached highlight on iris
        iris[m_hl, 0] = 20
        iris[m_hl, 1] = 17
        iris[m_hl, 2] = 15
        hl_main[m_hl, :3] = np.clip(master[m_hl, :3].astype(np.float32) * 1.35 + 45.0, 0, 255).astype(np.uint8)
        hl_main[m_hl, 3] = np.clip(np.round((lum_m[m_hl] - 45.0) * 3.2), 0, 255).astype(np.uint8)

        # Starry golden 4-point sparkles from Sheet 4 inside the black oval eye!
        r4, g4, b4 = s4[:, :, 0].astype(np.float32), s4[:, :, 1].astype(np.float32), s4[:, :, 2].astype(np.float32)
        lum4 = 0.299 * r4 + 0.587 * g4 + 0.114 * b4
        gain = lum4 - lum_m
        starry = empty()
        m_st = box & (d_ir < 0.94) & (gain > 26) & (lum4 > 65)
        starry[m_st, :3] = s4[m_st, :3]
        starry[m_st, 3] = np.clip(np.round((gain[m_st] - 20.0) * 2.8), 0, 255).astype(np.uint8)

        # Happy curved closed `^ ^` wool-felt eye from Sheet 3 vs face_base!
        r3, g3, b3 = s3[:, :, 0].astype(np.float32), s3[:, :, 1].astype(np.float32), s3[:, :, 2].astype(np.float32)
        diff3 = np.sqrt((r3 - fr) ** 2 + (g3 - fg) ** 2 + (b3 - fb) ** 2)
        lum3 = 0.299 * r3 + 0.587 * g3 + 0.114 * b3
        closed = empty()
        m_cl = (yy >= 425) & (yy <= 505) & (xx >= x0 - 18) & (xx <= x1 + 18) & (diff3 > 38) & (lum3 < 150)
        closed[m_cl, :3] = s3[m_cl, :3]
        closed[m_cl, 3] = np.clip(np.round((diff3[m_cl] - 32.0) * 3.8), 0, 255).astype(np.uint8)

        return {
            "sclera": sclera,
            "iris": iris,
            "hl_main": hl_main,
            "starry": starry,
            "closed": closed,
            "center": [round(cx, 2), round(cy, 2)],
        }

    eye_r = extract_bean_eye(335, 415)
    eye_l = extract_bean_eye(449, 529)

    # --- 3. Plump Tangerine-Orange Duck Beak (Closed, Open Quacking A, Pout O) ---
    # 3a. mouth_closed from master vs face_base
    mouth_closed = empty()
    # Orange beak has strong orange-red dominance (r - g > 48, r > 155, b < 110) + warm dark underside contact rim
    beak_box = (yy >= 488) & (yy <= 622) & (xx >= 286) & (xx <= 578)
    is_orange_m = (mr - mg > 38) & (mr > 130) & (mb < 120) & (diff_m > 30)
    m_mc = beak_box & is_orange_m
    mouth_closed[m_mc, :3] = master[m_mc, :3]
    mouth_closed[m_mc, 3] = np.clip(np.round((diff_m[m_mc] - 26.0) * 4.2), 0, 255).astype(np.uint8)

    # 3b. Open Quacking "A" Beak from Sheet 3 vs face_base -> cavity (mask), tongue (clipped), lip_open (orange beak rim)
    r3, g3, b3 = s3[:, :, 0].astype(np.float32), s3[:, :, 1].astype(np.float32), s3[:, :, 2].astype(np.float32)
    diff3 = np.sqrt((r3 - fr) ** 2 + (g3 - fg) ** 2 + (b3 - fb) ** 2)
    open_box = (yy >= 478) & (yy <= 668) & (xx >= 278) & (xx <= 586) & (diff3 > 34)
    # Classify inside open_box:
    # - Bright orange upper/lower beak rim: r > 155, g > 55, b < 95, (r - g) > 45 and not pinkish-purple tongue
    # - Deep dark coral-red cavity interior: r < 165, g < 72, b < 68
    # - Smooth pink tongue: r > 155, g > 65, b > 62, (b > 58) & (yy >= 565) & (abs(xx - 432) < 75)
    is_pink_tongue = open_box & (yy >= 562) & (yy <= 626) & (np.abs(xx - MID_X) <= 68) & (r3 > 160) & (b3 > 58) & (g3 > 64) & (r3 - b3 < 145)
    is_dark_cavity = open_box & (~is_pink_tongue) & (yy >= 534) & (yy <= 626) & (np.abs(xx - MID_X) <= 105) & (g3 < 72) & (r3 < 175)
    is_orange_rim = open_box & (~is_pink_tongue) & (~is_dark_cavity) & ((r3 - g3 > 32) | (diff3 > 65))

    mouth_cavity = empty()
    mouth_tongue = empty()
    mouth_lip_open = empty()
    # Cavity covers interior (dark cavity + tongue region + slight 4px rim underlap so zero crack!)
    in_cav = is_dark_cavity | is_pink_tongue
    mouth_cavity[in_cav, 0] = 115
    mouth_cavity[in_cav, 1] = 28
    mouth_cavity[in_cav, 2] = 24
    mouth_cavity[in_cav, 3] = 255
    # Fill actual dark cavity shading where dark cavity is
    mouth_cavity[is_dark_cavity, :3] = s3[is_dark_cavity, :3]
    # Tongue
    mouth_tongue[is_pink_tongue, :3] = s3[is_pink_tongue, :3]
    mouth_tongue[is_pink_tongue, 3] = 255
    # Orange beak rim
    mouth_lip_open[is_orange_rim, :3] = s3[is_orange_rim, :3]
    mouth_lip_open[is_orange_rim, 3] = np.clip(np.round((diff3[is_orange_rim] - 28.0) * 4.5), 0, 255).astype(np.uint8)

    # 3c. Compact Puckered Orange "O/U" Pout Beak from Sheet 4 vs face_base
    r4, g4, b4 = s4[:, :, 0].astype(np.float32), s4[:, :, 1].astype(np.float32), s4[:, :, 2].astype(np.float32)
    diff4 = np.sqrt((r4 - fr) ** 2 + (g4 - fg) ** 2 + (b4 - fb) ** 2)
    mouth_pout = empty()
    pout_box = (yy >= 484) & (yy <= 628) & (xx >= 348) & (xx <= 516) & (diff4 > 34)
    mouth_pout[pout_box, :3] = s4[pout_box, :3]
    mouth_pout[pout_box, 3] = np.clip(np.round((diff4[pout_box] - 28.0) * 4.5), 0, 255).astype(np.uint8)

    return {
        "brow_R": brow_r,
        "brow_L": brow_l,
        "eye_R": eye_r,
        "eye_L": eye_l,
        "mouth_closed": mouth_closed,
        "mouth_cavity": mouth_cavity,
        "mouth_tongue": mouth_tongue,
        "mouth_lip_open": mouth_lip_open,
        "mouth_pout": mouth_pout,
    }


def split_props(s5: np.ndarray, s6: np.ndarray):
    yy, xx = np.mgrid[0:H, 0:W]
    nz5 = s5[:, :, 3] > 0
    orange_hat, magnifier, shuriken = empty(), empty(), empty()
    m_hat = nz5 & (yy < 700)
    m_mag = nz5 & (yy >= 700) & (xx < MID_X)
    m_shu = nz5 & (yy >= 700) & (xx >= MID_X)
    orange_hat[m_hat] = s5[m_hat]
    magnifier[m_mag] = s5[m_mag]
    shuriken[m_shu] = s5[m_shu]
    # Shift blueberry hood upward by 18px so Qoduck's entire thick black eyebrow sits cleanly inside the face opening!
    blueberry_hat = empty()
    shift_y = 18
    blueberry_hat[:-shift_y, :] = s6[shift_y:, :]
    return orange_hat, blueberry_hat, magnifier, shuriken


def main():
    print("Loading 7 Nano Banana 3 Qoduck native RGBA sheets...")
    master = load_rgba("master_front.png")
    s1 = load_rgba("sheet1_clean_head_body.png")
    s2 = load_rgba("sheet2_tufts_wings.png")
    s3 = load_rgba("sheet3_expr_quack_happy.png")
    s4 = load_rgba("sheet4_expr_starry_pout.png")
    s5 = load_rgba("sheet5_orange_hood_props.png")
    s6 = load_rgba("sheet6_blueberry_hood.png")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    face_base, body_inner, neck_shadow = split_head_and_belly(s1)
    ahoge, arm_r, arm_l = split_tufts_and_wings(s2)
    feats = extract_facial_features(master, face_base, s3, s4)
    orange_hat, blueberry_hat, magnifier, shuriken = split_props(s5, s6)

    head_pivot = [432.0, 656.0]
    neck_pivot = [432.0, 684.0]
    eye_r_center = feats["eye_R"]["center"]
    eye_l_center = feats["eye_L"]["center"]
    mouth_center = [432.0, 556.0]

    part_specs = [
        # Wings tucked behind plush belly, then belly + webbed feet + soft contact shadow
        ("arm_R", "Right Fluffy Wing", "右毛绒小翅膀", "body", arm_r, [264.0, 696.0], 8, 10, None, True, 8),
        ("arm_L", "Left Fluffy Wing", "左毛绒小翅膀", "body", arm_l, [600.0, 696.0], 8, 10, None, True, 8),
        ("body_inner", "Plush Belly & Webbed Feet", "毛绒圆肚皮与橘色鸭掌", "body", body_inner, neck_pivot, 16, 32, None, True, 8),
        ("neck_shadow", "Head-Belly Contact Shadow", "头肚柔和投影", "body", neck_shadow, [432.0, 678.0], 8, 4, "body_inner", True, 6),

        # Head base & bouncy 3-tuft duck ahoge
        ("ahoge", "Bouncy 3-Tuft Crown Feathers", "头顶三根高弹呆毛", "hair", ahoge, [432.0, 224.0], 8, 8, None, True, 8),
        ("face_base", "Plush Yellow Duck Head (4x4 Bezier)", "羊毛毡圆脸底模（四阶贝塞尔）", "head", face_base, head_pivot, 16, 16, None, True, 8),

        # Glossy Black Bean Eyes (Stencil-clipped iris, jelly highlight, golden starry, happy ^ ^ closed)
        ("eye_R_sclera", "Right Eye Socket (Mask)", "右眼眶（蒙版）", "face", feats["eye_R"]["sclera"], eye_r_center, 8, 6, None, True, 6),
        ("eye_L_sclera", "Left Eye Socket (Mask)", "左眼眶（蒙版）", "face", feats["eye_L"]["sclera"], eye_l_center, 8, 6, None, True, 6),
        ("eye_R_iris", "Right Glossy Bean Eye", "右黑豆眼（视线跟随）", "face", feats["eye_R"]["iris"], eye_r_center, 6, 6, "eye_R_sclera", True, 6),
        ("eye_L_iris", "Left Glossy Bean Eye", "左黑豆眼（视线跟随）", "face", feats["eye_L"]["iris"], eye_l_center, 6, 6, "eye_L_sclera", True, 6),
        ("eye_R_highlight_main", "Right Specular Catchlight", "右眼果冻高光", "face", feats["eye_R"]["hl_main"], eye_r_center, 4, 4, "eye_R_sclera", True, 4),
        ("eye_L_highlight_main", "Left Specular Catchlight", "左眼果冻高光", "face", feats["eye_L"]["hl_main"], eye_l_center, 4, 4, "eye_L_sclera", True, 4),
        ("eye_R_starry", "Right Golden Starry Sparkle", "右眼金色星芒", "face", feats["eye_R"]["starry"], eye_r_center, 4, 4, "eye_R_sclera", True, 5),
        ("eye_L_starry", "Left Golden Starry Sparkle", "左眼金色星芒", "face", feats["eye_L"]["starry"], eye_l_center, 4, 4, "eye_L_sclera", True, 5),
        ("eye_R_closed", "Right Happy Closed Arc", "右眼微笑闭眼", "face", feats["eye_R"]["closed"], eye_r_center, 8, 4, None, True, 6),
        ("eye_L_closed", "Left Happy Closed Arc", "左眼微笑闭眼", "face", feats["eye_L"]["closed"], eye_l_center, 8, 4, None, True, 6),

        # Iconic Expressive Thick Black Eyebrows
        ("brow_R", "Right Signature Thick Brow", "右标志性浓黑粗眉", "face", feats["brow_R"], [374.0, 392.0], 8, 4, None, True, 6),
        ("brow_L", "Left Signature Thick Brow", "左标志性浓黑粗眉", "face", feats["brow_L"], [490.0, 392.0], 8, 4, None, True, 6),

        # Plump Animated Tangerine Duck Beak (Quack A, Pout O/U, Closed Bill)
        ("mouth_cavity", "Beak Interior Cavity (Mask)", "鸭嘴口腔内壁（蒙版）", "face", feats["mouth_cavity"], mouth_center, 8, 6, None, True, 6),
        ("mouth_tongue", "Cute Pink Duck Tongue", "粉嫩小鸭舌（蒙版裁剪）", "face", feats["mouth_tongue"], mouth_center, 6, 4, "mouth_cavity", True, 5),
        ("mouth_lip_open", "Open Quacking Orange Beak", "张嘴嘎嘎大鸭嘴（A/I/E）", "face", feats["mouth_lip_open"], mouth_center, 10, 8, None, True, 6),
        ("mouth_pout", "Puckered O/U Duck Beak", "嘟嘟小圆鸭嘴（O/U）", "face", feats["mouth_pout"], mouth_center, 8, 6, None, True, 6),
        ("mouth_closed", "Plump Closed Tangerine Beak", "闭合圆润橘色鸭嘴", "face", feats["mouth_closed"], mouth_center, 10, 6, None, True, 6),

        # 4 Toggleable Official Qoduck Props (Fruit Hoods + Debug Magnifier + Stealth Shuriken)
        ("prop_orange_hat", "Orange Fruit Hood", "🍊 橘子头套", "accessory", orange_hat, [432.0, 445.0], 12, 12, None, False, 8),
        ("prop_blueberry_hat", "Blueberry Felt Hood", "🫐 蓝莓头套", "accessory", blueberry_hat, [432.0, 445.0], 12, 12, None, False, 8),
        ("prop_magnifier_hand_R", "Debug Magnifying Glass", "🔍 查 Bug 放大镜", "accessory", magnifier, [190.0, 790.0], 8, 8, None, False, 8),
        ("prop_shuriken_hand_L", "Stealth Ninja Shuriken", "🥷 忍者手里剑", "accessory", shuriken, [675.0, 780.0], 8, 8, None, False, 8),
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
            "src": f"./characters/qoduck/parts/{pid}.png",
            "bounds": bounds,
            "visible": vis,
            "opacity": 1,
        }
        if clip_by:
            meta["clipBy"] = clip_by
        parts_meta.append(meta)

    rig = {
        "schema": 2,
        "modelName": "Q 达鸭 Qoduck · Commercial NB3 Live2D",
        "version": "1.0.0-nb3-native-rgba",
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

    # Crisp 256x256 portrait avatar (orange-hooded Qoduck preview or clean Qoduck face!)
    av_bg = Image.new("RGBA", (256, 256), (255, 246, 224, 255))
    av_crop = Image.fromarray(master[110:700, 137:727], "RGBA").resize((256, 256), Image.LANCZOS)
    av_bg.alpha_composite(av_crop)
    av_bg.save(OUT_DIR / "avatar.png")

    # 4-panel verification composite on dark slate bg
    pw, ph = W // 2, H // 2
    comp = Image.new("RGBA", (pw * 4, ph), (20, 26, 44, 255))

    def render_set(ids):
        c = empty()
        for pid in ids:
            alpha_over(c, layers_by_id[pid], 1.0)
        return Image.fromarray(c, "RGBA").resize((pw, ph), Image.LANCZOS)

    base = ["arm_R", "arm_L", "body_inner", "neck_shadow", "ahoge", "face_base"]
    open_eyes = ["eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris", "eye_R_highlight_main", "eye_L_highlight_main"]
    brows = ["brow_R", "brow_L"]

    p0 = render_set(base + open_eyes + brows + ["mouth_closed"])
    p1 = render_set(base + ["eye_R_closed", "eye_L_closed"] + brows + ["mouth_cavity", "mouth_tongue", "mouth_lip_open", "prop_orange_hat", "prop_magnifier_hand_R"])
    p2 = render_set(base + open_eyes + ["eye_R_starry", "eye_L_starry"] + brows + ["mouth_pout", "prop_blueberry_hat", "prop_shuriken_hand_L"])
    p3 = Image.fromarray(master, "RGBA").resize((pw, ph), Image.LANCZOS)

    for idx, panel in enumerate([p0, p1, p2, p3]):
        comp.alpha_composite(panel, (idx * pw, 0))
    comp.save(SRC / "verify_composite.png")

    print(f"SUCCESS: Emitted {len(parts_meta)} Qoduck Live2D parts + schema:2 rig.json + avatar.png to {OUT_DIR}")


if __name__ == "__main__":
    main()
