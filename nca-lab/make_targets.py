#!/usr/bin/env python3
"""Generate crisp 48x48 premultiplied-alpha biological & mythic target sprites for Growing NCA."""
import math
import numpy as np
from PIL import Image, ImageDraw

SIZE = 48
SS = 8  # 8x supersampling for crisp anti-aliased silhouettes


def ss_canvas():
    return Image.new("RGBA", (SIZE * SS, SIZE * SS), (0, 0, 0, 0))


def downsample(img):
    small = img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    # Clean faint alpha fringe (<0.05 -> 0) so alive mask boundary is crisp
    a = arr[..., 3:4]
    a = np.where(a < 0.05, 0.0, a)
    rgb = arr[..., :3] * a  # premultiplied alpha
    return np.concatenate([rgb, a], axis=-1)


def make_vessel():
    """Pale carved Vessel Mask (Hollow Knight-inspired horned mask with void eyes & soul gem)."""
    img = ss_canvas()
    d = ImageDraw.Draw(img)
    cx, cy = SIZE * SS / 2, SIZE * SS / 2

    # Helper to transform normalized [-1, 1] coords into 36x36 inner region
    scale = 17.5 * SS
    def pt(x, y):
        return (cx + x * scale, cy + y * scale)

    # Twin curved horns (pale warm ivory with soft inner bone shadow)
    for sgn in (-1, 1):
        # Outer horn silhouette
        horn = [
            pt(sgn * 0.18, -0.22),
            pt(sgn * 0.42, -0.45),
            pt(sgn * 0.56, -0.78),
            pt(sgn * 0.40, -0.98),
            pt(sgn * 0.25, -0.82),
            pt(sgn * 0.30, -0.58),
            pt(sgn * 0.12, -0.35),
        ]
        d.polygon(horn, fill=(232, 226, 214, 255))
        # Subtle warm shadow along inner curve of horn
        horn_hi = [
            pt(sgn * 0.25, -0.32),
            pt(sgn * 0.46, -0.56),
            pt(sgn * 0.50, -0.80),
            pt(sgn * 0.40, -0.93),
            pt(sgn * 0.35, -0.74),
            pt(sgn * 0.36, -0.54),
        ]
        d.polygon(horn_hi, fill=(248, 245, 238, 255))

    # Dark tattered cloak / collar base under mask
    cloak = [
        pt(-0.46, 0.48),
        pt(-0.62, 0.86),
        pt(-0.24, 0.78),
        pt(0.0, 0.94),
        pt(0.24, 0.78),
        pt(0.62, 0.86),
        pt(0.46, 0.48),
    ]
    d.polygon(cloak, fill=(44, 52, 74, 255))
    cloak_hi = [
        pt(-0.34, 0.54),
        pt(-0.40, 0.78),
        pt(0.0, 0.86),
        pt(0.40, 0.78),
        pt(0.34, 0.54),
    ]
    d.polygon(cloak_hi, fill=(68, 82, 112, 255))

    # Main carved ivory skull-mask (rounded oval with slight chin taper)
    mask_pts = []
    for i in range(64):
        th = 2 * math.pi * i / 64
        rx = 0.60 * (1.0 - 0.12 * max(0.0, math.sin(th)))
        ry = 0.52
        x = rx * math.cos(th)
        y = 0.08 + ry * math.sin(th)
        mask_pts.append(pt(x, y))
    d.polygon(mask_pts, fill=(228, 222, 210, 255))

    # Inner brighter ivory face highlight
    face_pts = []
    for i in range(64):
        th = 2 * math.pi * i / 64
        rx = 0.50 * (1.0 - 0.12 * max(0.0, math.sin(th)))
        ry = 0.44
        x = rx * math.cos(th)
        y = 0.04 + ry * math.sin(th)
        face_pts.append(pt(x, y))
    d.polygon(face_pts, fill=(248, 246, 240, 255))

    # Deep hollow void eye sockets
    for sgn in (-1, 1):
        eye_pts = []
        for i in range(32):
            th = 2 * math.pi * i / 32
            ex = sgn * 0.24 + 0.135 * math.cos(th)
            ey = 0.12 + 0.175 * math.sin(th)
            eye_pts.append(pt(ex, ey))
        d.polygon(eye_pts, fill=(14, 18, 28, 255))
        # Tiny pale soul glint inside each eye
        gx, gy = pt(sgn * 0.21, 0.06)
        r = 0.032 * scale
        d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=(138, 212, 255, 255))

    # Glowing azure-teal soul diamond on the brow
    gem = [pt(0.0, -0.28), pt(0.11, -0.14), pt(0.0, 0.00), pt(-0.11, -0.14)]
    d.polygon(gem, fill=(46, 174, 214, 255))
    gem_in = [pt(0.0, -0.22), pt(0.055, -0.14), pt(0.0, -0.06), pt(-0.055, -0.14)]
    d.polygon(gem_in, fill=(184, 244, 255, 255))

    return downsample(img)


def make_nautilus():
    """Logarithmic golden-spiral Chambered Nautilus shell with pearlescent septa & burnt-sienna stripes."""
    H = SIZE * SS
    yy, xx = np.mgrid[0:H, 0:H].astype(np.float32)
    cx = H * 0.54
    cy = H * 0.45
    dx = (xx - cx) / (H * 0.43)
    dy = (yy - cy) / (H * 0.43)
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)  # [-pi, pi]

    # Logarithmic spiral r(theta) = a * exp(b * theta)
    # Growth factor per full turn ~ 2.75 -> b = ln(2.75)/(2*pi)
    b = math.log(2.75) / (2 * math.pi)
    a = 0.088
    theta_max = 2.0 * math.pi * 2.48  # 2.48 turns (fills ~38x38 cleanly)

    rgba = np.zeros((H, H, 4), dtype=np.float32)
    inside = np.zeros((H, H), dtype=bool)
    col_r = np.zeros((H, H), dtype=np.float32)
    col_g = np.zeros((H, H), dtype=np.float32)
    col_b = np.zeros((H, H), dtype=np.float32)

    for k in range(4):
        th = ang + 2 * math.pi * k
        valid_th = (th >= 0.0) & (th <= theta_max)
        r_outer = a * np.exp(b * np.clip(th, -10, theta_max))
        r_inner = r_outer / 2.75
        mask = valid_th & (r >= r_inner * 0.85) & (r <= r_outer)

        u = np.clip((r - r_inner) / np.maximum(r_outer - r_inner, 1e-5), 0.0, 1.0)

        # Chamber septa (curved logarithmic partitions)
        chamber_phase = (th / (2 * math.pi / 13.0) - 0.55 * (1.0 - u) ** 1.4) % 1.0
        septum = np.exp(-((np.minimum(chamber_phase, 1.0 - chamber_phase)) / 0.07) ** 2)

        # Organic burnt-sienna tiger flame stripes on outer half of whorl
        stripe_wave = np.sin(th * 9.0 + 1.8 * u)
        stripe = np.clip((stripe_wave - 0.15) * 2.2, 0.0, 1.0) * np.clip((u - 0.16) / 0.55, 0.0, 1.0)

        shade = 0.74 + 0.28 * np.sin(u * math.pi)
        sr = (0.96 * (1 - 0.42 * stripe) + 0.02) * shade
        sg = (0.87 * (1 - 0.62 * stripe) + 0.02) * shade
        sb = (0.71 * (1 - 0.78 * stripe) + 0.04) * shade

        rim = np.exp(-((1.0 - u) / 0.06) ** 2)
        dark = np.clip(0.55 * septum + 0.75 * rim, 0.0, 0.85)
        sr = sr * (1 - dark) + 0.24 * dark
        sg = sg * (1 - dark) + 0.12 * dark
        sb = sb * (1 - dark) + 0.07 * dark

        ap = np.clip((th - (theta_max - 0.30)) / 0.30, 0.0, 1.0)
        if np.any(ap > 0):
            sr = sr * (1 - 0.68 * ap) + 0.09 * (0.68 * ap)
            sg = sg * (1 - 0.68 * ap) + 0.16 * (0.68 * ap)
            sb = sb * (1 - 0.68 * ap) + 0.25 * (0.68 * ap)

        col_r = np.where(mask, sr, col_r)
        col_g = np.where(mask, sg, col_g)
        col_b = np.where(mask, sb, col_b)
        inside |= mask

    umb = r < 0.12
    col_r = np.where(umb, 0.20, col_r)
    col_g = np.where(umb, 0.10, col_g)
    col_b = np.where(umb, 0.06, col_b)
    inside |= umb

    rgba[..., 0] = np.clip(col_r, 0, 1)
    rgba[..., 1] = np.clip(col_g, 0, 1)
    rgba[..., 2] = np.clip(col_b, 0, 1)
    rgba[..., 3] = inside.astype(np.float32)

    img = Image.fromarray((rgba * 255).astype(np.uint8), mode="RGBA")
    return downsample(img)


def make_scarab():
    """Iridescent Pollia-Blue & Gold Jewel Scarab Beetle (structural photonics + symmetry)."""
    img = ss_canvas()
    d = ImageDraw.Draw(img)
    cx, cy = SIZE * SS / 2, SIZE * SS / 2
    scale = 17.5 * SS

    def pt(x, y):
        return (cx + x * scale, cy + y * scale)

    # Six symmetrical curved legs (sturdier width so 3x3 NCA grows them cleanly)
    leg_col = (206, 160, 64, 255)
    leg_w = int(0.115 * scale)
    for sgn in (-1, 1):
        d.line([pt(sgn * 0.22, -0.32), pt(sgn * 0.60, -0.50), pt(sgn * 0.70, -0.76)], fill=leg_col, width=leg_w, joint="curve")
        d.line([pt(sgn * 0.40, 0.02), pt(sgn * 0.76, -0.04), pt(sgn * 0.86, 0.18)], fill=leg_col, width=leg_w, joint="curve")
        d.line([pt(sgn * 0.34, 0.36), pt(sgn * 0.74, 0.52), pt(sgn * 0.66, 0.84)], fill=leg_col, width=leg_w, joint="curve")
        d.line([pt(sgn * 0.12, -0.60), pt(sgn * 0.29, -0.80), pt(sgn * 0.42, -0.90)], fill=(242, 204, 96, 255), width=int(0.085 * scale), joint="curve")

    # Head shield (clypeus) — warm metallic gold-emerald
    head = [pt(-0.24, -0.46), pt(-0.18, -0.70), pt(0.0, -0.76), pt(0.18, -0.70), pt(0.24, -0.46)]
    d.polygon(head, fill=(42, 168, 152, 255))

    # Pronotum (thorax shield) — bright gold-rimmed teal-emerald
    pron = []
    for i in range(48):
        th = 2 * math.pi * i / 48
        x = 0.46 * math.cos(th)
        y = -0.30 + 0.24 * math.sin(th)
        pron.append(pt(x, y))
    d.polygon(pron, fill=(214, 174, 72, 255))
    pron_in = []
    for i in range(48):
        th = 2 * math.pi * i / 48
        x = 0.39 * math.cos(th)
        y = -0.30 + 0.19 * math.sin(th)
        pron_in.append(pt(x, y))
    d.polygon(pron_in, fill=(28, 154, 176, 255))

    # Elytra (iridescent Pollia-blue domed wing cases)
    elytra_out = []
    for i in range(64):
        th = 2 * math.pi * i / 64
        x = 0.52 * math.cos(th) * (1.0 - 0.14 * max(0.0, math.sin(th)))
        y = 0.24 + 0.56 * math.sin(th)
        elytra_out.append(pt(x, y))
    d.polygon(elytra_out, fill=(22, 68, 184, 255))

    # Bright structural cobalt-cyan dome highlight on left & right elytra
    for sgn in (-1, 1):
        wing = []
        for i in range(48):
            th = 2 * math.pi * i / 48
            x = sgn * 0.24 + 0.20 * math.cos(th)
            y = 0.22 + 0.42 * math.sin(th)
            wing.append(pt(x, y))
        d.polygon(wing, fill=(38, 128, 242, 255))
        spec = []
        for i in range(32):
            th = 2 * math.pi * i / 32
            x = sgn * 0.24 + 0.10 * math.cos(th)
            y = 0.12 + 0.24 * math.sin(th)
            spec.append(pt(x, y))
        d.polygon(spec, fill=(116, 218, 255, 255))

    # Golden scutellum triangle & dark central wing suture
    d.line([pt(0.0, -0.14), pt(0.0, 0.79)], fill=(14, 24, 62, 255), width=int(0.05 * scale))
    scut = [pt(-0.14, -0.18), pt(0.14, -0.18), pt(0.0, 0.04)]
    d.polygon(scut, fill=(244, 206, 94, 255))

    return downsample(img)


def save_preview(targets, out_path):
    """Save enlarged 4x contact sheet on warm dark slate background for visual inspection."""
    bg = np.array([0.08, 0.10, 0.14], dtype=np.float32)
    tiles = []
    for name, arr in targets.items():
        rgb = arr[..., :3] + (1.0 - arr[..., 3:4]) * bg
        rgb8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        tile = Image.fromarray(rgb8).resize((SIZE * 5, SIZE * 5), Image.Resampling.NEAREST)
        tiles.append(tile)
    sheet = Image.new("RGB", (SIZE * 5 * len(tiles) + 24 * (len(tiles) + 1), SIZE * 5 + 48), (18, 22, 30))
    for i, t in enumerate(tiles):
        sheet.paste(t, (24 + i * (SIZE * 5 + 24), 24))
    sheet.save(out_path)


if __name__ == "__main__":
    targets = {
        "vessel": make_vessel(),
        "nautilus": make_nautilus(),
        "scarab": make_scarab(),
    }
    for k, v in targets.items():
        alive = int((v[..., 3] > 0.1).sum())
        print(f"{k:10s}: shape={v.shape}, alive_px={alive}/{SIZE*SIZE} ({100*alive/(SIZE*SIZE):.1f}%)")
    save_preview(targets, "/home/agent/projects/nca-lab/targets_preview.png")
    print("Saved /home/agent/projects/nca-lab/targets_preview.png")
