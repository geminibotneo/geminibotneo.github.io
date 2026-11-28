#!/usr/bin/env python3
"""
Growing & Regenerating Neural Cellular Automata (Mordvintsev et al., Distill 2020)
Self-contained GPU trainer for Google Colab T4 (`colab run --gpu T4 train_nca_colab.py`).

Trains 5 canonical 8,320-parameter NCAs (16 channels, 3x3 Sobel perception, 48->128->16):
  1. vessel_grow    : Growing only (no pool, no damage)       -> grows, then melts/explodes!
  2. vessel_persist : Persistent (Sample Pool, no damage)     -> stable forever, scars when cut!
  3. vessel_regen   : Regenerating (Pool + Wound Damage)      -> heals catastrophic bisection!
  4. nautilus_regen : Chambered Nautilus spiral (Regenerating)
  5. scarab_regen   : Pollia-Blue Jewel Scarab (Regenerating)

Outputs a compact gzip+base64 JSON bundle between ===BEGIN_PAYLOAD=== and ===END_PAYLOAD===
containing float16-verified weights, targets, training curves, and quantitative regeneration tests.
"""
import argparse
import base64
import gzip
import json
import math
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 48
SS = 8
CHANNELS = 16
HIDDEN = 128
FIRE_RATE = 0.5


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Procedural 48x48 Premultiplied-Alpha Target Organisms
# ---------------------------------------------------------------------------

def ss_canvas():
    return Image.new("RGBA", (SIZE * SS, SIZE * SS), (0, 0, 0, 0))


def downsample(img):
    small = img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    a = arr[..., 3:4]
    a = np.where(a < 0.05, 0.0, a)
    rgb = arr[..., :3] * a
    return np.concatenate([rgb, a], axis=-1)


def make_vessel():
    img = ss_canvas()
    d = ImageDraw.Draw(img)
    cx, cy = SIZE * SS / 2, SIZE * SS / 2
    scale = 17.5 * SS
    def pt(x, y):
        return (cx + x * scale, cy + y * scale)

    for sgn in (-1, 1):
        horn = [
            pt(sgn * 0.18, -0.22), pt(sgn * 0.42, -0.45), pt(sgn * 0.56, -0.78),
            pt(sgn * 0.40, -0.98), pt(sgn * 0.25, -0.82), pt(sgn * 0.30, -0.58),
            pt(sgn * 0.12, -0.35),
        ]
        d.polygon(horn, fill=(232, 226, 214, 255))
        horn_hi = [
            pt(sgn * 0.25, -0.32), pt(sgn * 0.46, -0.56), pt(sgn * 0.50, -0.80),
            pt(sgn * 0.40, -0.93), pt(sgn * 0.35, -0.74), pt(sgn * 0.36, -0.54),
        ]
        d.polygon(horn_hi, fill=(248, 245, 238, 255))

    cloak = [
        pt(-0.46, 0.48), pt(-0.62, 0.86), pt(-0.24, 0.78), pt(0.0, 0.94),
        pt(0.24, 0.78), pt(0.62, 0.86), pt(0.46, 0.48),
    ]
    d.polygon(cloak, fill=(44, 52, 74, 255))
    cloak_hi = [
        pt(-0.34, 0.54), pt(-0.40, 0.78), pt(0.0, 0.86),
        pt(0.40, 0.78), pt(0.34, 0.54),
    ]
    d.polygon(cloak_hi, fill=(68, 82, 112, 255))

    mask_pts = []
    for i in range(64):
        th = 2 * math.pi * i / 64
        rx = 0.60 * (1.0 - 0.12 * max(0.0, math.sin(th)))
        mask_pts.append(pt(rx * math.cos(th), 0.08 + 0.52 * math.sin(th)))
    d.polygon(mask_pts, fill=(228, 222, 210, 255))

    face_pts = []
    for i in range(64):
        th = 2 * math.pi * i / 64
        rx = 0.50 * (1.0 - 0.12 * max(0.0, math.sin(th)))
        face_pts.append(pt(rx * math.cos(th), 0.04 + 0.44 * math.sin(th)))
    d.polygon(face_pts, fill=(248, 246, 240, 255))

    for sgn in (-1, 1):
        eye_pts = [pt(sgn * 0.24 + 0.135 * math.cos(2 * math.pi * i / 32),
                      0.12 + 0.175 * math.sin(2 * math.pi * i / 32)) for i in range(32)]
        d.polygon(eye_pts, fill=(14, 18, 28, 255))
        gx, gy = pt(sgn * 0.21, 0.06)
        r = 0.032 * scale
        d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=(138, 212, 255, 255))

    gem = [pt(0.0, -0.28), pt(0.11, -0.14), pt(0.0, 0.00), pt(-0.11, -0.14)]
    d.polygon(gem, fill=(46, 174, 214, 255))
    gem_in = [pt(0.0, -0.22), pt(0.055, -0.14), pt(0.0, -0.06), pt(-0.055, -0.14)]
    d.polygon(gem_in, fill=(184, 244, 255, 255))
    return downsample(img)


def make_nautilus():
    H = SIZE * SS
    yy, xx = np.mgrid[0:H, 0:H].astype(np.float32)
    cx = H * 0.54
    cy = H * 0.45
    dx = (xx - cx) / (H * 0.43)
    dy = (yy - cy) / (H * 0.43)
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    b = math.log(2.75) / (2 * math.pi)
    a = 0.088
    theta_max = 2.0 * math.pi * 2.48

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

        chamber_phase = (th / (2 * math.pi / 13.0) - 0.55 * (1.0 - u) ** 1.4) % 1.0
        septum = np.exp(-((np.minimum(chamber_phase, 1.0 - chamber_phase)) / 0.07) ** 2)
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
    return downsample(Image.fromarray((rgba * 255).astype(np.uint8)))


def make_scarab():
    img = ss_canvas()
    d = ImageDraw.Draw(img)
    cx, cy = SIZE * SS / 2, SIZE * SS / 2
    scale = 17.5 * SS
    def pt(x, y):
        return (cx + x * scale, cy + y * scale)

    leg_col = (206, 160, 64, 255)
    leg_w = int(0.115 * scale)
    for sgn in (-1, 1):
        d.line([pt(sgn * 0.22, -0.32), pt(sgn * 0.60, -0.50), pt(sgn * 0.70, -0.76)], fill=leg_col, width=leg_w, joint="curve")
        d.line([pt(sgn * 0.40, 0.02), pt(sgn * 0.76, -0.04), pt(sgn * 0.86, 0.18)], fill=leg_col, width=leg_w, joint="curve")
        d.line([pt(sgn * 0.34, 0.36), pt(sgn * 0.74, 0.52), pt(sgn * 0.66, 0.84)], fill=leg_col, width=leg_w, joint="curve")
        d.line([pt(sgn * 0.12, -0.60), pt(sgn * 0.29, -0.80), pt(sgn * 0.42, -0.90)], fill=(242, 204, 96, 255), width=int(0.085 * scale), joint="curve")

    head = [pt(-0.24, -0.46), pt(-0.18, -0.70), pt(0.0, -0.76), pt(0.18, -0.70), pt(0.24, -0.46)]
    d.polygon(head, fill=(42, 168, 152, 255))

    pron = [pt(0.46 * math.cos(2 * math.pi * i / 48), -0.30 + 0.24 * math.sin(2 * math.pi * i / 48)) for i in range(48)]
    d.polygon(pron, fill=(214, 174, 72, 255))
    pron_in = [pt(0.39 * math.cos(2 * math.pi * i / 48), -0.30 + 0.19 * math.sin(2 * math.pi * i / 48)) for i in range(48)]
    d.polygon(pron_in, fill=(28, 154, 176, 255))

    elytra = [pt(0.52 * math.cos(2 * math.pi * i / 64) * (1.0 - 0.14 * max(0.0, math.sin(2 * math.pi * i / 64))),
                 0.24 + 0.56 * math.sin(2 * math.pi * i / 64)) for i in range(64)]
    d.polygon(elytra, fill=(22, 68, 184, 255))

    for sgn in (-1, 1):
        wing = [pt(sgn * 0.24 + 0.20 * math.cos(2 * math.pi * i / 48),
                   0.22 + 0.42 * math.sin(2 * math.pi * i / 48)) for i in range(48)]
        d.polygon(wing, fill=(38, 128, 242, 255))
        spec = [pt(sgn * 0.24 + 0.10 * math.cos(2 * math.pi * i / 32),
                   0.12 + 0.24 * math.sin(2 * math.pi * i / 32)) for i in range(32)]
        d.polygon(spec, fill=(116, 218, 255, 255))

    d.line([pt(0.0, -0.14), pt(0.0, 0.79)], fill=(14, 24, 62, 255), width=int(0.05 * scale))
    scut = [pt(-0.14, -0.18), pt(0.14, -0.18), pt(0.0, 0.04)]
    d.polygon(scut, fill=(244, 206, 94, 255))
    return downsample(img)


# ---------------------------------------------------------------------------
# Canonical Mordvintsev et al. (2020) Growing NCA Architecture
# ---------------------------------------------------------------------------

class GrowingNCA(nn.Module):
    def __init__(self, channels=CHANNELS, hidden=HIDDEN, fire_rate=FIRE_RATE):
        super().__init__()
        self.channels = channels
        self.hidden = hidden
        self.fire_rate = fire_rate

        ident = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        dx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        dy = dx.T.contiguous()
        # Stack as (3*C, 1, 3, 3) depthwise filter grouped by channel: [id_0, dx_0, dy_0, ...]
        # Wait: cleaner & faster to store [id_all, dx_all, dy_all] -> (48, H, W)
        k_id = ident.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        k_dx = dx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        k_dy = dy.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        self.register_buffer("k_dx", k_dx)
        self.register_buffer("k_dy", k_dy)

        self.fc1 = nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def get_living_mask(self, x):
        return F.max_pool2d(x[:, 3:4], kernel_size=3, stride=1, padding=1) > 0.1

    def perceive(self, x):
        gx = F.conv2d(x, self.k_dx, padding=1, groups=self.channels)
        gy = F.conv2d(x, self.k_dy, padding=1, groups=self.channels)
        return torch.cat([x, gx, gy], dim=1)

    def step(self, x, fire_rate=None):
        pre_life = self.get_living_mask(x)
        y = self.perceive(x)
        dx = self.fc2(F.relu(self.fc1(y)))
        fr = self.fire_rate if fire_rate is None else fire_rate
        if fr < 1.0:
            mask = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) <= fr).to(x.dtype)
            x = x + dx * mask
        else:
            x = x + dx
        post_life = self.get_living_mask(x)
        life = (pre_life & post_life).to(x.dtype)
        return x * life

    def forward(self, x, steps=64):
        for _ in range(steps):
            x = self.step(x)
        return x


def make_seed(device, batch=1):
    seed = torch.zeros((batch, CHANNELS, SIZE, SIZE), device=device)
    seed[:, 3:, SIZE // 2, SIZE // 2] = 1.0
    return seed


def make_damage_masks(n, device):
    """Mix of circular wound punches and catastrophic half-plane slices."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, SIZE, device=device),
        torch.linspace(-1.0, 1.0, SIZE, device=device),
        indexing="ij",
    )
    masks = []
    for i in range(n):
        if i % 3 == 2:
            # Random half-plane bisection passing near center
            ang = float(np.random.uniform(0, 2 * math.pi))
            offset = float(np.random.uniform(-0.18, 0.18))
            keep = (xx * math.cos(ang) + yy * math.sin(ang) > offset).float()
        else:
            # Random circular wound hole
            cx = float(np.random.uniform(-0.48, 0.48))
            cy = float(np.random.uniform(-0.48, 0.48))
            r = float(np.random.uniform(0.18, 0.46))
            keep = (((xx - cx) ** 2 + (yy - cy) ** 2) > (r ** 2)).float()
        masks.append(keep)
    return torch.stack(masks, dim=0).unsqueeze(1)  # (n, 1, H, W)


def psnr_from_mse(mse):
    return float(-10.0 * math.log10(max(mse, 1e-10)))


@torch.no_grad()
def evaluate_model(model, target_t, device):
    """Evaluate growth (t=80), long-term homeostasis (t=400), and 50% bisection healing (t=80->200)."""
    model.eval()
    torch.manual_seed(123)
    x = make_seed(device, batch=1)
    for _ in range(80):
        x = model.step(x)
    mse_80 = float(F.mse_loss(x[:, :4], target_t).item())

    # Long-term homeostasis test (continue to t=400)
    x_long = x.clone()
    for _ in range(320):
        x_long = model.step(x_long)
    mse_400 = float(F.mse_loss(x_long[:, :4], target_t).item())
    max_abs_400 = float(x_long.abs().max().item())

    # Catastrophic left-half bisection at t=80, then heal 120 steps
    x_cut = x.clone()
    x_cut[:, :, :, : SIZE // 2] = 0.0
    mse_cut_before = float(F.mse_loss(x_cut[:, :4], target_t).item())
    for _ in range(120):
        x_cut = model.step(x_cut)
    mse_cut_healed = float(F.mse_loss(x_cut[:, :4], target_t).item())

    # Catastrophic bottom-half bisection at t=80, then heal 120 steps
    x_cut2 = x.clone()
    x_cut2[:, :, SIZE // 2 :, :] = 0.0
    for _ in range(120):
        x_cut2 = model.step(x_cut2)
    mse_cut_bottom = float(F.mse_loss(x_cut2[:, :4], target_t).item())

    return {
        "mse_t80": round(mse_80, 6),
        "psnr_t80": round(psnr_from_mse(mse_80), 2),
        "mse_t400": round(mse_400, 6),
        "psnr_t400": round(psnr_from_mse(mse_400), 2),
        "max_abs_t400": round(max_abs_400, 3),
        "mse_bisect_immediate": round(mse_cut_before, 6),
        "mse_bisect_left_healed": round(mse_cut_healed, 6),
        "psnr_bisect_left_healed": round(psnr_from_mse(mse_cut_healed), 2),
        "mse_bisect_bottom_healed": round(mse_cut_bottom, 6),
        "psnr_bisect_bottom_healed": round(psnr_from_mse(mse_cut_bottom), 2),
    }


def train_one(name, target_np, regime, steps, device, batch_size=8, pool_size=1024):
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    target_t = torch.from_numpy(target_np).permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 4, H, W)
    model = GrowingNCA().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(steps * 0.55), int(steps * 0.82)], gamma=0.25
    )

    use_pool = regime in ("persist", "regen")
    use_damage = regime == "regen"

    if use_pool:
        pool = make_seed(device, batch=pool_size)

    loss_history = []
    for step in range(1, steps + 1):
        if use_pool:
            idx = np.random.choice(pool_size, batch_size, replace=False)
            x = pool[idx].clone()
            with torch.no_grad():
                per_sample_loss = ((x[:, :4] - target_t) ** 2).mean(dim=(1, 2, 3))
                order = torch.argsort(per_sample_loss, descending=True)
                idx = idx[order.cpu().numpy()]
                x = x[order]
            # Replace highest-loss state with fresh single-pixel seed
            x[0] = make_seed(device, batch=1)[0]
            # Damage 3 lowest-loss (healthiest) organisms in regenerating regime
            if use_damage:
                dmask = make_damage_masks(3, device)
                x[-3:] = x[-3:] * dmask
        else:
            x = make_seed(device, batch=batch_size)

        n_ca = int(np.random.randint(64, 96))
        x = model(x, steps=n_ca)

        rgba_loss = F.mse_loss(x[:, :4], target_t.expand(batch_size, -1, -1, -1))
        overflow = ((x[:, 4:] - x[:, 4:].clamp(-4.0, 4.0)) ** 2).mean()
        loss = rgba_loss + 0.05 * overflow

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(p.grad.norm() + 1e-8)
        optimizer.step()
        scheduler.step()

        if use_pool:
            pool[idx] = x.detach()

        if step == 1 or step % 100 == 0 or step == steps:
            loss_history.append([step, round(float(rgba_loss.item()), 6)])
            elapsed = time.time() - t0
            log(
                f"[{name:15s}] step {step:4d}/{steps} | "
                f"mse={rgba_loss.item():.5f} (PSNR {psnr_from_mse(rgba_loss.item()):5.2f} dB) | "
                f"lr={scheduler.get_last_lr()[0]:.1e} | {elapsed:5.1f}s"
            )

    eval_fp32 = evaluate_model(model, target_t, device)

    # Export float16 weights & verify quantized parity directly on GPU!
    w1_f16 = model.fc1.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float16)  # (128, 48)
    b1_f16 = model.fc1.bias.detach().cpu().numpy().astype(np.float16)                            # (128,)
    w2_f16 = model.fc2.weight.detach().squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float16)  # (16, 128)

    with torch.no_grad():
        model.fc1.weight.copy_(torch.from_numpy(w1_f16.astype(np.float32)).view_as(model.fc1.weight).to(device))
        model.fc1.bias.copy_(torch.from_numpy(b1_f16.astype(np.float32)).to(device))
        model.fc2.weight.copy_(torch.from_numpy(w2_f16.astype(np.float32)).view_as(model.fc2.weight).to(device))
    eval_f16 = evaluate_model(model, target_t, device)

    log(
        f"  -> {name} DONE in {time.time()-t0:.1f}s | "
        f"t80={eval_f16['psnr_t80']}dB | t400={eval_f16['psnr_t400']}dB | "
        f"bisect_L={eval_f16['psnr_bisect_left_healed']}dB | bisect_B={eval_f16['psnr_bisect_bottom_healed']}dB"
    )

    return {
        "name": name,
        "regime": regime,
        "steps": steps,
        "train_seconds": round(time.time() - t0, 2),
        "loss_history": loss_history,
        "eval_fp32": eval_fp32,
        "eval_f16": eval_f16,
        "w1_f16_b64": base64.b64encode(w1_f16.tobytes()).decode("ascii"),
        "b1_f16_b64": base64.b64encode(b1_f16.tobytes()).decode("ascii"),
        "w2_f16_b64": base64.b64encode(w2_f16.tobytes()).decode("ascii"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Fast 2-step CPU smoke test")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    log(f"Device: {device} ({gpu_name}) | PyTorch {torch.__version__}")

    targets = {
        "vessel": make_vessel(),
        "nautilus": make_nautilus(),
        "scarab": make_scarab(),
    }

    if args.dry_run:
        plan = [("vessel_regen", "vessel", "regen", 3)]
    else:
        plan = [
            ("vessel_grow",    "vessel",   "grow",    900),
            ("vessel_persist", "vessel",   "persist", 1600),
            ("vessel_regen",   "vessel",   "regen",   2500),
            ("nautilus_regen", "nautilus", "regen",   2500),
            ("scarab_regen",   "scarab",   "regen",   2500),
        ]

    t_all = time.time()
    models_out = {}
    for model_name, target_key, regime, n_steps in plan:
        models_out[model_name] = train_one(
            model_name, targets[target_key], regime, n_steps, device,
            batch_size=4 if args.dry_run else 8,
            pool_size=16 if args.dry_run else 1024,
        )

    targets_out = {
        k: base64.b64encode((np.clip(v, 0, 1) * 255).round().astype(np.uint8).tobytes()).decode("ascii")
        for k, v in targets.items()
    }

    bundle = {
        "meta": {
            "architecture": "Mordvintsev2020-GrowingNCA",
            "grid_size": SIZE,
            "channels": CHANNELS,
            "hidden": HIDDEN,
            "fire_rate": FIRE_RATE,
            "params_per_model": CHANNELS * 3 * HIDDEN + HIDDEN + HIDDEN * CHANNELS,
            "gpu": gpu_name,
            "total_seconds": round(time.time() - t_all, 2),
        },
        "targets_rgba_u8_b64": targets_out,
        "models": models_out,
    }

    raw = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    comp = gzip.compress(raw, compresslevel=9)
    b64 = base64.b64encode(comp).decode("ascii")
    log(f"ALL DONE in {time.time() - t_all:.1f}s | payload raw={len(raw)}B gz={len(comp)}B b64={len(b64)}B")
    print("===BEGIN_PAYLOAD===")
    print(b64)
    print("===END_PAYLOAD===")


if __name__ == "__main__":
    main()
