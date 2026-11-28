#!/usr/bin/env python3
"""Unpack Colab T4 NCA training bundle, verify pure-NumPy inference parity, and render contact sheets."""
import base64
import gzip
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/home/agent/projects/nca-lab")
PAYLOAD_PATH = ROOT / "colab_payload.txt"
OUT_JSON = ROOT / "nca_models.json"


def load_bundle():
    text = PAYLOAD_PATH.read_text()
    start = text.index("===BEGIN_PAYLOAD===") + len("===BEGIN_PAYLOAD===")
    end = text.index("===END_PAYLOAD===")
    b64 = "".join(text[start:end].split())
    raw = gzip.decompress(base64.b64decode(b64))
    return json.loads(raw.decode("utf-8"))


def decode_weights(m):
    w1 = np.frombuffer(base64.b64decode(m["w1_f16_b64"]), dtype=np.float16).astype(np.float32).reshape(128, 48)
    b1 = np.frombuffer(base64.b64decode(m["b1_f16_b64"]), dtype=np.float16).astype(np.float32).reshape(128)
    w2 = np.frombuffer(base64.b64decode(m["w2_f16_b64"]), dtype=np.float16).astype(np.float32).reshape(16, 128)
    return w1, b1, w2


def decode_target(b64_str, size=48):
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8).astype(np.float32) / 255.0
    return arr.reshape(size, size, 4)


def make_seed(size=48, ch=16):
    x = np.zeros((size, size, ch), dtype=np.float32)
    x[size // 2, size // 2, 3:] = 1.0
    return x


def alive_mask(x):
    # 3x3 max pool over alpha channel > 0.1 with zero padding
    a = x[..., 3]
    p = np.pad(a, 1, mode="constant", constant_values=0.0)
    mx = np.maximum.reduce([
        p[0:-2, 0:-2], p[0:-2, 1:-1], p[0:-2, 2:],
        p[1:-1, 0:-2], p[1:-1, 1:-1], p[1:-1, 2:],
        p[2:,   0:-2], p[2:,   1:-1], p[2:,   2:],
    ])
    return mx > 0.1


def nca_step(x, w1, b1, w2, rng, fire_rate=0.5):
    pre = alive_mask(x)
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    gx = (
        -p[0:-2, 0:-2] + p[0:-2, 2:]
        - 2.0 * p[1:-1, 0:-2] + 2.0 * p[1:-1, 2:]
        - p[2:, 0:-2] + p[2:, 2:]
    ) / 8.0
    gy = (
        -p[0:-2, 0:-2] - 2.0 * p[0:-2, 1:-1] - p[0:-2, 2:]
        + p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) / 8.0
    perc = np.concatenate([x, gx, gy], axis=-1)  # (H, W, 48)
    h = np.maximum(0.0, perc @ w1.T + b1)        # (H, W, 128)
    dx = h @ w2.T                                # (H, W, 16)
    mask = (rng.random((x.shape[0], x.shape[1], 1)) <= fire_rate).astype(np.float32)
    x_new = x + dx * mask
    post = alive_mask(x_new)
    return x_new * (pre & post)[..., None].astype(np.float32)


def render_rgba(x, bg=(0.075, 0.095, 0.135)):
    rgb = np.clip(x[..., :3], 0.0, 1.0)
    a = np.clip(x[..., 3:4], 0.0, 1.0)
    out = rgb + (1.0 - a) * np.array(bg, dtype=np.float32)
    return (np.clip(out, 0.0, 1.0) * 255).round().astype(np.uint8)


def render_morphogens(x):
    """Map hidden channels 4..15 energy & polarity into false-color bioluminescent heatmap."""
    h = x[..., 4:]
    a = np.clip(x[..., 3], 0.0, 1.0)
    # 3 orthogonal projections of the 12 hidden morphogen channels
    c1 = np.tanh(h[..., 0:4].mean(axis=-1) * 1.4) * 0.5 + 0.5
    c2 = np.tanh(h[..., 4:8].mean(axis=-1) * 1.4) * 0.5 + 0.5
    c3 = np.tanh(h[..., 8:12].mean(axis=-1) * 1.4) * 0.5 + 0.5
    bg = np.array([0.05, 0.06, 0.09], dtype=np.float32)
    col = np.stack([c1 * 0.95, c2 * 0.85 + 0.10, c3 * 0.95 + 0.05], axis=-1)
    out = col * a[..., None] + bg * (1.0 - a[..., None])
    return (np.clip(out, 0.0, 1.0) * 255).round().astype(np.uint8)


def psnr(mse):
    return -10.0 * math.log10(max(mse, 1e-10))


def main():
    bundle = load_bundle()
    OUT_JSON.write_text(json.dumps(bundle, separators=(",", ":")))
    meta = bundle["meta"]
    print(f"Unpacked bundle: {meta['architecture']} | GPU={meta['gpu']} | total={meta['total_seconds']}s | params={meta['params_per_model']}")
    print(f"Saved clean JSON: {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")

    target_map = {
        "vessel_grow": "vessel",
        "vessel_persist": "vessel",
        "vessel_regen": "vessel",
        "nautilus_regen": "nautilus",
        "scarab_regen": "scarab",
    }
    targets = {k: decode_target(v, meta["grid_size"]) for k, v in bundle["targets_rgba_u8_b64"].items()}

    # Build a rich contact sheet: rows = 5 models, cols = [t=20, t=80, t=400, bisect t=80, heal t=115, heal t=200, morphogens t=115]
    scale = 4
    S = meta["grid_size"] * scale
    cols = 7
    rows = len(bundle["models"])
    pad = 12
    label_h = 26
    sheet = Image.new("RGB", (cols * (S + pad) + pad + 140, rows * (S + pad) + pad + label_h), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)

    col_titles = ["Grow t=20", "Grown t=80", "Long t=400", "Bisect Cut", "Heal +35", "Healed +120", "Morphogens"]
    for ci, title in enumerate(col_titles):
        draw.text((140 + pad + ci * (S + pad) + 6, 6), title, fill=(195, 210, 232))

    print("\nPure-NumPy Local Verification (independent of PyTorch/GPU):")
    print(f"{'Model':16s} | {'t=80 PSNR':>10s} | {'t=400 PSNR':>10s} | {'Bisect->Heal':>12s} | {'GPU t=80':>9s} | {'GPU Heal':>9s}")
    print("-" * 80)

    for ri, (mname, mdata) in enumerate(bundle["models"].items()):
        w1, b1, w2 = decode_weights(mdata)
        tgt = targets[target_map[mname]]
        rng = np.random.default_rng(777)

        x = make_seed(meta["grid_size"], meta["channels"])
        snaps = {}
        for t in range(1, 81):
            x = nca_step(x, w1, b1, w2, rng)
            if t == 20:
                snaps["t20"] = render_rgba(x)
        snaps["t80"] = render_rgba(x)
        mse80 = float(np.mean((x[..., :4] - tgt) ** 2))

        # Long horizon t=400
        xl = x.copy()
        for _ in range(320):
            xl = nca_step(xl, w1, b1, w2, rng)
        snaps["t400"] = render_rgba(xl)
        mse400 = float(np.mean((xl[..., :4] - tgt) ** 2))

        # Catastrophic left-half bisection
        xc = x.copy()
        xc[:, : meta["grid_size"] // 2, :] = 0.0
        snaps["cut"] = render_rgba(xc)
        for t in range(1, 121):
            xc = nca_step(xc, w1, b1, w2, rng)
            if t == 35:
                snaps["heal35"] = render_rgba(xc)
                snaps["morph35"] = render_morphogens(xc)
        snaps["heal120"] = render_rgba(xc)
        mse_heal = float(np.mean((xc[..., :4] - tgt) ** 2))

        ev = mdata["eval_f16"]
        print(
            f"{mname:16s} | {psnr(mse80):7.2f} dB | {psnr(mse400):7.2f} dB | {psnr(mse_heal):9.2f} dB | "
            f"{ev['psnr_t80']:6.2f} dB | {ev['psnr_bisect_left_healed']:6.2f} dB"
        )

        y0 = label_h + pad + ri * (S + pad)
        draw.text((12, y0 + S // 2 - 14), f"{mname}\n({mdata['regime']})", fill=(215, 224, 240))
        order = ["t20", "t80", "t400", "cut", "heal35", "heal120", "morph35"]
        for ci, key in enumerate(order):
            im = Image.fromarray(snaps[key]).resize((S, S), Image.Resampling.NEAREST)
            sheet.paste(im, (140 + pad + ci * (S + pad), y0))

    out_png = ROOT / "nca_t4_results_sheet.png"
    sheet.save(out_png)
    print(f"\nSaved contact sheet: {out_png}")


if __name__ == "__main__":
    main()
