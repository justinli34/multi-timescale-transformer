"""Generate publication-grade vector SVG figures for the Typst writeup from docs/data/results_summary.json.

Zero external plotting dependencies — produces deterministic, crisp SVGs for Typst.

Example:
    uv run python scripts/generate_figures.py
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "docs" / "data" / "results_summary.json"
FIG_DIR = ROOT / "docs" / "figures"

FONT = "Inter, Segoe UI, Helvetica Neue, Arial, sans-serif"

# Cohesive, colorblind-safe academic palette
C_MHC_FULL = "#475569"  # slate
C_MST_FULL = "#D97706"  # warm amber
C_MHC_SWA = "#0E7490"   # deep teal
C_MST_SWA = "#BE123C"   # crimson (hero)
C_TEXT = "#111827"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"
C_AXIS = "#9CA3AF"
C_POS_BG = "#FEF2F2"
C_NEG_BG = "#ECFDF5"


def svg_open(w: float, h: float) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
            f'width="{w:.0f}" height="{h:.0f}" font-family="{FONT}">'
        ),
        f'<rect x="0" y="0" width="{w:.0f}" height="{h:.0f}" fill="#FFFFFF"/>',
    ]


def text(
    x: float,
    y: float,
    s: str,
    *,
    size: float = 10,
    fill: str = C_TEXT,
    weight: str = "normal",
    anchor: str = "start",
    rotate: float | None = None,
) -> str:
    rot = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.1f}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}"{rot}>{escape(s)}</text>'
    )


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = C_AXIS,
    width: float = 1.0,
    dash: str | None = None,
    opacity: float = 1.0,
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width:.2f}"{d}{op}/>'


def polyline(
    pts: list[tuple[float, float]],
    *,
    stroke: str,
    width: float = 1.8,
    dash: str | None = None,
    opacity: float = 1.0,
) -> str:
    p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return (
        f'<polyline points="{p_str}" fill="none" stroke="{stroke}" stroke-width="{width:.2f}" '
        f'stroke-linejoin="round" stroke-linecap="round"{d}{op}/>'
    )


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    stroke: str = "none",
    stroke_width: float = 0.0,
    rx: float = 0.0,
    opacity: float = 1.0,
) -> str:
    r = f' rx="{rx:.1f}"' if rx > 0 else ""
    st = f' stroke="{stroke}" stroke-width="{stroke_width:.2f}"' if stroke != "none" else ""
    op = f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{st}{r}{op}/>'


def circle(cx: float, cy: float, r: float, *, fill: str, stroke: str = "#FFFFFF", sw: float = 1.0) -> str:
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'


def make_fig1_training_curves(data: dict[str, Any]) -> str:
    """2-panel figure: (A) 819k val loss trajectories (0.26B->2.00B tok), (B) 2x2 interaction delta."""
    W, H = 760, 295
    el = svg_open(W, H)
    curves = data["val_curves_819k"]

    # Helper to convert step -> billions of tokens (131,072 tok/step)
    def tok_b(step: int) -> float:
        return step * 131072.0 / 1e9

    # ---- Panel A: Val loss from step 2000 to 15260 ----
    ax, ay, aw, ah = 58, 38, 305, 200
    x_min, x_max = 0.25, 2.02
    y_min, y_max = 2.38, 2.98

    def sx_a(tb: float) -> float:
        return ax + (tb - x_min) / (x_max - x_min) * aw

    def sy_a(v: float) -> float:
        return ay + (y_max - v) / (y_max - y_min) * ah

    el.append(text(ax, 20, "A. Validation Loss Across 2B Tokens (819k Slice)", size=11.0, weight="bold"))
    # Grid
    for yv in (2.40, 2.50, 2.60, 2.70, 2.80, 2.90):
        yy = sy_a(yv)
        el.append(line(ax, yy, ax + aw, yy, stroke=C_GRID, width=0.8))
        el.append(text(ax - 7, yy + 3.5, f"{yv:.2f}", size=9.0, fill=C_MUTED, anchor="end"))
    for xv in (0.5, 1.0, 1.5, 2.0):
        xx = sx_a(xv)
        el.append(line(xx, ay, xx, ay + ah, stroke=C_GRID, width=0.8))
        el.append(text(xx, ay + ah + 15, f"{xv:.1f}B", size=9.0, fill=C_MUTED, anchor="middle"))

    el.append(line(ax, ay + ah, ax + aw, ay + ah, stroke=C_AXIS, width=1.1))
    el.append(line(ax, ay, ax, ay + ah, stroke=C_AXIS, width=1.1))
    el.append(text(ax + aw / 2, ay + ah + 33, "Tokens Seen", size=9.5, fill=C_MUTED, anchor="middle"))
    el.append(text(16, ay + ah / 2, "Validation Loss (nats)", size=9.5, fill=C_MUTED, anchor="middle", rotate=-90))

    series_a = [
        ("mhc_full_4k_2b", "mHC Full", C_MHC_FULL, "4,3", 1.5),
        ("mst_v2_full_4k_2b", "MST v2 Full", C_MST_FULL, "2,2", 1.6),
        ("mhc_swa3to1_4k_2b", "mHC 3:1 SWA", C_MHC_SWA, "4,3", 1.6),
        ("mst_v2_swa3to1_4k_2b", "MST v2 3:1 SWA", C_MST_SWA, None, 2.3),
    ]
    for key, _lbl, col, dash, sw in series_a:
        pts = [(sx_a(tok_b(s)), sy_a(v)) for s, v in curves[key] if s >= 2000 and not (key == "mst_v2_full_4k_2b" and s > 15000)]
        el.append(polyline(pts, stroke=col, width=sw, dash=dash))
        lx, ly = pts[-1]
        el.append(circle(lx, ly, 3.0 if key == "mst_v2_swa3to1_4k_2b" else 2.4, fill=col))

    # Subtle annotation for step-15,150 spike on mst_v2_full (placed cleanly above curves)
    sx_sp = sx_a(tok_b(15000))
    sy_sp = sy_a(2.4189)
    el.append(line(sx_sp, sy_sp - 4, sx_sp - 8, sy_sp - 22, stroke=C_MST_FULL, width=0.9))
    el.append(text(sx_sp - 10, sy_sp - 31, "MST Full best @15k", size=7.8, fill=C_MST_FULL, weight="bold", anchor="end"))
    el.append(text(sx_sp - 10, sy_sp - 22, "(spike @15.15k)", size=7.5, fill=C_MST_FULL, anchor="end"))

    # Legend inside Panel A (top right)
    lg_x, lg_y = ax + aw - 118, ay + 8
    el.append(rect(lg_x - 6, lg_y - 4, 120, 68, fill="#FFFFFF", stroke=C_GRID, stroke_width=0.9, rx=4, opacity=0.94))
    for i, (_k, lbl, col, dash, sw) in enumerate(series_a):
        yy = lg_y + 10 + i * 15
        el.append(line(lg_x, yy, lg_x + 20, yy, stroke=col, width=sw, dash=dash))
        el.append(text(lg_x + 26, yy + 3.2, lbl, size=8.8, fill=C_TEXT, weight="bold" if i == 3 else "normal"))

    # ---- Panel B: Delta MST v2 - mHC in milli-nats ----
    bx, by, bw, bh = 432, 38, 308, 200
    yb_min, yb_max = -18.0, 12.0

    def sx_b(tb: float) -> float:
        return bx + (tb - x_min) / (x_max - x_min) * bw

    def sy_b(mv: float) -> float:
        return by + (yb_max - mv) / (yb_max - yb_min) * bh

    el.append(text(bx, 20, "B. Paired Effect of Temporal Gating (MST v2 \u2212 mHC)", size=11.0, weight="bold"))

    # Shaded regions: below 0 = MST wins (subtle green tint), above 0 = mHC wins (subtle rose)
    y0 = sy_b(0.0)
    el.append(rect(bx, by, bw, y0 - by, fill=C_POS_BG, opacity=0.45))
    el.append(rect(bx, y0, bw, by + bh - y0, fill=C_NEG_BG, opacity=0.45))

    for yv in (-15, -10, -5, 0, 5, 10):
        yy = sy_b(yv)
        el.append(line(bx, yy, bx + bw, yy, stroke=C_AXIS if yv == 0 else C_GRID, width=1.1 if yv == 0 else 0.8))
        lbl = f"{yv:+d}" if yv != 0 else "0"
        el.append(text(bx - 7, yy + 3.5, lbl, size=9.0, fill=C_MUTED, anchor="end"))
    for xv in (0.5, 1.0, 1.5, 2.0):
        xx = sx_b(xv)
        el.append(line(xx, by, xx, by + bh, stroke=C_GRID, width=0.8))
        el.append(text(xx, by + bh + 15, f"{xv:.1f}B", size=9.0, fill=C_MUTED, anchor="middle"))

    el.append(line(bx, by + bh, bx + bw, by + bh, stroke=C_AXIS, width=1.1))
    el.append(line(bx, by, bx, by + bh, stroke=C_AXIS, width=1.1))
    el.append(text(bx + bw / 2, by + bh + 33, "Tokens Seen", size=9.5, fill=C_MUTED, anchor="middle"))
    el.append(text(388, by + bh / 2, "\u0394 Val Loss (milli-nats)", size=9.5, fill=C_MUTED, anchor="middle", rotate=-90))

    # Region labels
    el.append(text(bx + 7, by + 13, "mHC better (\u0394 > 0)", size=8.2, fill="#991B1B"))
    el.append(text(bx + 7, by + bh - 6, "MST v2 better (\u0394 < 0)", size=8.2, fill="#065F46"))

    by_step = {k: dict(v) for k, v in curves.items()}
    steps_full = [s for s in sorted(by_step["mhc_full_4k_2b"]) if 2000 <= s <= 15000]
    steps_swa = [s for s in sorted(by_step["mhc_swa3to1_4k_2b"]) if s >= 2000]

    pts_full = [(sx_b(tok_b(s)), sy_b((by_step["mst_v2_full_4k_2b"][s] - by_step["mhc_full_4k_2b"][s]) * 1000.0)) for s in steps_full]
    pts_swa = [(sx_b(tok_b(s)), sy_b((by_step["mst_v2_swa3to1_4k_2b"][s] - by_step["mhc_swa3to1_4k_2b"][s]) * 1000.0)) for s in steps_swa]

    el.append(polyline(pts_full, stroke=C_MST_FULL, width=1.9, dash="4,2"))
    el.append(polyline(pts_swa, stroke=C_MST_SWA, width=2.4))
    for x, y in pts_full:
        el.append(circle(x, y, 2.2, fill=C_MST_FULL))
    for x, y in pts_swa:
        el.append(circle(x, y, 2.5, fill=C_MST_SWA))

    # End callouts (placed in clear whitespace)
    fx, fy = pts_full[-1]
    el.append(text(fx - 2, fy - 8, "+3.0 mnat @15k", size=8.2, fill=C_MST_FULL, weight="bold", anchor="end"))
    el.append(text(bx + bw - 6, by + bh - 7, "\u22125.4 mnat @2.0B (31/31 wins)", size=8.2, fill=C_MST_SWA, weight="bold", anchor="end"))

    # Compact legend in Panel B top right
    lb_x, lb_y = bx + bw - 126, by + 6
    el.append(rect(lb_x - 6, lb_y - 3, 128, 36, fill="#FFFFFF", stroke=C_GRID, stroke_width=0.9, rx=4, opacity=0.94))
    el.append(line(lb_x, lb_y + 9, lb_x + 20, lb_y + 9, stroke=C_MST_FULL, width=1.9, dash="4,2"))
    el.append(text(lb_x + 26, lb_y + 12, "Full Attention", size=8.8, fill=C_TEXT))
    el.append(line(lb_x, lb_y + 24, lb_x + 20, lb_y + 24, stroke=C_MST_SWA, width=2.4))
    el.append(text(lb_x + 26, lb_y + 27, "3:1 SWA (W=512)", size=8.8, fill=C_TEXT, weight="bold"))

    el.append("</svg>")
    return "\n".join(el)


def make_fig2_position_profiles(data: dict[str, Any]) -> str:
    """2-panel figure: (A) Sequence-position deltas, (B) Document-position deltas (Full vs SWA)."""
    W, H = 760, 290
    el = svg_open(W, H)
    buckets = ["0-32", "32-128", "128-512", "512-1024", "1024-2048", "2048-3072", "3072-4096"]
    short_labels = ["0–32", "32–128", "128–512", "512–1k", "1k–2k", "2k–3k", "3k–4k"]

    def draw_panel(px: float, title: str, xlabel: str, full_map: dict[str, Any], swa_map: dict[str, Any], show_legend: bool) -> None:
        py, pw, ph = 38, 315, 195
        y_min, y_max = -15.0, 12.0

        def sy(mv: float) -> float:
            return py + (y_max - mv) / (y_max - y_min) * ph

        el.append(text(px, 20, title, size=10.8, weight="bold"))
        y0 = sy(0.0)
        el.append(rect(px, py, pw, y0 - py, fill=C_POS_BG, opacity=0.4))
        el.append(rect(px, y0, pw, py + ph - y0, fill=C_NEG_BG, opacity=0.4))

        for yv in (-15, -10, -5, 0, 5, 10):
            yy = sy(yv)
            el.append(line(px, yy, px + pw, yy, stroke=C_AXIS if yv == 0 else C_GRID, width=1.1 if yv == 0 else 0.8))
            lbl = f"{yv:+d}" if yv != 0 else "0"
            el.append(text(px - 6, yy + 3.2, lbl, size=8.8, fill=C_MUTED, anchor="end"))

        el.append(line(px, py + ph, px + pw, py + ph, stroke=C_AXIS, width=1.1))
        el.append(line(px, py, px, py + ph, stroke=C_AXIS, width=1.1))
        el.append(text(px + pw / 2, py + ph + 35, xlabel, size=9.3, fill=C_MUTED, anchor="middle"))

        step_w = pw / len(buckets)
        bar_w = step_w * 0.34
        for i, bk in enumerate(buckets):
            cx = px + (i + 0.5) * step_w
            vf = full_map[bk]["diff"] * 1000.0
            vs = swa_map[bk]["diff"] * 1000.0

            # Full bar (left)
            yf = sy(vf)
            el.append(rect(cx - bar_w - 1.5, min(yf, y0), bar_w, abs(yf - y0), fill=C_MST_FULL, rx=1.5, opacity=0.88))
            # SWA bar (right)
            ys = sy(vs)
            el.append(rect(cx + 1.5, min(ys, y0), bar_w, abs(ys - y0), fill=C_MST_SWA, rx=1.5))

            # Numeric label on SWA bars for key readability
            if abs(vs) >= 2.5 or i in (0, 2, 6):
                ly = ys - 3.5 if vs >= 0 else ys + 9.5
                el.append(text(cx + 1.5 + bar_w / 2, ly, f"{vs:+.1f}", size=7.4, fill=C_MST_SWA, weight="bold", anchor="middle"))

            el.append(text(cx, py + ph + 14, short_labels[i], size=8.2, fill=C_MUTED, anchor="middle"))

        if show_legend:
            lx, ly = px + pw - 148, py + 7
            el.append(rect(lx - 5, ly - 3, 150, 34, fill="#FFFFFF", stroke=C_GRID, stroke_width=0.9, rx=4, opacity=0.95))
            el.append(rect(lx, ly + 4, 11, 8, fill=C_MST_FULL, rx=1.5))
            el.append(text(lx + 16, ly + 11, "Full: MST v2 \u2212 mHC", size=8.5, fill=C_TEXT))
            el.append(rect(lx, ly + 18, 11, 8, fill=C_MST_SWA, rx=1.5))
            el.append(text(lx + 16, ly + 25, "3:1 SWA: MST v2 \u2212 mHC", size=8.5, fill=C_TEXT, weight="bold"))

    el.append(text(15, 136, "\u0394 Loss (milli-nats, lower = MST wins)", size=9.2, fill=C_MUTED, anchor="middle", rotate=-90))
    draw_panel(
        56,
        "A. By Sequence Position (0 \u2192 4096)",
        "Token Position in 4,096-Token Window",
        data["v2_full_4k"]["seq_pos_comparison"],
        data["v2_swa3to1_4k"]["seq_pos_comparison"],
        show_legend=True,
    )
    draw_panel(
        426,
        "B. By Document Position (Distance Since EOT)",
        "Token Offset Since Last <|endoftext|>",
        data["v2_full_4k"]["doc_pos_comparison"],
        data["v2_swa3to1_4k"]["doc_pos_comparison"],
        show_legend=False,
    )
    el.append("</svg>")
    return "\n".join(el)


def make_fig3_mechanistic_gates(data: dict[str, Any]) -> str:
    """2-panel figure: (A) Stream 0 ultra-slow channels (hl>100 & hl>50) per layer, (B) Readout weights & ablations."""
    W, H = 760, 295
    el = svg_open(W, H)

    # ---- Panel A: Stream 0 slow channels across L2..L6 ----
    ax, ay, aw, ah = 54, 40, 325, 195
    y_max = 640.0

    def sy_a(v: float) -> float:
        return ay + (y_max - v) / y_max * ah

    el.append(text(ax, 20, "A. Stream 0 Slow Channels per Layer (out of 768)", size=10.8, weight="bold"))
    for yv in (0, 100, 200, 300, 400, 500, 600):
        yy = sy_a(yv)
        el.append(line(ax, yy, ax + aw, yy, stroke=C_GRID, width=0.8))
        el.append(text(ax - 7, yy + 3.2, str(yv), size=8.8, fill=C_MUTED, anchor="end"))

    el.append(line(ax, ay + ah, ax + aw, ay + ah, stroke=C_AXIS, width=1.1))
    el.append(line(ax, ay, ax, ay + ah, stroke=C_AXIS, width=1.1))
    el.append(text(15, ay + ah / 2, "Number of Channels (Stream 0)", size=9.3, fill=C_MUTED, anchor="middle", rotate=-90))
    el.append(text(ax + aw / 2, ay + ah + 36, "Recurrent Layer Index (* = Global Attn Layer in 3:1 SWA)", size=9.0, fill=C_MUTED, anchor="middle"))

    layers = ["2", "3", "4", "5", "6"]
    gs_full = data["v2_full_4k"]["models"]["mst_v2_full_4k_2b"]["gate_spectrum"]
    gs_swa = data["v2_swa3to1_4k"]["models"]["mst_v2_swa3to1_4k_2b"]["gate_spectrum"]

    step_w = aw / len(layers)
    bw = step_w * 0.33
    for i, li in enumerate(layers):
        cx = ax + (i + 0.5) * step_w
        if li == "3":
            # Subtle highlight box on L3 (global attention layer!)
            el.append(rect(cx - step_w * 0.45, ay + 2, step_w * 0.90, ah - 2, fill="#FEF3C7", opacity=0.45, rx=3))

        f50, f100 = gs_full[li]["ch_hl_gt50"][0], gs_full[li]["ch_hl_gt100"][0]
        s50, s100 = gs_swa[li]["ch_hl_gt50"][0], gs_swa[li]["ch_hl_gt100"][0]

        # Full Attention bar: lighter (>50) + darker (>100)
        el.append(rect(cx - bw - 2, sy_a(f50), bw, ay + ah - sy_a(f50), fill="#FCD34D", rx=1.5))
        el.append(rect(cx - bw - 2, sy_a(f100), bw, ay + ah - sy_a(f100), fill=C_MST_FULL, rx=1.5))
        el.append(text(cx - bw / 2 - 2, sy_a(f50) - 4, str(f100), size=7.6, fill=C_MST_FULL, anchor="middle"))

        # SWA bar: lighter (>50) + darker (>100)
        el.append(rect(cx + 2, sy_a(s50), bw, ay + ah - sy_a(s50), fill="#FDA4AF", rx=1.5))
        el.append(rect(cx + 2, sy_a(s100), bw, ay + ah - sy_a(s100), fill=C_MST_SWA, rx=1.5))
        el.append(text(cx + bw / 2 + 2, sy_a(s50) - 4, str(s100), size=7.8, fill=C_MST_SWA, weight="bold", anchor="middle"))

        lbl = f"L{li}*" if li == "3" else f"L{li}"
        el.append(text(cx, ay + ah + 15, lbl, size=9.2, fill=C_TEXT, weight="bold" if li == "3" else "normal", anchor="middle"))

    el.append(text(ax + 1.5 * step_w, ay + 14, "Global L3 collision", size=7.6, fill="#92400E", weight="bold", anchor="middle"))

    # Compact legend top right of Panel A (cleanly above L5/L6 bars)
    lx, ly = ax + aw - 140, ay + 4
    el.append(rect(lx - 4, ly - 2, 142, 42, fill="#FFFFFF", stroke=C_GRID, stroke_width=0.9, rx=4, opacity=0.96))
    el.append(rect(lx, ly + 4, 9, 8, fill=C_MST_FULL, rx=1))
    el.append(rect(lx + 10, ly + 4, 9, 8, fill="#FCD34D", rx=1))
    el.append(text(lx + 24, ly + 11, "Full (hl>100 / >50)", size=7.9, fill=C_TEXT))
    el.append(rect(lx, ly + 18, 9, 8, fill=C_MST_SWA, rx=1))
    el.append(rect(lx + 10, ly + 18, 9, 8, fill="#FDA4AF", rx=1))
    el.append(text(lx + 24, ly + 25, "SWA (hl>100 / >50)", size=7.9, fill=C_TEXT, weight="bold"))
    el.append(text(lx, ly + 36, "(numbers = hl>100 count)", size=7.2, fill=C_MUTED))

    # ---- Panel B (Top): Linear Readout Weights ----
    bx, bw_p = 430, 310
    el.append(text(bx, 20, "B. Stream Readout Weights & Gate Ablations", size=10.8, weight="bold"))
    el.append(text(bx, 35, "Learned Linear Readout Weight per Stream (sigmoid)", size=8.7, fill=C_MUTED))

    rw_data = [
        ("mHC SWA", data["v2_swa3to1_4k"]["models"]["mhc_swa3to1_4k_2b"]["readout_weights"], C_MHC_SWA),
        ("MST v2 Full", data["v2_full_4k"]["models"]["mst_v2_full_4k_2b"]["readout_weights"], C_MST_FULL),
        ("MST v2 SWA", data["v2_swa3to1_4k"]["models"]["mst_v2_swa3to1_4k_2b"]["readout_weights"], C_MST_SWA),
    ]
    ry0, rh = 44, 72
    stream_names = ["S0 (slow)", "S1 (med)", "S2 (fast)", "S3 (fast)"]
    col_w = bw_p / 4.0
    for j, sn in enumerate(stream_names):
        cx = bx + (j + 0.5) * col_w
        el.append(text(cx, ry0 + rh + 13, sn, size=8.3, fill=C_MUTED, anchor="middle"))
        sub_w = col_w * 0.25
        for k, (_nm, vals, col) in enumerate(rw_data):
            v = vals[j]
            bh_v = v * (rh - 8)
            xx = cx + (k - 1.5) * (sub_w + 1.5) + 1.0
            el.append(rect(xx, ry0 + rh - bh_v, sub_w, bh_v, fill=col, rx=1.2))
            if k == 2 and v >= 0.08:
                el.append(text(xx + sub_w / 2, ry0 + rh - bh_v - 3, f"{v:.2f}", size=7.3, fill=C_MST_SWA, weight="bold", anchor="middle"))
    el.append(line(bx, ry0 + rh, bx + bw_p, ry0 + rh, stroke=C_AXIS, width=1.0))

    # Mini legend for readout bars
    for k, (nm, _v, col) in enumerate(rw_data):
        mx = bx + 85 + k * 76
        el.append(rect(mx, ry0 + 2, 8, 7, fill=col, rx=1))
        el.append(text(mx + 11, ry0 + 8.5, nm, size=7.8, fill=C_TEXT))

    # ---- Panel B (Bottom): Gate Ablations (log-scaled horizontal bars) ----
    ay2 = 152
    el.append(text(bx, ay2, "Gate Ablation Impact on 819k Val Loss (\u0394 nats, log scale)", size=8.7, fill=C_MUTED))

    ab_full = data["v2_full_4k"]["models"]["mst_v2_full_4k_2b"]["gate_ablations_819k"]
    ab_swa = data["v2_swa3to1_4k"]["models"]["mst_v2_swa3to1_4k_2b"]["gate_ablations_819k"]
    ab_rows = [
        ("No EOT Reset", ab_full["delta_no_eot"], ab_swa["delta_no_eot"]),
        ("Static Channel EMA", ab_full["delta_static"], ab_swa["delta_static"]),
        ("Bypass Gate (g=1)", ab_full["delta_bypass"], ab_swa["delta_bypass"]),
    ]

    lbl_w = 96
    bar_x0 = bx + lbl_w
    bar_max_w = bw_p - lbl_w - 46

    def log_w(v: float) -> float:
        # Map 0.01 -> 0, 10.0 -> bar_max_w
        lo, hi = math.log10(0.01), math.log10(10.0)
        frac = (math.log10(max(v, 0.01)) - lo) / (hi - lo)
        return max(4.0, min(bar_max_w, frac * bar_max_w))

    # Log ticks
    y_bot = ay2 + 95
    for tv in (0.01, 0.1, 1.0, 10.0):
        tx = bar_x0 + log_w(tv)
        el.append(line(tx, ay2 + 10, tx, y_bot, stroke=C_GRID, width=0.8))
        el.append(text(tx, y_bot + 12, f"+{tv:g}", size=7.8, fill=C_MUTED, anchor="middle"))

    for idx, (r_lbl, vf, vs) in enumerate(ab_rows):
        ry = ay2 + 16 + idx * 27
        el.append(text(bar_x0 - 6, ry + 11, r_lbl, size=8.4, fill=C_TEXT, anchor="end"))
        wf, ws = log_w(vf), log_w(vs)
        el.append(rect(bar_x0, ry, wf, 9, fill=C_MST_FULL, rx=1.5))
        el.append(text(bar_x0 + wf + 4, ry + 7.5, f"+{vf:.3f}", size=7.7, fill=C_MST_FULL))
        el.append(rect(bar_x0, ry + 11, ws, 9, fill=C_MST_SWA, rx=1.5))
        el.append(text(bar_x0 + ws + 4, ry + 18.5, f"+{vs:.3f}", size=7.8, fill=C_MST_SWA, weight="bold"))

    el.append(line(bar_x0, ay2 + 10, bar_x0, y_bot, stroke=C_AXIS, width=1.0))
    el.append("</svg>")
    return "\n".join(el)


def make_fig4_long_context_tradeoff(data: dict[str, Any]) -> str:
    """2-panel figure: (A) 16k zero-shot extrapolation, (B) 2x1536 ICL exact repeat-copy tradeoff."""
    W, H = 760, 294
    el = svg_open(W, H)

    # ---- Panel A: 16k Extrapolation ----
    ax, ay, aw, ah = 54, 38, 315, 192
    y_min, y_max = 1.2, 4.75

    def sy_a(v: float) -> float:
        return ay + (y_max - v) / (y_max - y_min) * ah

    el.append(text(ax, 20, "A. Zero-Shot 16k Extrapolation (12 Long Docs)", size=10.8, weight="bold"))
    for yv in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        yy = sy_a(yv)
        el.append(line(ax, yy, ax + aw, yy, stroke=C_GRID, width=0.8))
        el.append(text(ax - 7, yy + 3.2, f"{yv:.1f}", size=8.8, fill=C_MUTED, anchor="end"))

    quarters = ["0-4096", "4096-8192", "8192-12288", "12288-16384"]
    q_labels = ["0–4k (ID)", "4k–8k (2×)", "8k–12k (3×)", "12k–16k (4×)"]
    xs = [ax + (i + 0.5) * (aw / 4.0) for i in range(4)]

    # Vertical dashed divider between 4k trained ctx and OOD
    x_ood = (xs[0] + xs[1]) / 2.0
    el.append(line(x_ood, ay, x_ood, ay + ah, stroke=C_AXIS, width=1.0, dash="3,3"))
    el.append(text(x_ood + 5, ay + 95, "OOD (>4k) \u2192", size=7.9, fill=C_MUTED))

    for i, ql in enumerate(q_labels):
        el.append(text(xs[i], ay + ah + 15, ql, size=8.4, fill=C_MUTED, anchor="middle"))

    el.append(line(ax, ay + ah, ax + aw, ay + ah, stroke=C_AXIS, width=1.1))
    el.append(line(ax, ay, ax, ay + ah, stroke=C_AXIS, width=1.1))
    el.append(text(15, ay + ah / 2, "Cross-Entropy Loss (nats)", size=9.3, fill=C_MUTED, anchor="middle", rotate=-90))
    el.append(text(ax + aw / 2, ay + ah + 39, "Position Bucket in 16,384-Token Document", size=9.2, fill=C_MUTED, anchor="middle"))

    ext_series = [
        ("mHC Full", data["v2_full_4k"]["models"]["mhc_full_4k_2b"]["extrap_16k"], C_MHC_FULL, "4,3", 1.8),
        ("MST v2 Full", data["v2_full_4k"]["models"]["mst_v2_full_4k_2b"]["extrap_16k"], C_MST_FULL, "2,2", 1.9),
        ("mHC 3:1 SWA", data["v2_swa3to1_4k"]["models"]["mhc_swa3to1_4k_2b"]["extrap_16k"], C_MHC_SWA, "4,3", 1.9),
        ("MST v2 3:1 SWA", data["v2_swa3to1_4k"]["models"]["mst_v2_swa3to1_4k_2b"]["extrap_16k"], C_MST_SWA, None, 2.3),
    ]
    for lbl, dmap, col, dash, sw in ext_series:
        pts = [(xs[i], sy_a(dmap[q])) for i, q in enumerate(quarters)]
        el.append(polyline(pts, stroke=col, width=sw, dash=dash))
        for x, y in pts:
            el.append(circle(x, y, 2.8, fill=col))

    # Direct endpoint annotations
    el.append(text(xs[3] - 4, sy_a(4.443) - 6, "4.44 (ppl 85.0)", size=8.0, fill=C_MHC_FULL, weight="bold", anchor="end"))
    el.append(text(xs[3] - 4, sy_a(1.979) - 7, "1.98 (ppl 7.2)", size=7.9, fill=C_MST_FULL, weight="bold", anchor="end"))
    el.append(text(xs[3] + 2, sy_a(1.750) - 6, "1.75", size=8.0, fill=C_MST_SWA, weight="bold", anchor="end"))
    el.append(text(xs[3] + 2, sy_a(1.586) + 12, "1.59 (ppl 4.9)", size=8.0, fill=C_MHC_SWA, weight="bold", anchor="end"))

    # Legend top left of Panel A
    lx, ly = ax + 6, ay + 4
    el.append(rect(lx - 3, ly - 2, 112, 64, fill="#FFFFFF", stroke=C_GRID, stroke_width=0.9, rx=4, opacity=0.95))
    for i, (lbl, _d, col, dash, sw) in enumerate(ext_series):
        yy = ly + 9 + i * 14.5
        el.append(line(lx + 2, yy, lx + 20, yy, stroke=col, width=sw, dash=dash))
        el.append(text(lx + 25, yy + 3.0, lbl, size=8.3, fill=C_TEXT, weight="bold" if i == 3 else "normal"))

    # ---- Panel B: ICL Exact Repeat-Copy (2x1536) ----
    bx, by, bw, bh = 432, 38, 308, 192
    yb_min, yb_max = 1.65, 2.66

    def sy_b(v: float) -> float:
        return by + (yb_max - v) / (yb_max - yb_min) * bh

    el.append(text(bx, 20, "B. In-Context Exact Copy (2\u00d71,536 Tokens, 60 Seqs)", size=10.8, weight="bold"))
    for yv in (1.7, 1.9, 2.1, 2.3, 2.5):
        yy = sy_b(yv)
        el.append(line(bx, yy, bx + bw, yy, stroke=C_GRID, width=0.8))
        el.append(text(bx - 7, yy + 3.2, f"{yv:.1f}", size=8.8, fill=C_MUTED, anchor="end"))

    el.append(line(bx, by + bh, bx + bw, by + bh, stroke=C_AXIS, width=1.1))
    el.append(line(bx, by, bx, by + bh, stroke=C_AXIS, width=1.1))
    el.append(text(392, by + bh / 2, "Cross-Entropy Loss (nats)", size=9.3, fill=C_MUTED, anchor="middle", rotate=-90))
    el.append(text(bx + bw / 2, by + bh + 39, "Model Variant (Parentheses = Copy Gain)", size=9.2, fill=C_MUTED, anchor="middle"))

    icl_rows = [
        ("mHC Full", data["v2_full_4k"]["models"]["mhc_full_4k_2b"]["icl_copy"], C_MHC_FULL),
        ("MST v2 Full", data["v2_full_4k"]["models"]["mst_v2_full_4k_2b"]["icl_copy"], C_MST_FULL),
        ("mHC SWA", data["v2_swa3to1_4k"]["models"]["mhc_swa3to1_4k_2b"]["icl_copy"], C_MHC_SWA),
        ("MST v2 SWA", data["v2_swa3to1_4k"]["models"]["mst_v2_swa3to1_4k_2b"]["icl_copy"], C_MST_SWA),
    ]

    grp_w = bw / 4.0
    bar_w = grp_w * 0.30
    for i, (lbl, icl, col) in enumerate(icl_rows):
        cx = bx + (i + 0.5) * grp_w
        c1, c2, gain = icl["first_copy_loss"], icl["second_copy_loss"], icl["copy_gain"]
        y1, y2 = sy_b(c1), sy_b(c2)

        # 1st copy (light outline / soft fill)
        el.append(rect(cx - bar_w - 2, y1, bar_w, by + bh - y1, fill=col, opacity=0.28, stroke=col, stroke_width=1.0, rx=1.5))
        # 2nd copy (solid fill)
        el.append(rect(cx + 2, y2, bar_w, by + bh - y2, fill=col, rx=1.5))

        el.append(text(cx - bar_w / 2 - 2, y1 - 4, f"{c1:.3f}", size=7.5, fill=C_MUTED, anchor="middle"))
        el.append(text(cx + bar_w / 2 + 2, y2 - 4, f"{c2:.3f}", size=7.8, fill=col, weight="bold", anchor="middle"))
        el.append(text(cx, by + bh + 14, lbl, size=8.3, fill=C_TEXT, weight="bold" if i == 3 else "normal", anchor="middle"))
        el.append(text(cx, by + bh + 25, f"(\u2212{gain:.3f})", size=7.5, fill=C_MUTED, anchor="middle"))

    # Legend cleanly in the headroom strip above bars
    lbx, lby = bx + bw - 144, by + 3
    el.append(rect(lbx - 4, lby - 1, 146, 20, fill="#FFFFFF", stroke=C_GRID, stroke_width=0.9, rx=4, opacity=0.96))
    el.append(rect(lbx, lby + 4, 10, 8, fill="#9CA3AF", opacity=0.35, stroke="#4B5563", stroke_width=0.9, rx=1))
    el.append(text(lbx + 14, lby + 11, "1st copy", size=8.1, fill=C_TEXT))
    el.append(rect(lbx + 68, lby + 4, 10, 8, fill="#374151", rx=1))
    el.append(text(lbx + 82, lby + 11, "2nd copy", size=8.1, fill=C_TEXT, weight="bold"))

    el.append("</svg>")
    return "\n".join(el)


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs = {
        "fig1_training_curves.svg": make_fig1_training_curves(data),
        "fig2_position_profiles.svg": make_fig2_position_profiles(data),
        "fig3_mechanistic_gates.svg": make_fig3_mechanistic_gates(data),
        "fig4_long_context_tradeoff.svg": make_fig4_long_context_tradeoff(data),
    }
    for fname, content in figs.items():
        out = FIG_DIR / fname
        out.write_text(content, encoding="utf-8")
        print(f"Wrote {out} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
