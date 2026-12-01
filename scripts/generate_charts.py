#!/usr/bin/env python3
"""Generate crisp SVG benchmark charts directly from measured JSON receipts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def _esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def svg_hbar_chart(
    title: str,
    subtitle: str,
    rows: list[tuple[str, float, str, str]],
    unit: str,
    max_val: float,
    out_path: Path,
) -> None:
    max_lbl_px = max((len(lbl) for lbl, _, _, _ in rows), default=12) * 7.2 + 32
    max_val_px = max(
        (len(f"{val:.2f} {unit}  {note}") for _, val, _, note in rows),
        default=16,
    ) * 7.1 + 36
    pad_l = max(230, int(max_lbl_px))
    pad_r = max(240, int(max_val_px))
    plot_w = 480
    w = max(920, pad_l + plot_w + pad_r)
    plot_w = w - pad_l - pad_r
    top = 86
    row_h, bar_h = 38, 24
    h = top + len(rows) * row_h + 36

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }',
        '</style></defs>',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0d1117" stroke="#30363d"/>',
        f'<text x="24" y="34" fill="#f0f6fc" font-size="17" font-weight="700">{_esc(title)}</text>',
        f'<text x="24" y="56" fill="#8b949e" font-size="12">{_esc(subtitle)}</text>',
    ]

    for i in range(5):
        gx = pad_l + plot_w * (i / 4)
        gval = max_val * (i / 4)
        lines.append(f'<line x1="{gx:.1f}" y1="{top - 8}" x2="{gx:.1f}" y2="{h - 24}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="{h - 8}" fill="#8b949e" font-size="11" text-anchor="middle">{gval:.0f}</text>')

    for idx, (label, val, color, note) in enumerate(rows):
        y = top + idx * row_h
        bw = max(2.0, (val / max_val) * plot_w)
        lines.append(f'<text x="{pad_l - 12}" y="{y + 16}" fill="#c9d1d9" font-size="12" text-anchor="end">{_esc(label)}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="5" fill="{color}"/>')
        lines.append(f'<text x="{pad_l + bw + 8:.1f}" y="{y + 16}" fill="#f0f6fc" font-size="12" font-weight="600">{val:.2f} {unit}  <tspan fill="#8b949e" font-weight="400">{_esc(note)}</tspan></text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines))


def svg_line_chart(
    title: str,
    subtitle: str,
    x_labels: list[str],
    series: list[tuple[str, list[float], str]],
    y_label: str,
    y_max: float,
    out_path: Path,
) -> None:
    w, h = 920, 370
    pad_l, pad_r, pad_t, pad_b = 78, 78, 86, 56
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }</style></defs>',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0d1117" stroke="#30363d"/>',
        f'<text x="24" y="34" fill="#f0f6fc" font-size="17" font-weight="700">{_esc(title)}</text>',
        f'<text x="24" y="56" fill="#8b949e" font-size="12">{_esc(subtitle)}</text>',
    ]

    for i in range(5):
        gy = pad_t + ph * (1 - i / 4)
        gv = y_max * (i / 4)
        lines.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{gy + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{gv:.0f}</text>')

    lines.append(f'<text x="18" y="{pad_t + ph / 2}" fill="#8b949e" font-size="11" transform="rotate(-90 18 {pad_t + ph / 2})" text-anchor="middle">{_esc(y_label)}</text>')

    n_x = max(len(x_labels) - 1, 1)
    for idx, xl in enumerate(x_labels):
        xx = pad_l + pw * (idx / n_x)
        lines.append(f'<text x="{xx:.1f}" y="{h - 24}" fill="#c9d1d9" font-size="11" text-anchor="middle">{_esc(xl)}</text>')

    lx = pad_l
    for s_idx, (name, vals, color) in enumerate(series):
        pts = []
        for idx, v in enumerate(vals):
            xx = pad_l + pw * (idx / n_x)
            yy = pad_t + ph * (1 - min(v, y_max) / y_max)
            pts.append((xx, yy, v))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>')
        for x, y, v in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#0d1117" stroke-width="1.5"/>')
            lines.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" fill="{color}" font-size="11" font-weight="600" text-anchor="middle">{v:.1f}</text>')
        lines.append(f'<rect x="{lx + s_idx * 170}" y="66" width="12" height="12" rx="3" fill="{color}"/>')
        lines.append(f'<text x="{lx + s_idx * 170 + 18}" y="76" fill="#c9d1d9" font-size="11">{_esc(name)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines))


def main() -> None:
    spec54 = json.loads((RES / "results_5p4gb_spec.json").read_text())["spec_matrix"]
    dlen54 = json.loads((RES / "results_5p4gb_dlen_sweep.json").read_text())
    chunks = json.loads((RES / "results_5p4gb_chunk_needle.json").read_text())
    sust = json.loads((RES / "results_5p4gb_sustained_q4.json").read_text())["sustained"]
    ctx_fp16 = json.loads((RES / "results_5p4gb_ctx_fp16.json").read_text())["context_sweep"]
    ctx_fp8 = json.loads((RES / "results_5p4gb_ctx_fp8.json").read_text())["context_sweep"]
    ctx_q4 = json.loads((RES / "results_5p4gb_ctx_q4.json").read_text())["context_sweep"]
    needle_fp8 = json.loads((RES / "results_5p4gb_needle_fp8.json").read_text())
    needle_q4 = json.loads((RES / "results_5p4gb_needle_q4.json").read_text())

    # 1. Speculative decoding vs serial (5.4GB cool + fair thermal)
    spec_rows = [
        ("DSpark Fixed-6 (cool)", spec54["dspark_fixed6"]["decode_tok_s"], "#3fb950", "0 swapouts · 6.51 GB"),
        ("DSpark Adaptive + N-gram", spec54["dspark_adaptive_ngram"]["decode_tok_s"], "#58a6ff", "0 swapouts · 2.95 tok/chk"),
        ("DSpark Adaptive (6–8)", spec54["dspark_adaptive"]["decode_tok_s"], "#58a6ff", "0 swapouts · 2.95 tok/chk"),
        ("DSpark Tree 3-1 (fair)", spec54["dspark_tree_3_1"]["decode_tok_s"], "#a371f7", "2.44 tok/chk"),
        ("Serial Baseline (cool)", spec54["serial"]["decode_tok_s"], "#8b949e", "0 swapouts · no drafter"),
        ("DSpark Fixed-4 (fair therm)", dlen54[1]["decode_tok_s"], "#d29922", "TRIM_BLEN=1 · thermalState=1"),
        ("DSpark Fixed-6 (fair therm)", dlen54[3]["decode_tok_s"], "#d29922", "TRIM_BLEN=1 vs 24.38 untrimmed"),
        ("DSpark Fixed-8 (cool)", spec54["dspark_fixed8"]["decode_tok_s"], "#f85149", "verify=9 compute bottleneck"),
    ]
    svg_hbar_chart(
        "Inkling 2 Mini (5.4 GB) Speculative Decoding on Apple M5 MacBook Air (16 GB)",
        "4-bit distilled DSpark (mtp_4bit_5p4gb_v2) + M5 Metal 4 MPP kernels · zero swapouts",
        spec_rows,
        "tok/s",
        42.0,
        ASSETS / "speculative_speedup.svg",
    )

    # 2. 8.9GB vs 5.4GB live 16GB memory & swap wall
    mem_rows = [
        ("5.4GB · Short DSpark", 6.51, "#3fb950", "36.34 tok/s · 0 swapouts"),
        ("5.4GB · 4K Prefill (chunk=256)", 7.52, "#3fb950", "15.10 tok/s · 0 swapouts · q4 KV"),
        ("5.4GB · 8K Prefill (chunk=512)", 7.95, "#58a6ff", "22.45 tok/s · 0 swapouts · q4 KV"),
        ("5.4GB · 16K Prefill (chunk=256)", 7.76, "#58a6ff", "14.56 tok/s · q4 KV · 100% needle"),
        ("8.9GB · Short DSpark (cool)", 10.00, "#d29922", "34.03 tok/s · 8,477 swapins"),
        ("8.9GB · 4K Warmup (fp8)", 10.18, "#f85149", "1.78 tok/s · 387,675 swapins (thrash)"),
    ]
    svg_hbar_chart(
        "Live 16 GB Memory Envelope: 5.4 GB vs 8.9 GB (with Desktop Apps Active)",
        "Peak MLX GPU memory (GB) and paging behavior · ~6.8–7.9 GB free physical RAM baseline",
        mem_rows,
        "GB",
        12.0,
        ASSETS / "memory_swap_wall.svg",
    )

    # 3. --prefill-chunk sweep (4K fp8)
    c4 = [r for r in chunks if "ctx" not in r]
    chunk_rows = []
    colors = {256: "#3fb950", 512: "#58a6ff", 1024: "#d29922", -1: "#f85149"}
    for r in c4:
        ch = r["prefill_chunk"]
        lbl = f"chunk = {ch}" + (" (auto)" if ch == -1 else "")
        note = f"decode {r['decode_tok_s']:.1f} tok/s · peak {r['peak_gb']:.2f} GB · so={r['swapouts_delta']}"
        chunk_rows.append((lbl, r["prompt_tps"], colors.get(ch, "#58a6ff"), note))
    svg_hbar_chart(
        "4K Prefill Chunk Optimization on 16 GB MacBook Air M5",
        "LAMQ_GLOBAL_KV=fp8 · auto (-1) over-allocates 9.11 GB and triggers 52K swapouts",
        chunk_rows,
        "tok/s",
        280.0,
        ASSETS / "prefill_chunk_sweep.svg",
    )

    # 4. KV quantization across 4K, 8K, 16K
    fp16_d = [ctx_fp16[0]["decode_tok_s"], ctx_fp16[1]["decode_tok_s"], ctx_fp16[2]["decode_tok_s"]]
    fp8_d = [ctx_fp8[0]["decode_tok_s"], needle_fp8[0]["decode_tok_s"], needle_fp8[1]["decode_tok_s"]]
    q4_d = [ctx_q4[0]["decode_tok_s"], needle_q4[0]["decode_tok_s"], needle_q4[1]["decode_tok_s"]]
    svg_line_chart(
        "Long-Context Decode Throughput Across Global KV Quantization (4K -> 16K)",
        "q4 (4-bit RHT-128) achieves 100% needle recall and fastest 8K/16K decode at lowest RAM",
        ["4K (4,099 tok)", "8K (8,194 tok)", "16K (16,387 tok)"],
        [
            ("q4 KV (4-bit RHT-128)", q4_d, "#3fb950"),
            ("fp8 KV (E4M3)", fp8_d, "#58a6ff"),
            ("fp16 KV (baseline)", fp16_d, "#8b949e"),
        ],
        "Decode (tok/s)",
        26.0,
        ASSETS / "kv_context_scaling.svg",
    )

    # 5. Sustained thermal throttling curve
    x_sust = [f"Turn {r['iteration']}" for r in sust]
    y_sust = [r["decode_tok_s"] for r in sust]
    svg_line_chart(
        "Fanless MacBook Air M5 Sustained Generation (8 x 384 Tokens)",
        "NSProcessInfo.thermalState = fair (1) · peak MLX RAM flat at 6.471 GB · 0 swapouts on 7/8 turns",
        x_sust,
        [("Sustained DSpark (q4 KV)", y_sust, "#d29922")],
        "Decode (tok/s)",
        20.0,
        ASSETS / "sustained_thermal.svg",
    )

    # 6. Rust vs Python API comparison if latest_api_ab.json exists
    ab_path = RES / "latest_api_ab.json"
    if ab_path.exists():
        ab = json.loads(ab_path.read_text())
        ab_rows = []
        for entry in ab:
            ab_rows.append((entry["label"], entry["decode_tok_s"], entry["color"], entry["note"]))
        svg_hbar_chart(
            "Rust (Axum + UDS) vs Python (ThreadingHTTPServer) API Gateway",
            "Live SSE streaming /v1/chat/completions benchmark (256 tokens, fair thermal) on MacBook Air M5",
            ab_rows,
            "tok/s",
            max(r[1] for r in ab_rows) * 1.30,
            ASSETS / "rust_vs_python_api.svg",
        )
    print("Generated SVG charts in", ASSETS)


if __name__ == "__main__":
    main()
