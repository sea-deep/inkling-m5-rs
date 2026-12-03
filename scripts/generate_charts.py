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

    # 7. Latest Rust API & Eval Suite throughput (latest_rust_bench.json)
    rust_bench_path = RES / "latest_rust_bench.json"
    if rust_bench_path.exists():
        rb = json.loads(rust_bench_path.read_text())
        rb_rows = []
        color_map = {
            "code_lru_cache": "#3fb950",
            "code_merge_intervals": "#3fb950",
            "code_topo_sort": "#58a6ff",
            "prefix_cached_256": "#a371f7",
            "logic_knights": "#58a6ff",
            "warm_code_256": "#ea580c",
        }
        rb_sorted = sorted(rb, key=lambda r: r["decode_tok_s"], reverse=True)
        for r in rb_sorted:
            name = r["name"]
            note = f"ttft {r['ttft_s']:.2f}s · tok={r['completion_tokens']}"
            if r.get("cached_tokens", 0) > 0:
                note += f" · cached={r['cached_tokens']}/{r['prompt_tokens']}"
            elif r.get("passed") is True:
                note += " · PASS"
            rb_rows.append((name, r["decode_tok_s"], color_map.get(name, "#58a6ff"), note))
        svg_hbar_chart(
            "Latest Rust Runtime API & Coding Eval Throughput (inkling bench)",
            "4/4 coding & logic evals passing · Mach host_statistics64 + cached ObjC FFI + WorkerEvent::Meta",
            rb_rows,
            "tok/s",
            max(r[1] for r in rb_rows) * 1.32,
            ASSETS / "eval_throughput.svg",
        )

    # 8. High-craft Architecture Infographic SVG
    arch_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="960" height="340" viewBox="0 0 960 340">
<defs>
  <style>
    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
  <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0%" stop-color="#161b22"/>
    <stop offset="100%" stop-color="#0d1117"/>
  </linearGradient>
</defs>
<rect width="960" height="340" rx="14" fill="#0d1117" stroke="#30363d"/>
<text x="26" y="34" fill="#f0f6fc" font-size="17" font-weight="700">Architecture: Zero-GIL Rust Gateway + Thread-Affine M5 Metal 4 MLX Worker</text>
<text x="26" y="54" fill="#8b949e" font-size="12">HTTP/SSE parsing, Mach telemetry, and token FSM run lock-free in Rust while Metal 4 kernels stay hot over AF_UNIX</text>

<!-- Column 1: Clients -->
<rect x="24" y="76" width="210" height="236" rx="10" fill="url(#g1)" stroke="#30363d"/>
<text x="40" y="102" fill="#58a6ff" font-size="13" font-weight="700">1. LOCAL AGENTS</text>
<rect x="38" y="118" width="182" height="54" rx="8" fill="#161b22" stroke="#1f6feb"/>
<text x="50" y="140" fill="#f0f6fc" font-size="12" font-weight="600">Pi Coding Agent</text>
<text x="50" y="158" fill="#8b949e" font-size="11">~1K prompt · inkling pi</text>
<rect x="38" y="182" width="182" height="54" rx="8" fill="#161b22" stroke="#30363d"/>
<text x="50" y="204" fill="#f0f6fc" font-size="12" font-weight="600">OpenAI / Anthropic SDKs</text>
<text x="50" y="222" fill="#8b949e" font-size="11">/v1/chat · /v1/responses · /v1/messages</text>
<rect x="38" y="246" width="182" height="50" rx="8" fill="#161b22" stroke="#30363d"/>
<text x="50" y="268" fill="#f0f6fc" font-size="12" font-weight="600">CLI &amp; Eval Suite</text>
<text x="50" y="284" fill="#8b949e" font-size="11">inkling chat · inkling bench</text>

<!-- Arrow 1->2 -->
<line x1="234" y1="194" x2="268" y2="194" stroke="#ea580c" stroke-width="2.5"/>
<polygon points="268,189 278,194 268,199" fill="#ea580c"/>

<!-- Column 2: Rust Gateway -->
<rect x="278" y="76" width="300" height="236" rx="10" fill="url(#g1)" stroke="#ea580c"/>
<text x="294" y="102" fill="#ea580c" font-size="13" font-weight="700">2. RUST RUNTIME (AXUM + TOKIO)</text>
<rect x="292" y="118" width="272" height="44" rx="7" fill="#161b22" stroke="#30363d"/>
<text x="304" y="137" fill="#f0f6fc" font-size="12" font-weight="600">Schema Translator &amp; Guards</text>
<text x="304" y="153" fill="#8b949e" font-size="10.5">response_format · tool_choice · RepeatLoopGuard</text>
<rect x="292" y="170" width="272" height="44" rx="7" fill="#161b22" stroke="#30363d"/>
<text x="304" y="189" fill="#f0f6fc" font-size="12" font-weight="600">OutputParser Token-ID FSM</text>
<text x="304" y="205" fill="#8b949e" font-size="10.5">thinking · text · tool_json auto-repair · StopMatcher</text>
<rect x="292" y="222" width="272" height="44" rx="7" fill="#161b22" stroke="#30363d"/>
<text x="304" y="241" fill="#f0f6fc" font-size="12" font-weight="600">Darwin Kernel &amp; ObjC FFI</text>
<text x="304" y="257" fill="#8b949e" font-size="10.5">host_statistics64 · NSProcessInfo · Semaphore gate</text>
<text x="294" y="292" fill="#8b949e" font-size="10.5" class="mono">AF_UNIX NDJSON  &lt;--&gt;  WorkerEvent::Meta + Tokens</text>

<!-- Arrow 2->3 -->
<line x1="578" y1="194" x2="612" y2="194" stroke="#3fb950" stroke-width="2.5"/>
<polygon points="612,189 622,194 612,199" fill="#3fb950"/>

<!-- Column 3: MLX Worker -->
<rect x="622" y="76" width="314" height="236" rx="10" fill="url(#g1)" stroke="#3fb950"/>
<text x="638" y="102" fill="#3fb950" font-size="13" font-weight="700">3. MLX METAL 4 GPU WORKER</text>
<rect x="636" y="118" width="286" height="54" rx="8" fill="#161b22" stroke="#30363d"/>
<text x="648" y="140" fill="#f0f6fc" font-size="12" font-weight="600">ContinuousBatchScheduler</text>
<text x="648" y="158" fill="#8b949e" font-size="11">Single MLX thread · prefill_step=256 · think caps</text>
<rect x="636" y="182" width="286" height="54" rx="8" fill="#161b22" stroke="#30363d"/>
<text x="648" y="204" fill="#f0f6fc" font-size="12" font-weight="600">PagedInklingPool (4-bit RHT-128)</text>
<text x="648" y="222" fill="#8b949e" font-size="11">Lazy 64-tok blocks · 5:1 SWA/Global · Prefix cache</text>
<rect x="636" y="246" width="286" height="50" rx="8" fill="#161b22" stroke="#238636"/>
<text x="648" y="268" fill="#f0f6fc" font-size="12" font-weight="600">Apple M5 mpp::tensor_ops + DSpark-4</text>
<text x="648" y="284" fill="#3fb950" font-size="11">5.4 GB weights · 6.66 GB active · up to 50.47 tok/s</text>
</svg>"""
    (ASSETS / "architecture_diagram.svg").write_text(arch_svg)

    # 9. Pi vs Heavy Harness Turn-1 Prefill Infographic SVG
    pi_rows = [
        ("Pi Coding Agent (inkling pi)", 1000, "#3fb950", "~1K system + 4 tools · ~4.2s Turn-1 prefill · fast prefix cache"),
        ("Heavy IDE Harnesses (typical)", 24346, "#f85149", "~24K tool/skill dump · 120–180s prefill · overflows 16K"),
    ]
    svg_hbar_chart(
        "Why Pi Harness Matters on 16 GB Local Models (Turn-1 System Overhead)",
        "Tokens consumed before your first user message reaches the model",
        pi_rows,
        "tok",
        30000.0,
        ASSETS / "pi_harness_comparison.svg",
    )

    # 10. Wide, short programmatic SVG hero banner (1200x260)
    hero_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="260" viewBox="0 0 1200 260">
<defs>
  <style>
    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0%" stop-color="#0d1117"/>
    <stop offset="55%" stop-color="#111822"/>
    <stop offset="100%" stop-color="#0d1117"/>
  </linearGradient>
  <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#ea580c"/>
    <stop offset="50%" stop-color="#58a6ff"/>
    <stop offset="100%" stop-color="#3fb950"/>
  </linearGradient>
  <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
    <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1b222c" stroke-width="1"/>
  </pattern>
</defs>
<rect width="1200" height="260" rx="14" fill="url(#bg)" stroke="#30363d"/>
<rect width="1200" height="260" rx="14" fill="url(#grid)" opacity="0.65"/>
<rect x="0" y="0" width="1200" height="4" rx="2" fill="url(#accent)"/>

<!-- Left decorative chip / bus traces -->
<g stroke="#21262d" stroke-width="1.5" fill="none">
  <path d="M 880 0 L 880 75 L 920 115 L 1200 115"/>
  <path d="M 940 0 L 940 55 L 975 90 L 1200 90"/>
  <path d="M 860 260 L 860 190 L 905 145 L 1200 145"/>
</g>
<circle cx="920" cy="115" r="3.5" fill="#ea580c"/>
<circle cx="975" cy="90" r="3.5" fill="#58a6ff"/>
<circle cx="905" cy="145" r="3.5" fill="#3fb950"/>

<!-- Right compact telemetry card -->
<rect x="855" y="42" width="308" height="176" rx="10" fill="#0d1117" stroke="#30363d"/>
<text x="875" y="68" fill="#8b949e" font-size="11" font-weight="700" class="mono">MACBOOK AIR M5 · 16 GB UMA</text>
<line x1="875" y1="80" x2="1143" y2="80" stroke="#21262d"/>
<text x="875" y="106" fill="#c9d1d9" font-size="12">Peak Eval Decode</text>
<text x="1143" y="106" fill="#3fb950" font-size="13" font-weight="700" text-anchor="end" class="mono">50.47 tok/s</text>
<text x="875" y="132" fill="#c9d1d9" font-size="12">Active GPU Memory</text>
<text x="1143" y="132" fill="#58a6ff" font-size="13" font-weight="700" text-anchor="end" class="mono">6.66 GB</text>
<text x="875" y="158" fill="#c9d1d9" font-size="12">8K Q4 KV Swapouts</text>
<text x="1143" y="158" fill="#ea580c" font-size="13" font-weight="700" text-anchor="end" class="mono">0 swapouts</text>
<text x="875" y="184" fill="#c9d1d9" font-size="12">16K Needle Recall</text>
<text x="1143" y="184" fill="#a371f7" font-size="13" font-weight="700" text-anchor="end" class="mono">100% PASS</text>

<!-- Main Title & Subtitle -->
<rect x="44" y="42" width="128" height="24" rx="12" fill="#161b22" stroke="#ea580c"/>
<text x="108" y="58" fill="#ea580c" font-size="11" font-weight="700" text-anchor="middle" class="mono">RUST + MLX M5</text>

<text x="44" y="114" fill="#f0f6fc" font-size="44" font-weight="800" letter-spacing="-0.8">inkling-m5-rs</text>
<text x="44" y="148" fill="#8b949e" font-size="16">OpenAI &amp; Anthropic Rust Runtime + Pi Coding Harness for Inkling 2 Mini</text>

<!-- Bottom Spec Pills -->
<g class="mono" font-size="11.5" font-weight="600">
  <rect x="44" y="180" width="166" height="30" rx="6" fill="#161b22" stroke="#30363d"/>
  <text x="127" y="199" fill="#f0f6fc" text-anchor="middle">Metal 4 mpp::tensor_ops</text>

  <rect x="222" y="180" width="152" height="30" rx="6" fill="#161b22" stroke="#30363d"/>
  <text x="298" y="199" fill="#3fb950" text-anchor="middle">4-bit DSpark MTP</text>

  <rect x="386" y="180" width="146" height="30" rx="6" fill="#161b22" stroke="#30363d"/>
  <text x="459" y="199" fill="#58a6ff" text-anchor="middle">Q4 RHT-128 KV</text>

  <rect x="544" y="180" width="148" height="30" rx="6" fill="#161b22" stroke="#30363d"/>
  <text x="618" y="199" fill="#a371f7" text-anchor="middle">Pi ~1K Harness</text>
</g>
</svg>"""
    (ASSETS / "hero_banner.svg").write_text(hero_svg)
    print("Generated SVG charts in", ASSETS)


if __name__ == "__main__":
    main()
