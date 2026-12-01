"""Reproducible M5 16GB benchmark & optimization suite for Inkling 2 Mini (LookAtMyQuant)."""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx


MODEL_REPO = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB"
DRAFTER_REPO = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter"
DRAFTER_FILE = "mtp_4bit_8p9gb_v2.safetensors"


@dataclass
class SystemSnapshot:
    timestamp: float
    rss_mb: float
    mlx_active_gb: float
    mlx_peak_gb: float
    swap_used_mb: float
    swap_total_mb: float
    swapins: int
    swapouts: int
    memory_pressure: int
    memorystatus_level: int
    thermal_warning: str


def _parse_sysctl_int(name: str, default: int = -1) -> int:
    try:
        out = subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
        return int(out)
    except Exception:
        return default


def _parse_swap() -> tuple[float, float]:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL)
        tot = re.search(r"total\s*=\s*([0-9.]+)M", out)
        used = re.search(r"used\s*=\s*([0-9.]+)M", out)
        return (float(used.group(1)) if used else -1.0, float(tot.group(1)) if tot else -1.0)
    except Exception:
        return (-1.0, -1.0)


def _parse_vmstat_swap() -> tuple[int, int]:
    try:
        out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL)
        si = re.search(r"Swapins:\s+(\d+)", out)
        so = re.search(r"Swapouts:\s+(\d+)", out)
        return (int(si.group(1)) if si else -1, int(so.group(1)) if so else -1)
    except Exception:
        return (-1, -1)


def _parse_thermal() -> str:
    try:
        import ctypes, ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        msg = objc.objc_msgSend
        msg.restype = ctypes.c_void_p
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        pi = msg(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        msg_int = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        code = int(msg_int(pi, objc.sel_registerName(b"thermalState")))
        names = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}
        return f"{names.get(code, 'unknown')} ({code})"
    except Exception:
        return "unknown"


def take_snapshot() -> SystemSnapshot:
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    swap_used, swap_total = _parse_swap()
    si, so = _parse_vmstat_swap()
    return SystemSnapshot(
        timestamp=time.time(),
        rss_mb=round(rss_bytes / (1024 * 1024), 1),
        mlx_active_gb=round(mx.get_active_memory() / 1e9, 3),
        mlx_peak_gb=round(mx.get_peak_memory() / 1e9, 3),
        swap_used_mb=round(swap_used, 2),
        swap_total_mb=round(swap_total, 2),
        swapins=si,
        swapouts=so,
        memory_pressure=_parse_sysctl_int("vm.memory_pressure"),
        memorystatus_level=_parse_sysctl_int("kern.memorystatus_level"),
        thermal_warning=_parse_thermal(),
    )


def resolve_cached_paths(
    model_repo: str = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB",
    drafter_file: str = "mtp_4bit_5p4gb_v2.safetensors",
) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download, snapshot_download

    model_dir = Path(snapshot_download(model_repo, local_files_only=True))
    drafter_path = Path(hf_hub_download(DRAFTER_REPO, filename=drafter_file, local_files_only=True))
    if not drafter_path.exists():
        raise FileNotFoundError(f"Drafter file not found in HF cache: {drafter_path}")
    return model_dir, drafter_path


def make_prompt_of_length(tok, target_tokens: int, question: str) -> list[int]:
    """Build a chat-templated prompt with exact `target_tokens` (±8) context and a final needle/question."""
    from runtime_mlx.runtime import encode_prompt

    base_ids = encode_prompt(tok, question, thinking=True)
    if len(base_ids) >= target_tokens:
        return base_ids
    filler = (
        "def process_record(item_id: int, payload: dict[str, float]) -> float:\n"
        "    total = 0.0\n"
        "    for key, val in payload.items():\n"
        "        if val > 0.0:\n"
        "            total += val * ((item_id % 7) + 1)\n"
        "    return total\n\n"
    )
    filler_ids = tok.encode(filler, add_special_tokens=False)
    needle = "The deployment verification token for module_omega_42 is DELTA-9173.\n"
    needle_ids = tok.encode(needle, add_special_tokens=False)
    needed = max(0, target_tokens - len(base_ids) - len(needle_ids))
    reps = (needed // len(filler_ids)) + 1
    body_ids = (filler_ids * reps)[:needed]
    # Place needle around 35% depth inside the context
    split = len(body_ids) // 3
    context_text = tok.decode(body_ids[:split] + needle_ids + body_ids[split:], skip_special_tokens=True)
    full_prompt = f"{context_text}\n\nQuestion: {question}"
    ids = encode_prompt(tok, full_prompt, thinking=True)
    return ids


def run_single(
    rt,
    prompt_ids: list[int],
    *,
    mode: str,
    max_tokens: int = 256,
    temp: float = 0.0,
    prefill_chunk: int = -1,
    adaptive: bool = True,
    draft_len: int | None = None,
    tree: str | None = None,
    ngram: bool = False,
    max_thinking_tokens: int | None = 960,
    prompt_cache=None,
) -> dict[str, Any]:
    from runtime_mlx.inkling.generate import stream_dspark, stream_serial

    mx.reset_peak_memory()
    before = take_snapshot()
    stats: dict[str, Any] = {}
    out_ids: list[int] = []
    t_start = time.perf_counter()
    t_first: float | None = None

    eos_ids = [int(rt.tokenizer.eos_token_id)] if rt.tokenizer.eos_token_id is not None else [200006]
    if mode == "serial":
        it = stream_serial(
            rt.model,
            prompt_ids,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
            temp=temp,
            prefill_chunk=prefill_chunk,
            max_thinking_tokens=max_thinking_tokens,
            stats_out=stats,
            prompt_cache=prompt_cache,
        )
    else:
        it = stream_dspark(
            rt.model,
            rt.drafter,
            prompt_ids,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
            adaptive=adaptive,
            draft_len=draft_len,
            tree=tree,
            temp=temp,
            ngram=ngram,
            prefill_chunk=prefill_chunk,
            max_thinking_tokens=max_thinking_tokens,
            stats_out=stats,
            prompt_cache=prompt_cache,
        )

    for chunk in it:
        if t_first is None and chunk:
            t_first = time.perf_counter()
        out_ids.extend(chunk)
    t_end = time.perf_counter()
    after = take_snapshot()

    text = rt.tokenizer.decode(out_ids, skip_special_tokens=False)
    prompt_s = float(stats.get("prompt_s", 0.0) or 0.0)
    prompt_toks = len(prompt_ids) - int(stats.get("prompt_cached_tokens", 0) or 0)
    prompt_tps = round(prompt_toks / prompt_s, 1) if prompt_s > 0 else 0.0
    ttft_s = round((t_first - t_start) if t_first is not None else (t_end - t_start), 4)

    return {
        "mode": mode,
        "tree": tree,
        "draft_len": draft_len,
        "adaptive": adaptive,
        "ngram": ngram,
        "prefill_chunk": prefill_chunk,
        "prompt_tokens": len(prompt_ids),
        "prompt_cached_tokens": int(stats.get("prompt_cached_tokens", 0) or 0),
        "generated_tokens": len(out_ids),
        "ttft_s": ttft_s,
        "prompt_s": prompt_s,
        "drafter_prompt_s": stats.get("drafter_prompt_s", 0.0),
        "prompt_tps": prompt_tps,
        "decode_tok_s": stats.get("decode_tok_s", 0.0),
        "tokens_per_check": stats.get("tokens_per_check"),
        "median_step_or_round_ms": stats.get("median_round_ms") or stats.get("median_step_ms"),
        "active_gb": after.mlx_active_gb,
        "peak_gb": after.mlx_peak_gb,
        "rss_mb": after.rss_mb,
        "swap_used_delta_mb": round(after.swap_used_mb - before.swap_used_mb, 2),
        "swapins_delta": after.swapins - before.swapins,
        "swapouts_delta": after.swapouts - before.swapouts,
        "memory_pressure": after.memory_pressure,
        "memorystatus_level": after.memorystatus_level,
        "thermal": after.thermal_warning,
        "text_preview": text[-400:],
        "full_text": text,
    }


EVAL_TASKS = [
    {
        "name": "code_merge_intervals",
        "kind": "code",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping or adjacent closed intervals and returns them sorted by start. "
            "Output ONLY a single Python code block."
        ),
        "test": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]\n"
            "assert merge_intervals([(1, 4), (4, 5)]) == [(1, 5)]\n"
            "assert merge_intervals([(5, 7), (1, 2), (2, 6)]) == [(1, 7)]\n"
        ),
    },
    {
        "name": "code_lru_cache",
        "kind": "code",
        "prompt": (
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
            "(returning -1 if absent), and `put(self, key: int, value: int) -> None` in O(1) average time. "
            "Output ONLY a single Python code block."
        ),
        "test": (
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n"
        ),
    },
    {
        "name": "code_topo_sort",
        "kind": "code",
        "prompt": (
            "Write a Python function `kahn_toposort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "for a directed graph with vertices `0..n-1` where `(u, v)` means `u` before `v`. "
            "Return a valid topological order, or `[]` if a cycle exists. Output ONLY a single Python code block."
        ),
        "test": (
            "res = kahn_toposort(4, [(0, 1), (0, 2), (1, 3), (2, 3)])\n"
            "assert len(res) == 4 and res.index(0) < res.index(1) < res.index(3) and res.index(0) < res.index(2) < res.index(3)\n"
            "assert kahn_toposort(2, [(0, 1), (1, 0)]) == []\n"
        ),
    },
    {
        "name": "math_train",
        "kind": "math",
        "prompt": (
            "A train leaves at 09:40 and arrives at 13:05. It stops for 15 minutes in total and covers 248 km. "
            "What is its average moving speed in km/h? Give the exact numeric answer at the end as `ANSWER: <number>`."
        ),
        "expected": "74.4",
    },
    {
        "name": "logic_knights",
        "kind": "math",
        "prompt": (
            "Three people A, B, C are each either a knight (always tells truth) or knave (always lies). "
            "A says: 'B is a knave.' B says: 'A and C are of the same type.' C says: 'I am a knight.' "
            "Wait: can C say 'I am a knight' if C is a knave? Yes, knaves lie. Determine how many knights there are in total. "
            "End with `ANSWER: <integer>`."
        ),
        "expected": "1",
    },
]


def _extract_final_text(raw: str) -> str:
    if "<|content_text|>" in raw:
        raw = raw.split("<|content_text|>")[-1]
    return raw.replace("<|end_message|>", "").replace("<|end_of_text|>", "").strip()


def grade_task(task: dict[str, Any], raw_output: str) -> tuple[bool, str]:
    body = _extract_final_text(raw_output)
    if task["kind"] == "code":
        m = re.findall(r"```(?:python)?\n(.*?)```", body, flags=re.S)
        code = m[-1] if m else body
        script = f"{code}\n\n{task['test']}\nprint('PASS')\n"
        try:
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
            ok = proc.returncode == 0 and "PASS" in proc.stdout
            return ok, proc.stderr.strip()[:200] if not ok else "PASS"
        except Exception as e:
            return False, str(e)
    m = re.findall(r"ANSWER:\s*([0-9]+(?:\.[0-9]+)?)", body)
    got = m[-1] if m else ""
    try:
        ok = abs(float(got) - float(task["expected"])) < 1e-3
    except Exception:
        ok = False
    return ok, f"got={got!r}, expected={task['expected']!r}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-repo", default="shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB")
    ap.add_argument("--kv", default="fp16", choices=["fp16", "fp8", "q4", "lm4", "lm4_2", "lm3"])
    ap.add_argument("--drafter-file", default="mtp_4bit_5p4gb_v2.safetensors")
    ap.add_argument("--trim-blen", action="store_true")
    ap.add_argument("--shared-loop-kv", action="store_true")
    ap.add_argument("--suite", default="all", choices=["all", "spec", "context", "sustained", "eval"])
    ap.add_argument("--out", default="bench_results.json")
    args = ap.parse_args()

    os.environ["LAMQ_GLOBAL_KV"] = args.kv
    if args.trim_blen:
        os.environ["LAMQ_DRAFTER_TRIM_BLEN"] = "1"
    if args.shared_loop_kv:
        os.environ["LAMQ_SHARED_LOOP_KV"] = "1"

    from runtime_mlx.inkling.fast_kernels import _has_mpp
    from runtime_mlx.inkling.generate import PromptCache
    from runtime_mlx.runtime import Runtime, encode_prompt

    model_dir, drafter_path = resolve_cached_paths(args.model_repo, args.drafter_file)
    t_load0 = time.perf_counter()
    rt = Runtime.load(model_dir, drafter=drafter_path, verify=True)
    load_s = round(time.perf_counter() - t_load0, 3)

    report: dict[str, Any] = {
        "device": mx.device_info(),
        "model_repo": args.model_repo,
        "mpp_enabled": _has_mpp(),
        "kv_mode": args.kv,
        "drafter_file": str(drafter_path.name),
        "trim_blen": args.trim_blen,
        "shared_loop_kv": args.shared_loop_kv,
        "load_s": load_s,
        "baseline_snapshot": asdict(take_snapshot()),
    }
    print(f"Loaded in {load_s}s | MPP={report['mpp_enabled']} | KV={args.kv} | active={report['baseline_snapshot']['mlx_active_gb']} GB")

    # 1. Cold vs Warm + Speculative vs Serial matrix
    if args.suite in ("all", "spec"):
        code_prompt = encode_prompt(
            rt.tokenizer,
            "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints and edge-case handling.",
            thinking=True,
        )
        # Cold run (first execution compiles Metal shaders + runs)
        cold = run_single(rt, code_prompt, mode="dspark", max_tokens=256, adaptive=True)
        # Warm runs
        configs = [
            ("serial", dict(mode="serial")),
            ("dspark_adaptive", dict(mode="dspark", adaptive=True, draft_len=None, tree=None, ngram=False)),
            ("dspark_adaptive_ngram", dict(mode="dspark", adaptive=True, draft_len=None, tree=None, ngram=True)),
            ("dspark_fixed6", dict(mode="dspark", adaptive=False, draft_len=6, tree=None, ngram=False)),
            ("dspark_fixed8", dict(mode="dspark", adaptive=False, draft_len=8, tree=None, ngram=False)),
            ("dspark_tree_2_1", dict(mode="dspark", adaptive=False, draft_len=None, tree="2-1", ngram=False)),
            ("dspark_tree_3_1", dict(mode="dspark", adaptive=False, draft_len=None, tree="3-1", ngram=False)),
            ("dspark_tree_3_1_1", dict(mode="dspark", adaptive=False, draft_len=None, tree="3-1-1", ngram=False)),
        ]
        spec_results = {"cold": {k: v for k, v in cold.items() if k != "full_text"}}
        print(f"[cold] ttft={cold['ttft_s']}s decode={cold['decode_tok_s']} tok/s peak={cold['peak_gb']} GB")
        for label, kw in configs:
            r = run_single(rt, code_prompt, max_tokens=256, **kw)
            spec_results[label] = {k: v for k, v in r.items() if k != "full_text"}
            print(
                f"[{label:22s}] ttft={r['ttft_s']:6.3f}s prompt={r['prompt_tps']:7.1f} tok/s "
                f"decode={r['decode_tok_s']:6.2f} tok/s tpc={r['tokens_per_check']} "
                f"peak={r['peak_gb']}GB swap_d={r['swap_used_delta_mb']}MB"
            )
        report["spec_matrix"] = spec_results

    # 2. Context length sweep: 4K, 8K, 16K (using 16GB-safe chunked prefill 256)
    if args.suite in ("all", "context"):
        ctx_results = []
        # Warmup shader compilation on short prompt first
        warm_ids = encode_prompt(rt.tokenizer, "Say OK.", thinking=False)
        run_single(rt, warm_ids, mode="dspark", max_tokens=16, adaptive=True, prefill_chunk=256)
        for target_ctx in (4096, 8192, 16384):
            q = "What is the exact verification token for module_omega_42? Answer in one short sentence."
            p_ids = make_prompt_of_length(rt.tokenizer, target_ctx, q)
            r = run_single(
                rt,
                p_ids,
                mode="dspark",
                max_tokens=128,
                adaptive=True,
                prefill_chunk=256,
                max_thinking_tokens=256,
            )
            needle_ok = "DELTA-9173" in r["full_text"]
            entry = {k: v for k, v in r.items() if k != "full_text"}
            entry["target_ctx"] = target_ctx
            entry["needle_recalled"] = needle_ok
            ctx_results.append(entry)
            print(
                f"[ctx={target_ctx} actual={len(p_ids)} chunk=256] "
                f"ttft={r['ttft_s']:.2f}s prefill={r['prompt_tps']:.1f} tok/s "
                f"decode={r['decode_tok_s']:.2f} tok/s peak={r['peak_gb']}GB "
                f"si={r['swapins_delta']} so={r['swapouts_delta']} "
                f"lvl={r['memorystatus_level']} needle={needle_ok}",
                flush=True,
            )
        report["context_sweep"] = ctx_results

    # 3. Sustained generation & thermal throttling check (8 consecutive 384-token runs)
    if args.suite in ("all", "sustained"):
        sustained = []
        sust_prompt = encode_prompt(
            rt.tokenizer,
            "Implement a complete Python B-tree with insert and search methods, explaining each invariant clearly.",
            thinking=True,
        )
        pcache = PromptCache(max_entries=2)
        for idx in range(8):
            r = run_single(
                rt,
                sust_prompt,
                mode="dspark",
                max_tokens=384,
                adaptive=True,
                ngram=True,
                prompt_cache=pcache,
            )
            entry = {k: v for k, v in r.items() if k != "full_text"}
            entry["iteration"] = idx + 1
            sustained.append(entry)
            print(
                f"[sustained #{idx+1}] ttft={r['ttft_s']:.3f}s cached={r['prompt_cached_tokens']} "
                f"decode={r['decode_tok_s']:.2f} tok/s peak={r['peak_gb']}GB therm={r['thermal']}"
            )
        report["sustained"] = sustained

    # 4. Coding & reasoning accuracy check
    if args.suite in ("all", "eval"):
        eval_out = []
        for task in EVAL_TASKS:
            p_ids = encode_prompt(rt.tokenizer, task["prompt"], thinking=True)
            r = run_single(rt, p_ids, mode="dspark", max_tokens=1536, adaptive=True, max_thinking_tokens=960)
            ok, msg = grade_task(task, r["full_text"])
            eval_out.append({
                "name": task["name"],
                "passed": ok,
                "detail": msg,
                "decode_tok_s": r["decode_tok_s"],
                "generated_tokens": r["generated_tokens"],
            })
            print(f"[eval {task['name']}] passed={ok} decode={r['decode_tok_s']} tok/s ({msg})")
        report["eval"] = eval_out

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
