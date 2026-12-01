#!/usr/bin/env python3
"""Minimal persistent MLX Metal 4 GPU worker speaking NDJSON over a Unix Domain Socket."""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx

EFFORT_THINKING_CAPS: dict[str, int] = {
    "none": 0,
    "minimal": 128,
    "low": 384,
    "medium": 960,
    "high": 2048,
    "xhigh": 3072,
    "max": 4096,
}

SPECIAL_NAMES = {
    "eos": "<|content_model_end_sampling|>",
    "model": "<|message_model|>",
    "user": "<|message_user|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
    "thinking": "<|content_thinking|>",
    "text": "<|content_text|>",
    "tool_json": "<|content_invoke_tool_json|>",
    "tool_text": "<|content_invoke_tool_text|>",
    "end": "<|end_message|>",
}


def _decode_safe(hf_tok: Any, pending: list[int], tid: int, special_set: set[int]) -> str:
    if tid in special_set:
        if pending:
            pending.clear()
        return ""
    pending.append(tid)
    txt = hf_tok.decode(pending, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if txt and not txt.endswith("\ufffd"):
        pending.clear()
        return txt
    return ""


def _flush_safe(hf_tok: Any, pending: list[int]) -> str:
    if not pending:
        return ""
    txt = hf_tok.decode(pending, skip_special_tokens=False, clean_up_tokenization_spaces=False).replace("\ufffd", "")
    pending.clear()
    return txt


def _parse_effort(raw_effort: Any) -> tuple[str | float, int | None]:
    s = str(raw_effort or "medium").strip().lower()
    if s in EFFORT_THINKING_CAPS:
        return s, EFFORT_THINKING_CAPS[s]
    try:
        v = min(0.99, max(0.0, float(s)))
        cap = 0 if v <= 0.0 else int(128 + v * 2944)
        return v, cap
    except ValueError:
        return s, 960


def _tokenize_messages(tok: Any, messages: list[dict[str, Any]], tools: Any, effort_val: str | float) -> list[int]:
    kw: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "reasoning_effort": effort_val,
    }
    if tools:
        kw["tools"] = tools
    enc = tok.apply_chat_template(messages, **kw)
    if isinstance(enc, dict) or hasattr(enc, "input_ids"):
        enc = enc["input_ids"]
    return [int(x) for x in enc]


def _group_non_system_turns(tail: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    i = 0
    n = len(tail)
    while i < n:
        grp = [tail[i]]
        if tail[i].get("role") == "assistant" and tail[i].get("tool_calls"):
            i += 1
            while i < n and tail[i].get("role") == "tool":
                grp.append(tail[i])
                i += 1
        else:
            i += 1
        groups.append(grp)
    return groups


def _fit_messages_to_context(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: Any,
    effort_val: str | float,
    eff_ctx: int,
) -> tuple[list[int], int]:
    """Drop oldest non-system history groups while keeping leading system prefix intact."""
    prompt_ids = _tokenize_messages(tok, messages, tools, effort_val)
    if len(prompt_ids) < eff_ctx:
        return prompt_ids, 0

    sys_end = 0
    while sys_end < len(messages) and messages[sys_end].get("role") == "system":
        sys_end += 1
    sys_prefix = messages[:sys_end]
    groups = _group_non_system_turns(messages[sys_end:])
    if len(groups) <= 1:
        return prompt_ids, 0

    reserve = min(256, max(16, eff_ctx // 16))
    target = max(1, eff_ctx - reserve)

    lo, hi = 1, len(groups) - 1
    best_drop = None
    best_ids: list[int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_msgs = sys_prefix + [m for g in groups[mid:] for m in g]
        cand_ids = _tokenize_messages(tok, cand_msgs, tools, effort_val)
        if len(cand_ids) < target:
            best_drop = mid
            best_ids = cand_ids
            hi = mid - 1
        else:
            lo = mid + 1

    if best_ids is not None and best_drop is not None:
        return best_ids, best_drop

    min_msgs = sys_prefix + groups[-1]
    min_ids = _tokenize_messages(tok, min_msgs, tools, effort_val)
    return min_ids, len(groups) - 1


def _handle_tokenize(tok: Any, send_msg: Any, msg: dict[str, Any], default_effort: str) -> None:
    rid = str(msg.get("id") or "")
    try:
        messages = msg.get("messages") or []
        tools = msg.get("tools") or None
        effort_val, _ = _parse_effort(msg.get("reasoning_effort") or default_effort)
        prompt_ids = _tokenize_messages(tok, messages, tools, effort_val)
        send_msg({"id": rid, "event": "tokenized", "input_tokens": len(prompt_ids)})
    except Exception as exc:
        send_msg({"id": rid, "event": "error", "status": 400, "message": f"chat template error: {exc}"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--drafter-file", required=True)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--max-batch", type=int, default=4)
    ap.add_argument("--dspark-max-batch", type=int, default=4)
    ap.add_argument("--dspark-draft-len", type=int, default=4)
    ap.add_argument("--prefill-step", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--max-thinking-tokens", type=int, default=None)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    stop_flag = threading.Event()
    parent_pid = os.getppid()

    def _on_sig(_signum: int, _frame: Any) -> None:
        stop_flag.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    from runtime_mlx.inkling import ContinuousBatchScheduler
    from runtime_mlx.inkling.fast_kernels import _has_mpp
    from runtime_mlx.inkling.generate import _unwrap_model
    from runtime_mlx.runtime import Runtime

    t0 = time.perf_counter()
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lamq-mlx")

    def _load_on_mlx_thread():
        rt_ = Runtime.load(args.model_dir, drafter=args.drafter_file, verify=True)
        m_ = _unwrap_model(rt_.model)
        tok_ = rt_.tokenizer
        hf_ = getattr(tok_, "_tokenizer", tok_)
        ids_: dict[str, int] = {}
        for k, sym in SPECIAL_NAMES.items():
            tid = hf_.convert_tokens_to_ids(sym)
            if not isinstance(tid, int) or tid < 0:
                raise SystemExit(f"missing special token {sym}")
            ids_[k] = tid
        sched_ = ContinuousBatchScheduler(
            m_,
            drafter=rt_.drafter,
            eos_id=ids_["eos"],
            max_batch=max(1, args.max_batch),
            prefill_step=max(64, args.prefill_step),
            dspark_max_batch=max(0, args.dspark_max_batch),
            dspark_draft_len=max(1, args.dspark_draft_len),
            enable_prefix_cache=not args.no_prefix_cache,
            auto_start=False,
        )
        return (
            rt_,
            m_,
            tok_,
            hf_,
            ids_,
            set(ids_.values()),
            int(m_.lm_head.order_mx.size),
            bool(_has_mpp()),
            round(mx.get_active_memory() / 1e9, 3),
            m_.cfg.global_kv_mode,
            sched_,
        )

    rt, m, tok, hf, ids, special_set, vocab_order_size, has_mpp, active_gb_init, kv_mode, scheduler = (
        mlx_executor.submit(_load_on_mlx_thread).result()
    )
    sched_future = mlx_executor.submit(scheduler.run_forever)

    if not args.no_warmup:
        ev = threading.Event()
        warm_job = {
            "ids": [int(x) for x in tok.apply_chat_template(
                [{"role": "user", "content": "Say OK."}],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="none",
            )],
            "max_tokens": 8,
            "temp": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "use_cache": False,
        }
        q = scheduler.submit(warm_job, ev.is_set)
        while True:
            kind, _ = q.get()
            if kind in ("done", "err"):
                break

    sock_path = Path(args.socket)
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(16)

    ready = {
        "event": "ready",
        "load_s": round(time.perf_counter() - t0, 3),
        "mpp": has_mpp,
        "active_gb": active_gb_init,
        "kv_mode": kv_mode,
        "special_ids": ids,
    }
    print(json.dumps(ready), flush=True)

    conn, _ = srv.accept()
    write_lock = threading.Lock()
    active_cancels: dict[str, threading.Event] = {}

    req_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="uds-req")

    def send_msg(obj: dict[str, Any]) -> None:
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        with write_lock:
            conn.sendall(line)

    def _finish_done(
        rid: str,
        batch_items: list[list[Any]],
        pending_utf8: list[int],
        p_done: dict[str, Any],
        reused: int,
        prompt_s: float,
        finish: str,
        prompt_len: int,
        n_gen: int,
        t_req0: float,
    ) -> None:
        reused_final = int(p_done.get("prompt_cached_tokens", reused) or reused)
        prompt_s_final = float(p_done.get("prefill_s", prompt_s) or prompt_s)
        finish_final = str(p_done.get("finish_reason") or finish)
        rem = _flush_safe(hf, pending_utf8)
        if rem:
            batch_items.append([-1, rem])
        if batch_items:
            send_msg({"id": rid, "event": "tokens", "tokens": batch_items})
        total_s = max(time.perf_counter() - t_req0, 1e-6)
        send_msg({
            "id": rid,
            "event": "done",
            "finish_reason": finish_final,
            "prompt_tokens": prompt_len,
            "completion_tokens": n_gen,
            "cached_tokens": reused_final,
            "prompt_s": round(prompt_s_final, 4),
            "decode_s": round(max(total_s - prompt_s_final, 1e-6), 4),
            "active_gb": round(mx.get_active_memory() / 1e9, 3),
            "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        })

    def handle_request(req: dict[str, Any]) -> None:
        rid = str(req["id"])
        cancel_ev = threading.Event()
        active_cancels[rid] = cancel_ev
        try:
            messages = req.get("messages") or []
            tools = req.get("tools") or None
            effort_val, effort_cap = _parse_effort(req.get("reasoning_effort") or args.reasoning_effort)
            eff_ctx = min(args.context, int(req.get("context_limit") or args.context))
            trimmed_turns = 0
            try:
                if req.get("strict_context"):
                    prompt_ids = _tokenize_messages(tok, messages, tools, effort_val)
                else:
                    prompt_ids, trimmed_turns = _fit_messages_to_context(tok, messages, tools, effort_val, eff_ctx)
            except Exception as tmpl_exc:
                send_msg({"id": rid, "event": "error", "status": 400, "message": f"chat template error: {tmpl_exc}"})
                return
            if not prompt_ids:
                send_msg({"id": rid, "event": "error", "status": 400, "message": "empty prompt"})
                return
            if len(prompt_ids) >= eff_ctx:
                send_msg({
                    "id": rid,
                    "event": "error",
                    "status": 400,
                    "message": f"prompt ({len(prompt_ids)} tokens) exceeds context ({eff_ctx})",
                })
                return
            req_max = int(req.get("max_tokens") or 2048)
            avail_max = max(1, min(req_max, eff_ctx - len(prompt_ids)))
            explicit_mtt = req.get("max_thinking_tokens")
            if explicit_mtt is not None:
                mtt = max(0, int(explicit_mtt))
            elif effort_val == "none" or effort_cap == 0:
                mtt = 0
            elif args.max_thinking_tokens is not None:
                mtt = max(0, int(args.max_thinking_tokens))
            else:
                mtt = effort_cap
            # Always reserve headroom for the final answer / tool call unless caller forced an explicit cap
            if explicit_mtt is None and mtt is not None and mtt > 0:
                if avail_max <= 48:
                    mtt = 0
                else:
                    reserve = max(48, (avail_max * 35) // 100)
                    mtt = min(mtt, max(16, avail_max - reserve))
            job = {
                "ids": prompt_ids,
                "max_tokens": avail_max,
                "temp": float(req.get("temperature") or 0.0),
                "top_p": float(req.get("top_p") if req.get("top_p") is not None else 1.0),
                "top_k": min(int(req.get("top_k") or 0), vocab_order_size),
                "max_thinking_tokens": mtt,
                "use_cache": bool(req.get("cache_prompt", True)),
            }

            t_req0 = time.perf_counter()
            tok_q = scheduler.submit(job, lambda: cancel_ev.is_set() or stop_flag.is_set())
            pending_utf8: list[int] = []
            reused = 0
            prompt_s = 0.0
            n_gen = 0
            finish = "stop"

            while not cancel_ev.is_set() and not stop_flag.is_set():
                try:
                    kind, payload = tok_q.get(timeout=0.25)
                except queue.Empty:
                    continue
                if kind == "meta":
                    reused = int(payload.get("prompt_cached_tokens", 0) or 0)
                    prompt_s = float(payload.get("prefill_s", 0.0) or 0.0)
                    send_msg({
                        "id": rid,
                        "event": "meta",
                        "prompt_tokens": len(prompt_ids),
                        "cached_tokens": reused,
                        "trimmed_turns": trimmed_turns,
                        "prompt_s": round(prompt_s, 4),
                    })
                elif kind == "tok":
                    batch_items: list[list[Any]] = []
                    tid = int(payload)
                    n_gen += 1
                    batch_items.append([tid, _decode_safe(hf, pending_utf8, tid, special_set)])
                    while True:
                        try:
                            k2, p2 = tok_q.get_nowait()
                        except queue.Empty:
                            break
                        if k2 == "tok":
                            t2 = int(p2)
                            n_gen += 1
                            batch_items.append([t2, _decode_safe(hf, pending_utf8, t2, special_set)])
                        elif k2 == "done":
                            _finish_done(
                                rid, batch_items, pending_utf8, p2, reused, prompt_s,
                                finish, len(prompt_ids), n_gen, t_req0,
                            )
                            return
                        elif k2 == "err":
                            send_msg({"id": rid, "event": "error", "status": 500, "message": str(p2)})
                            return
                    send_msg({"id": rid, "event": "tokens", "tokens": batch_items})
                elif kind == "done":
                    _finish_done(
                        rid, [], pending_utf8, payload, reused, prompt_s,
                        finish, len(prompt_ids), n_gen, t_req0,
                    )
                    return
                elif kind == "err":
                    send_msg({"id": rid, "event": "error", "status": 500, "message": str(payload)})
                    return
        except Exception as exc:
            send_msg({"id": rid, "event": "error", "status": 500, "message": str(exc)})
        finally:
            active_cancels.pop(rid, None)

    conn.settimeout(1.0)
    buf = b""
    try:
        while not stop_flag.is_set():
            if parent_pid > 1 and os.getppid() != parent_pid:
                break
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                msg = json.loads(line.decode("utf-8"))
                ev_name = msg.get("event")
                if ev_name == "cancel":
                    ev = active_cancels.get(str(msg.get("id")))
                    if ev is not None:
                        ev.set()
                elif ev_name == "tokenize":
                    req_pool.submit(_handle_tokenize, tok, send_msg, msg, args.reasoning_effort)
                else:
                    req_pool.submit(handle_request, msg)
    finally:
        stop_flag.set()
        for ev in list(active_cancels.values()):
            ev.set()
        req_pool.shutdown(wait=False, cancel_futures=True)
        scheduler.stop()
        try:
            sched_future.result(timeout=5.0)
        except Exception:
            pass
        mlx_executor.shutdown(wait=True, cancel_futures=True)
        conn.close()
        srv.close()
        if sock_path.exists():
            sock_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
