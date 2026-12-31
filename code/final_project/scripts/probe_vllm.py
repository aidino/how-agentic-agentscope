#!/usr/bin/env python3
"""Probe any OpenAI-compatible local LLM server (vLLM or llama-server GGUF).

Checks GET /v1/models (auto-resolving the active model ID when --model is omitted),
runs a plain completion, a reasoning-content check, and a tool-call completion,
and reports tok/s, latency, tool-call parse pass/fail, and current nvidia-smi VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any


def _default_base_url() -> str:
    return (
        os.environ.get("LOCAL_LLM_BASE_URL")
        or os.environ.get("VLLM_BASE_URL")
        or "http://127.0.0.1:8000/v1"
    ).rstrip("/")


def _default_api_key() -> str:
    return (
        os.environ.get("LOCAL_LLM_API_KEY")
        or os.environ.get("VLLM_API_KEY")
        or "local-vllm"
    )


def _query_nvidia_smi() -> dict[str, Any] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 5:
        return {"raw": first_line}
    return {
        "name": parts[0],
        "memory_total_mib": int(parts[1]),
        "memory_used_mib": int(parts[2]),
        "memory_free_mib": int(parts[3]),
        "utilization_gpu_pct": int(parts[4]),
    }


def _extract_reasoning_info(msg: Any) -> dict[str, Any]:
    structured = getattr(msg, "reasoning_content", None)
    if not structured:
        extra = getattr(msg, "model_extra", None) or {}
        if isinstance(extra, dict):
            structured = extra.get("reasoning_content") or extra.get("reasoning")
    content = getattr(msg, "content", None) or ""
    has_inline_thought = "<|channel>thought" in content
    structured_text = str(structured).strip() if structured else ""
    return {
        "has_structured_reasoning": bool(structured_text),
        "structured_reasoning_chars": len(structured_text),
        "structured_reasoning_preview": structured_text[:240] if structured_text else None,
        "has_inline_thought_tag": has_inline_thought,
    }


def _compute_usage_and_tps(resp: Any, elapsed_s: float) -> dict[str, Any]:
    usage = getattr(resp, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    total_tokens = getattr(usage, "total_tokens", None) if usage else None
    tok_per_s = (
        round(completion_tokens / elapsed_s, 2)
        if isinstance(completion_tokens, int) and completion_tokens > 0 and elapsed_s > 0
        else None
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tok_per_s": tok_per_s,
    }


def _compute_overall_ok(report: dict[str, Any]) -> bool:
    return bool(
        report["models_endpoint"].get("ok")
        and report["plain_completion"].get("ok")
        and report["reasoning_check"].get("ok")
        and report["tool_call_check"].get("ok")
    )


def run_probe(
    *,
    base_url: str,
    api_key: str,
    model_override: str | None,
    timeout: float,
    max_tokens: int,
) -> dict[str, Any]:
    import httpx
    from openai import OpenAI

    normalized_url = base_url.rstrip("/")
    report: dict[str, Any] = {
        "base_url": normalized_url,
        "requested_model": model_override,
        "resolved_model": None,
        "nvidia_smi": _query_nvidia_smi(),
        "models_endpoint": {"ok": False},
        "plain_completion": {"ok": False},
        "reasoning_check": {"ok": False},
        "tool_call_check": {"ok": False},
        "overall_ok": False,
    }

    # 1. GET /v1/models
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=min(timeout, 15.0)) as http_client:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = http_client.get(f"{normalized_url}/models", headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            r.raise_for_status()
            payload = r.json()
            model_ids = [
                str(item.get("id"))
                for item in (payload.get("data") or [])
                if isinstance(item, dict) and item.get("id")
            ]
            resolved = model_override or (model_ids[0] if model_ids else None)
            report["resolved_model"] = resolved
            report["models_endpoint"] = {
                "ok": bool(resolved),
                "status_code": r.status_code,
                "latency_ms": latency_ms,
                "models": model_ids,
            }
    except Exception as exc:
        report["models_endpoint"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        return report

    active_model = report["resolved_model"]
    if not active_model:
        return report

    with OpenAI(base_url=normalized_url, api_key=api_key, timeout=timeout) as client:
        # 2. Plain completion
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=active_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a concise technical assistant.",
                    },
                    {
                        "role": "user",
                        "content": "Briefly explain in 2 Vietnamese sentences why sandboxing matters for a server-monitoring AI agent.",
                    },
                ],
                temperature=0.2,
                max_tokens=max_tokens,
            )
            elapsed_s = time.perf_counter() - t0
            choice = resp.choices[0]
            msg = choice.message
            content = (msg.content or "").strip()
            usage_stats = _compute_usage_and_tps(resp, elapsed_s)
            reasoning_info = _extract_reasoning_info(msg)
            report["plain_completion"] = {
                "ok": bool(content),
                "latency_s": round(elapsed_s, 3),
                "finish_reason": choice.finish_reason,
                **usage_stats,
                "reasoning": reasoning_info,
                "content_preview": content[:320],
            }
        except Exception as exc:
            report["plain_completion"] = {
                "ok": False,
                "latency_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }

        # 3. Reasoning check
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=active_model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "A server uses 1.4 GiB idle RAM, each worker uses 0.6 GiB, and total RAM is 8 GiB "
                            "with a 1.0 GiB safety reserve. What is the maximum integer number of workers? "
                            "Show the final integer clearly."
                        ),
                    }
                ],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            elapsed_s = time.perf_counter() - t0
            choice = resp.choices[0]
            msg = choice.message
            content = (msg.content or "").strip()
            usage_stats = _compute_usage_and_tps(resp, elapsed_s)
            reasoning_info = _extract_reasoning_info(msg)
            # (8 - 1.0 - 1.4) / 0.6 = 5.6 / 0.6 = 9.33 -> 9 workers
            report["reasoning_check"] = {
                "ok": bool(content) and bool(re.search(r"\b9\b", content)),
                "expected_answer": "9",
                "latency_s": round(elapsed_s, 3),
                "finish_reason": choice.finish_reason,
                **usage_stats,
                "reasoning": reasoning_info,
                "content_preview": content[:320],
            }
        except Exception as exc:
            report["reasoning_check"] = {
                "ok": False,
                "latency_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }

        # 4. Tool-calling check
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_server_metrics",
                    "description": "Fetch live metrics for a monitored Linux host.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "host": {
                                "type": "string",
                                "description": "Hostname or IP, e.g. prod-web-01",
                            },
                            "metric": {
                                "type": "string",
                                "enum": ["cpu", "memory", "disk", "load"],
                                "description": "Metric to retrieve",
                            },
                        },
                        "required": ["host", "metric"],
                    },
                },
            }
        ]
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=active_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Use the provided tool to answer infrastructure metric requests.",
                    },
                    {
                        "role": "user",
                        "content": "Check current cpu usage on host prod-web-01.",
                    },
                ],
                tools=tools,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=max_tokens,
            )
            elapsed_s = time.perf_counter() - t0
            choice = resp.choices[0]
            msg = choice.message
            tool_calls = list(msg.tool_calls or [])
            usage_stats = _compute_usage_and_tps(resp, elapsed_s)
            reasoning_info = _extract_reasoning_info(msg)

            parsed_args: dict[str, Any] | None = None
            parse_ok = False
            tool_name: str | None = None
            raw_args: str | None = None
            if tool_calls:
                fn = tool_calls[0].function
                tool_name = fn.name
                raw_args = fn.arguments
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                        parse_ok = (
                            tool_name == "get_server_metrics"
                            and isinstance(loaded.get("host"), str)
                            and isinstance(loaded.get("metric"), str)
                        )
                except json.JSONDecodeError:
                    parse_ok = False

            report["tool_call_check"] = {
                "ok": parse_ok,
                "latency_s": round(elapsed_s, 3),
                "finish_reason": choice.finish_reason,
                **usage_stats,
                "tool_call_count": len(tool_calls),
                "tool_name": tool_name,
                "raw_arguments": raw_args,
                "parsed_arguments": parsed_args,
                "reasoning": reasoning_info,
                "content_preview": (msg.content or "")[:200],
            }
        except Exception as exc:
            report["tool_call_check"] = {
                "ok": False,
                "latency_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }

    # Refresh VRAM reading after inference.
    report["nvidia_smi_after"] = _query_nvidia_smi()
    report["overall_ok"] = _compute_overall_ok(report)
    return report


def _print_readable_summary(report: dict[str, Any]) -> None:
    print("=== Local LLM Server Probe Summary ===")
    print(f"Base URL:       {report['base_url']}")
    print(f"Resolved model: {report['resolved_model']}")
    print(f"Overall OK:     {report['overall_ok']}")
    print(f"/v1/models:     {'PASS' if report['models_endpoint'].get('ok') else 'FAIL'}")

    plain = report["plain_completion"]
    print(
        f"Plain chat:     {'PASS' if plain.get('ok') else 'FAIL'} "
        f"| latency={plain.get('latency_s')}s | tok/s={plain.get('tok_per_s')} "
        f"| tokens={plain.get('completion_tokens')}"
    )

    reason = report["reasoning_check"]
    r_info = reason.get("reasoning") or {}
    print(
        f"Reasoning:      {'PASS' if reason.get('ok') else 'FAIL'} "
        f"| latency={reason.get('latency_s')}s | tok/s={reason.get('tok_per_s')} "
        f"| structured={r_info.get('has_structured_reasoning')} "
        f"({r_info.get('structured_reasoning_chars')} chars) "
        f"| inline_tag={r_info.get('has_inline_thought_tag')}"
    )

    tc = report["tool_call_check"]
    print(
        f"Tool call:      {'PASS' if tc.get('ok') else 'FAIL'} "
        f"| latency={tc.get('latency_s')}s | tok/s={tc.get('tok_per_s')} "
        f"| name={tc.get('tool_name')} | args={tc.get('parsed_arguments')}"
    )

    gpu = report.get("nvidia_smi_after") or report.get("nvidia_smi")
    if isinstance(gpu, dict) and "memory_used_mib" in gpu:
        print(
            f"GPU VRAM:       {gpu['name']} | {gpu['memory_used_mib']} / "
            f"{gpu['memory_total_mib']} MiB used ({gpu['memory_free_mib']} MiB free)"
        )
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe an OpenAI-compatible local LLM server (vLLM or llama-server GGUF)."
    )
    parser.add_argument(
        "--base-url",
        default=_default_base_url(),
        help="OpenAI-compatible base URL (default: LOCAL_LLM_BASE_URL or http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--api-key",
        default=_default_api_key(),
        help="API key / bearer token (default: LOCAL_LLM_API_KEY or local-vllm)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit model ID (default: auto-resolve first ID from GET /v1/models)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds (default: 120.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="max_tokens per probe request (default: 1024)",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the JSON report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_probe(
        base_url=args.base_url,
        api_key=args.api_key,
        model_override=args.model,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
    )
    if not args.json_only:
        _print_readable_summary(report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
