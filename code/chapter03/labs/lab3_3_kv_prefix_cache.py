"""Lab 3-3 (offline + --live): KV Cache memory formula & đối chiếu Prefix Cache Hit vs Miss trên DeepSeek."""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid

from agentscope.message import SystemMsg, UserMsg

from chapter03.travel_assistant.context_middleware import (
    DEFAULT_CATALOG_PATH,
    build_prefix_stability_report,
    estimate_kv_cache_bytes,
    estimate_tokens,
)
from shared.config import create_deepseek_model


def build_stable_travel_prefix(group_tag: str) -> str:
    """Tạo tiền tố tài liệu du lịch Đà Lạt ổn định > 4.300 token trên cả cl100k_base và DeepSeek."""
    raw_catalog = DEFAULT_CATALOG_PATH.read_text(encoding="utf-8")
    excerpt = raw_catalog[:8500]
    return (
        f"[NHÓM THÍ NGHIỆM: {group_tag}]\n"
        "Bạn là Trợ lý Du lịch Đà Lạt. Hãy đọc kỹ tài liệu tham khảo dưới đây và trả lời cực ngắn "
        "(tối đa 1 dòng) theo yêu cầu ở cuối tin nhắn người dùng, luôn nhắc lại chính xác mã yêu cầu.\n\n"
        + excerpt
    )


def run_offline() -> None:
    print("=== Lab 3-3 (Offline): KV Cache Memory & Prefix Stability Detector ===\n")
    configs = [
        ("MHA 32L, 32 KV heads, T=8192, fp16", 1, 32, 8192, 32, 128, 2),
        ("GQA 32L, 8 KV heads, T=8192, fp16 (ví dụ sách gốc)", 1, 32, 8192, 8, 128, 2),
        ("GQA 32L, 8 KV heads, T=32768, fp16", 1, 32, 32768, 8, 128, 2),
        ("GQA 32L, 8 KV heads, T=8192, fp8 (1 byte)", 1, 32, 8192, 8, 128, 1),
    ]
    print("| Cấu hình | KV Cache Bytes | GiB |")
    print("| --- | ---: | ---: |")
    for label, bsz, layers, seq_len, kv_heads, head_dim, bpe in configs:
        kv_bytes = estimate_kv_cache_bytes(
            batch_size=bsz,
            num_layers=layers,
            seq_len=seq_len,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            bytes_per_element=bpe,
        )
        print(f"| {label} | {kv_bytes:,} | {kv_bytes / (1024**3):.2f} |")

    stable = build_stable_travel_prefix("offline-demo")
    tail_a = stable + "\n\nYêu cầu [REQ-A]: Gợi ý 1 phòng yên tĩnh gần Hồ Xuân Hương."
    tail_b = stable + "\n\nYêu cầu [REQ-B]: Gợi ý 1 phòng tự nhận phòng khu rừng thông."
    head_a = "2026-12-29T09:00:01Z\n" + stable + "\n\nYêu cầu: Gợi ý 1 phòng yên tĩnh."
    head_b = "2026-12-29T09:00:07Z\n" + stable + "\n\nYêu cầu: Gợi ý 1 phòng yên tĩnh."
    rfc_a = "Mon, 29 Dec 2026 09:00:01 +0700\n" + stable + "\n\nYêu cầu: Gợi ý 1 phòng yên tĩnh."
    rfc_b = "Tue, 30 Dec 2026 09:00:07 +0700\n" + stable + "\n\nYêu cầu: Gợi ý 1 phòng yên tĩnh."

    r_stable = build_prefix_stability_report(tail_a, tail_b)
    r_broken_iso = build_prefix_stability_report(head_a, head_b)
    r_broken_rfc = build_prefix_stability_report(rfc_a, rfc_b)
    print("\n=== Đo tỷ lệ trùng tiền tố dài nhất (LCP, `cl100k_base`) ===")
    print(f"- Tiền tố ổn định (đổi cuối):              {r_stable}")
    print(f"- ISO timestamp đầu (trùng '2026-12-29T09:00:'): {r_broken_iso}")
    print(f"- RFC-2822 timestamp đầu:                  {r_broken_rfc}")


async def _call_once(model, system_text: str, user_text: str) -> dict:
    t0 = time.perf_counter()
    resp = await model(
        messages=[
            SystemMsg(name="system", content=system_text),
            UserMsg(name="user", content=user_text),
        ]
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    usage = resp.usage
    inp = int(usage.input_tokens) if usage else 0
    hit = int(usage.cache_input_tokens or 0) if usage else 0
    out = int(usage.output_tokens) if usage else 0
    miss = max(0, inp - hit)
    ratio = (hit / inp * 100.0) if inp > 0 else 0.0
    text = "".join(
        getattr(b, "text", "") for b in resp.content
    ).strip()
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_hit": hit,
        "cache_miss": miss,
        "hit_ratio_pct": ratio,
        "elapsed_ms": elapsed_ms,
        "reply": text,
    }


async def run_live_experiment() -> dict[str, list[dict]]:
    """Chạy đối chiếu thật DeepSeek Prefix Cache: Bố cục ổn định (A1, A2, B, C) vs timestamp đầu (H1, H2)."""
    model = create_deepseek_model(
        model="deepseek-chat",
        temperature=0.0,
        thinking_enable=False,
        max_tokens=40,
    )
    # Non-streaming để lấy trọn vẹn ChatResponse.usage trong 1 lần chờ.
    model.stream = False

    run_id = uuid.uuid4().hex[:8]
    stable_sys = build_stable_travel_prefix(f"stable-{run_id}")
    broken_base = build_stable_travel_prefix(f"broken-{run_id}")

    print(
        f"\n[Độ dài prefix ước lượng cl100k_base]: {estimate_tokens(stable_sys)} tokens "
        f"(run_id={run_id})"
    )

    stable_results: list[dict] = []
    for label, tag in (("A1", "CODE-A"), ("A2", "CODE-A"), ("B", "CODE-B"), ("C", "CODE-C")):
        user_msg = f"Mã yêu cầu: {tag}. Hãy chỉ trả lời đúng mã '{tag}' và tên 1 homestay yên tĩnh."
        res = await _call_once(model, stable_sys, user_msg)
        res["step"] = label
        stable_results.append(res)

    broken_results: list[dict] = []
    for label, ts in (
        ("H1", f"2026-12-29T09:00:01Z-{run_id}-1"),
        ("H2", f"2026-12-29T09:00:09Z-{run_id}-2"),
    ):
        sys_msg = f"{ts}\n" + broken_base
        user_msg = "Mã yêu cầu: CODE-T. Hãy chỉ trả lời đúng mã 'CODE-T' và tên 1 homestay yên tĩnh."
        res = await _call_once(model, sys_msg, user_msg)
        res["step"] = label
        broken_results.append(res)

    print("\n| Bố cục | Bước | Input | Cache Hit | Cache Miss | Hit % | Latency | Trả lời |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for layout, rows in (("Ổn định (đổi cuối)", stable_results), ("Timestamp đầu", broken_results)):
        for r in rows:
            print(
                f"| {layout} | {r['step']} | {r['input_tokens']} | {r['cache_hit']} | "
                f"{r['cache_miss']} | {r['hit_ratio_pct']:.1f}% | {r['elapsed_ms']:.0f} ms | "
                f"{r['reply'][:45]} |"
            )

    return {"stable": stable_results, "broken": broken_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3-3: KV Cache & DeepSeek Prefix Cache")
    parser.add_argument("--live", action="store_true", help="Gọi thật DeepSeek API đo prompt_cache_hit_tokens.")
    args = parser.parse_args()
    if args.live:
        asyncio.run(run_live_experiment())
    else:
        run_offline()


if __name__ == "__main__":
    main()
