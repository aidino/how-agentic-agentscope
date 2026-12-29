"""Lab 6-2: Cô lập ngữ cảnh sub-agent (`reset_members=True`) vs nhồi lịch sử đơn + Collaboration Tax.

Chạy trực tiếp:
  uv run python -m chapter06.labs.lab6_2_subagent_isolation
"""

from __future__ import annotations

import asyncio
from typing import Any

from agentscope.agent import Agent
from agentscope.message import UserMsg
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from shared.config import create_deepseek_model, has_deepseek_api_key
from shared.trace_view import collect_agent_trace


NOISY_RESEARCH_LOGS = """[LOG NHÁP #1 - ĐÃ BỎ] Thử thuật toán Fixed Window Counter nhưng bị burst gấp 2x ở ranh giới phút.
[LOG NHÁP #2 - ĐÃ BỎ] Thử Sliding Window Log nhưng tốn O(N) bộ nhớ theo số request.
[LOG NHÁP #3 - ĐÃ BỎ] Nhầm tên hàm cũ là `limit_calls()` và `check_quota()` — KHÔNG dùng nữa!
[LOG NHÁP #4 - ĐÃ BỎ] Dùng `time.time()` thay vì `time.monotonic()`, gặp lỗi nhảy giờ NTP trong container.
[LOG NHÁP #5 - ĐÃ BỎ] Thiếu `asyncio.Lock()` nên 20 coroutine cùng đọc `self.tokens` và vượt capacity 30%.
[LOG NHÁP #6 - ĐÃ BỎ] Bản nháp dài dòng: blah blah các tham số thử nghiệm v0.1 max_burst=99, window_sec=60, retry_jitter=0.25, legacy_flag=True, cache_ttl=300, fallback_mode='allow_all', debug_trace_id='tmp-9981'.""" * 4

CLEAN_CONTRACT_SUMMARY = (
    "Hợp đồng API đã chốt (bỏ mọi bản nháp cũ):\n"
    "- Class: `AsyncTokenBucketRateLimiter(rate: float, capacity: float)`\n"
    "- Methods: `try_acquire(tokens: float = 1.0) -> bool`, `async def acquire(tokens: float = 1.0) -> float`\n"
    "- Bắt buộc dùng `time.monotonic()`, `asyncio.Lock()`, raise `ValueError` khi `rate<=0`, `capacity<=0`, `tokens<=0`, hoặc `tokens>capacity`."
)


def compute_collaboration_tax(
    *,
    s_full: float,
    s_split: float,
    s_team: float,
) -> dict[str, float]:
    """Phân rã khoảng cách hiệu năng theo *The Collaboration Tax* (how-agentic Mục 6.6.3):

    S_full - S_team = (S_full - S_split) + (S_split - S_team)
    """
    return {
        "s_full": s_full,
        "s_split": s_split,
        "s_team": s_team,
        "total_gap": round(s_full - s_team, 4),
        "split_cost": round(s_full - s_split, 4),
        "coordination_cost": round(s_split - s_team, 4),
    }


async def compare_isolated_vs_stuffed() -> dict[str, Any]:
    """So sánh thật bằng DeepSeek: agent đơn bị nhồi log nháp vs sub-agent cô lập chỉ nhận hợp đồng sạch."""
    task_prompt = (
        "Hãy viết đoạn giới thiệu ngắn (<= 100 từ) bằng tiếng Việt liệt kê ĐÚNG tên lớp và 2 phương thức "
        "của bộ giới hạn tốc độ sẽ dùng trong bài viết. Tuyệt đối KHÔNG nhắc tên hàm cũ đã bị loại bỏ."
    )

    # Nhánh A: 1 agent đơn bị nhồi toàn bộ lịch sử log nghiên cứu nhiễu
    stuffed_agent = Agent(
        name="MonolithicStuffed",
        system_prompt="Bạn là biên tập viên kỹ thuật.",
        model=create_deepseek_model(temperature=0.0, thinking_enable=False, max_tokens=260),
        toolkit=Toolkit(tools=[]),
        state=AgentState(),
    )
    stuffed_trace = await collect_agent_trace(
        stuffed_agent,
        UserMsg(name="user", content=f"{NOISY_RESEARCH_LOGS}\n\n{CLEAN_CONTRACT_SUMMARY}\n\n{task_prompt}"),
    )

    # Nhánh B: sub-agent cô lập (chỉ nhận bản tóm tắt hợp đồng sạch sau khi Researcher đã lọc nhiễu)
    isolated_agent = Agent(
        name="IsolatedWriter",
        system_prompt="Bạn là biên tập viên kỹ thuật.",
        model=create_deepseek_model(temperature=0.0, thinking_enable=False, max_tokens=260),
        toolkit=Toolkit(tools=[]),
        state=AgentState(),
    )
    isolated_trace = await collect_agent_trace(
        isolated_agent,
        UserMsg(name="user", content=f"{CLEAN_CONTRACT_SUMMARY}\n\n{task_prompt}"),
    )

    def _leak_count(text: str) -> int:
        lower = text.lower()
        return sum(1 for bad in ("limit_calls", "check_quota", "max_burst", "legacy_flag") if bad in lower)

    return {
        "stuffed": {
            "input_tokens": stuffed_trace.input_tokens,
            "output_tokens": stuffed_trace.output_tokens,
            "elapsed_ms": round(stuffed_trace.elapsed_ms, 1),
            "leaked_deprecated_terms": _leak_count(stuffed_trace.final_text),
            "text": stuffed_trace.final_text,
        },
        "isolated": {
            "input_tokens": isolated_trace.input_tokens,
            "output_tokens": isolated_trace.output_tokens,
            "elapsed_ms": round(isolated_trace.elapsed_ms, 1),
            "leaked_deprecated_terms": _leak_count(isolated_trace.final_text),
            "text": isolated_trace.final_text,
        },
    }


def main() -> None:
    print("[COLLABORATION TAX EXAMPLE]", compute_collaboration_tax(s_full=1.0, s_split=0.8, s_team=0.5))
    if has_deepseek_api_key():
        res = asyncio.run(compare_isolated_vs_stuffed())
        print("[STUFFED]", res["stuffed"])
        print("[ISOLATED]", res["isolated"])
    else:
        print("(Thiếu DEEPSEEK_API_KEY nên bỏ qua phép đo live token.)")


if __name__ == "__main__":
    main()
