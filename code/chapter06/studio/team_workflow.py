"""Điều phối đội Tech Editorial & Code Studio bằng `TeamPipeline` của AgentScope 2.0.13."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from agentscope.event import (
    EventBase,
    ModelCallEndEvent,
    ReplyEndEvent,
    TextBlockDeltaEvent,
    TextBlockStartEvent,
    ToolCallStartEvent,
)
from agentscope.message import UserMsg
from agentscope.model import ChatModelBase
from agentscope.pipeline import TeamMember, TeamPipeline

from .agents import (
    create_editor_in_chief,
    create_engineer_writer,
    create_researcher,
    create_reviewer,
)


def build_editorial_team(
    workspace_dir: Path,
    *,
    model: ChatModelBase | None = None,
    member_models: dict[str, ChatModelBase] | None = None,
    reset_members: bool = True,
    max_iters: int = 10,
) -> TeamPipeline:
    """Xây dựng `TeamPipeline` gồm Leader (`EditorInChief`) và 3 `TeamMember` cô lập ngữ cảnh.

    `reset_members=True` đảm bảo mỗi khi lượt trả lời của Leader kết thúc, ngữ cảnh hội thoại
    (`state.context`) và `state.summary` của từng thành viên được xóa sạch.
    """
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    per_member = member_models or {}

    leader = create_editor_in_chief(ws, model=model, max_iters=max_iters)
    researcher = create_researcher(ws, model=per_member.get("Researcher") or model)
    writer = create_engineer_writer(ws, model=per_member.get("EngineerWriter") or model)
    reviewer = create_reviewer(ws, model=per_member.get("Reviewer") or model)

    members = [
        TeamMember(
            agent=researcher,
            description=(
                "Phân tích brief kỹ thuật, chốt hợp đồng API chính xác (tên lớp, phương thức, tham số), "
                "edge-case và dàn ý bài viết. Chỉ đọc, không tạo tệp."
            ),
        ),
        TeamMember(
            agent=writer,
            description=(
                "Viết mã nguồn `rate_limiter.py` (Python stdlib) và bài viết `article.md` đồng bộ "
                "vào workspace bằng `write_workspace_file`. Dùng khi tạo mới hoặc sửa lỗi theo phản hồi."
            ),
        ),
        TeamMember(
            agent=reviewer,
            description=(
                "Kiểm tra độc lập tệp thật trên đĩa bằng `run_reconcile_check` và đọc chéo "
                "`article.md`/`rate_limiter.py`. Trả về PASS hoặc FAIL kèm danh sách lỗi cụ thể."
            ),
        ),
    ]
    return TeamPipeline(
        leader=leader,
        members=members,
        reset_members=reset_members,
    )


async def run_editorial_team(
    pipeline: TeamPipeline,
    brief_text: str,
    *,
    verbose: bool = False,
) -> dict[str, Any]:
    """Chạy `TeamPipeline` trọn vòng từ brief và thu thập toàn bộ chỉ số token/tool/event."""
    turns = 0
    tool_calls: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    reply_ends = 0
    events: list[str] = []
    # Khóa theo (reply_id, block_id) để các stream member chạy song song không trộn lẫn chunk text.
    text_blocks: dict[tuple[str, str], list[str]] = {}

    t0 = time.perf_counter()
    async for evt in pipeline.reply_stream(UserMsg(name="user", content=brief_text)):
        if isinstance(evt, EventBase):
            etype = getattr(evt, "type", None)
            ename = (
                str(etype.value).lower()
                if etype is not None and hasattr(etype, "value")
                else type(evt).__name__.lower()
            )
            events.append(ename)
            if verbose:
                print(f"[team-event] {ename}")

        if isinstance(evt, ModelCallEndEvent):
            turns += 1
            input_tokens += evt.input_tokens
            output_tokens += evt.output_tokens
            cache_hit_tokens += evt.cache_input_tokens
        elif isinstance(evt, ToolCallStartEvent):
            tool_calls.append(evt.tool_call_name)
            if verbose:
                print(f"[team-tool] {evt.tool_call_name}")
        elif isinstance(evt, TextBlockStartEvent):
            key = (evt.reply_id, evt.block_id)
            if not evt.continues_text or key not in text_blocks:
                text_blocks[key] = []
        elif isinstance(evt, TextBlockDeltaEvent):
            key = (evt.reply_id, evt.block_id)
            text_blocks.setdefault(key, []).append(evt.delta)
        elif isinstance(evt, ReplyEndEvent):
            reply_ends += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_text = ""
    # Ưu tiên tin nhắn assistant cuối trong context của Leader (tránh lẫn output worker).
    for msg in reversed(pipeline.leader.state.context):
        if getattr(msg, "role", None) == "assistant":
            candidate = msg.get_text_content().strip()
            if candidate:
                final_text = candidate
                break
    if not final_text:
        for parts in reversed(list(text_blocks.values())):
            candidate = "".join(parts).strip()
            if candidate:
                final_text = candidate
                break

    return {
        "turns": turns,
        "reply_ends": reply_ends,
        "tool_calls": tool_calls,
        "team_assign_count": sum(1 for t in tool_calls if t == "TeamAssign"),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_hit_tokens": cache_hit_tokens,
        "elapsed_ms": elapsed_ms,
        "final_text": final_text,
        "events_count": len(events),
    }
