"""Trợ lý cá nhân Feya (Chương 5) trên AgentScope 2.0.13 + ReMe + OpenJudge + TuFT ref.

Chế độ chạy CLI:
  uv run python -m chapter05.feya_assistant.main --mode demo
  uv run python -m chapter05.feya_assistant.main --mode extract --message "Mình dự định đọc sách 20 phút mỗi tối"
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentscope.agent import Agent
from agentscope.middleware import ReMeMiddleware
from agentscope.message import SystemMsg, TextBlock, ToolResultState, UserMsg
from agentscope.model import ChatModelBase
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolBase, ToolChunk, Toolkit

from shared.config import create_deepseek_model
from shared.trace_view import collect_agent_trace, format_trace_markdown

from .memory_strategies import (
    DEFAULT_TEMPORAL_DB_PATH,
    RelationGraphMemory,
    SummaryReadbackIndex,
    TemporalMemoryStore,
    UserProfileMemory,
    load_feya_history,
    populate_stores_from_history,
)
from .reme_bridge import (
    DEFAULT_REME_WORKSPACE_DIR,
    create_reme_middleware,
)

__all__ = [
    "DEFAULT_REME_WORKSPACE_DIR",
    "DEFAULT_TEMPORAL_DB_PATH",
    "MemoryCandidate",
    "MemoryExtractionResult",
    "build_feya_agent",
    "build_feya_memory_tools",
    "build_feya_system_prompt",
    "extract_memory_candidates",
    "validate_candidates_against_source",
]


def build_feya_system_prompt(*, enable_reme: bool = True) -> str:
    """Sinh system prompt khớp chính xác bộ công cụ được gắn vào `feya_agent`."""
    retrieval_tools = (
        "`query_temporal_memory`, `search_relation_graph`, `read_raw_turns`, "
        "hoặc `memory_search` của ReMe"
        if enable_reme
        else "`query_temporal_memory`, `search_relation_graph`, hoặc `read_raw_turns`"
    )
    return f"""Bạn là Feya, trợ lý cá nhân dài hạn cho người dùng.
Nguyên tắc bắt buộc khi sử dụng ký ức:
1. Luôn dùng công cụ truy hồi ({retrieval_tools}) trước khi trả lời câu hỏi về
   quá khứ, kế hoạch, quan hệ dự án hay chi tiết hội thoại cũ.
2. Phân biệt rạch ròi `valid_from` (ngày bắt đầu có hiệu lực) với `received_on`
   (ngày hệ thống nhận thông tin). Bản ghi bổ sung trễ không được đè lên thay đổi
   có `valid_from` mới hơn.
3. Phân biệt `fact` (sự thật đã xảy ra), `plan` (dự định đã chốt) và `pending`
   (đang cân nhắc, chưa quyết định — không ghi đè bản cũ).
4. Không suy diễn ngoài bằng chứng: nếu lịch sử không xác nhận một thông tin,
   hãy nói rõ là chưa có căn cứ xác nhận.
5. Trả lời tiếng Việt ngắn gọn, rõ ràng, nêu mốc thời gian hoặc mã lượt thoại
   (`turn_id`) nếu có."""


FEYA_SYSTEM_PROMPT = build_feya_system_prompt(enable_reme=True)

MEMORY_WRITER_SYSTEM_PROMPT = """Bạn là bộ trích xuất ứng viên ký ức (Memory Writer) của trợ lý Feya.
Nhiệm vụ: từ tin nhắn mới của người dùng (kèm ký ức hiện có nếu có), trích xuất danh sách
ứng viên ký ức cấu trúc theo JSON.

Quy tắc nghiêm ngặt:
- Giữ ranh giới ngữ nghĩa: "dự định", "định", "sẽ" => kind="plan" (tuyệt đối KHÔNG viết như đã thực hiện).
- "đang cân nhắc", "chưa quyết định", "nghĩ thử" => kind="pending" và PHẢI giữ nguyên
  các điều kiện đã có trong ký ức cũ nếu người dùng nói "vẫn giữ nguyên".
- Tách riêng từng phạm vi `scope` (ví dụ `ke_hoach_doc_sach` khác `ke_hoach_tap_luyen`).
- Trường `quote` PHẢI là trích đoạn NGUYÊN VĂN xuất hiện trong tin nhắn mới của người dùng.
- Nếu tin nhắn là xã giao không có thông tin đáng nhớ lâu dài, trả danh sách rỗng `[]`."""


class MemoryCandidate(BaseModel):
    """Một ứng viên ký ức có cấu trúc chờ người dùng xác nhận."""

    key: str = Field(description="Khóa ổn định để theo dõi cùng một thuộc tính theo thời gian.")
    value: str = Field(description="Nội dung đã chuẩn hóa, giữ đủ điều kiện và trạng thái plan/pending/fact.")
    scope: str = Field(description="Phạm vi áp dụng, ví dụ general, lich_lam_viec, ke_hoach_doc_sach.")
    kind: Literal["fact", "plan", "pending", "preference"] = Field(
        description="Loại ký ức để tránh biến dự định/ý tưởng thành sự thật đã xảy ra."
    )
    valid_from: str = Field(description="Ngày hiệu lực dạng YYYY-MM-DD (để rỗng nếu không nêu rõ).")
    quote: str = Field(description="Trích dẫn nguyên văn từ tin nhắn gốc của người dùng.")


class MemoryExtractionResult(BaseModel):
    """Kết quả đầu ra có cấu trúc của Memory Writer."""

    candidates: list[MemoryCandidate] = Field(default_factory=list)


def validate_candidates_against_source(
    candidates: list[MemoryCandidate],
    source_message: str,
) -> tuple[list[MemoryCandidate], list[MemoryCandidate]]:
    """Kiểm chứng xác định: chỉ giữ ứng viên có `quote` thực sự xuất hiện trong `source_message`."""
    norm_source = " ".join((source_message or "").lower().split())
    kept: list[MemoryCandidate] = []
    rejected: list[MemoryCandidate] = []
    for cand in candidates:
        norm_quote = " ".join((cand.quote or "").lower().split())
        if norm_quote and norm_quote in norm_source:
            kept.append(cand)
        else:
            rejected.append(cand)
    return kept, rejected


async def extract_memory_candidates(
    message: str,
    *,
    recent_messages: list[str] | None = None,
    existing_memories: list[str] | None = None,
    scope: str = "general",
    model: ChatModelBase | None = None,
) -> MemoryExtractionResult:
    """Rút trích ứng viên ký ức có cấu trúc bằng DeepSeek (baseline trước khi fine-tune TuFT)."""
    resolved_model = model or create_deepseek_model(
        temperature=0.0,
        thinking_enable=False,
        max_tokens=1000,
    )
    context_lines = [
        f"Phạm vi hiện tại (scope): {scope}",
        f"Hội thoại gần đây: {json.dumps(recent_messages or [], ensure_ascii=False)}",
        f"Ký ức đang có: {json.dumps(existing_memories or [], ensure_ascii=False)}",
        f"Tin nhắn mới của người dùng: {message}",
    ]
    response = await resolved_model.generate_structured_output(
        [
            SystemMsg(name="system", content=MEMORY_WRITER_SYSTEM_PROMPT),
            UserMsg(name="user", content="\n".join(context_lines)),
        ],
        structured_model=MemoryExtractionResult,
    )
    parsed = MemoryExtractionResult.model_validate(response.content)
    return parsed


def build_feya_memory_tools(
    *,
    temporal_store: TemporalMemoryStore,
    relation_graph: RelationGraphMemory,
    summary_index: SummaryReadbackIndex,
    default_entity: str = "Minh",
    default_date: str = "2026-06-20",
    allow_write_tool: bool = False,
) -> list[ToolBase]:
    """Tạo bộ công cụ truy hồi ký ức cho Feya (đánh dấu đúng `is_read_only`)."""

    async def query_temporal_memory(
        attribute: str,
        effective_at: str = default_date,
        known_at: str = default_date,
        scope: str = "",
        entity: str = default_entity,
    ) -> ToolChunk:
        """Tra cứu ký ức hai chiều thời gian (valid_from <= effective_at và received_on <= known_at)."""
        ev = temporal_store.query_applicable(
            entity,
            attribute,
            effective_at=effective_at,
            known_at=known_at,
            scope=scope or None,
        )
        if ev is None:
            text = (
                f"Không tìm thấy ký ức cho ({entity}, {attribute}, scope={scope or 'any'}) "
                f"tại effective_at={effective_at}, known_at={known_at}."
            )
        else:
            text = json.dumps(
                {
                    "entity": ev.entity,
                    "attribute": ev.attribute,
                    "value": ev.value,
                    "scope": ev.scope,
                    "status": ev.status,
                    "valid_from": ev.valid_from,
                    "received_on": ev.received_on,
                    "source_turn_id": ev.source_turn_id,
                    "quote": ev.quote,
                },
                ensure_ascii=False,
            )
        return ToolChunk(
            content=[TextBlock(text=text)],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    async def search_relation_graph(
        entity: str = default_entity,
        max_hops: int = 2,
    ) -> ToolChunk:
        """Duyệt đồ thị quan hệ A-MEM tối đa `max_hops` bước để trả lời câu hỏi đa bước."""
        hops = relation_graph.find_multihop(entity, max_hops=max(1, min(3, max_hops)))
        payload = json.dumps(hops, ensure_ascii=False)
        return ToolChunk(
            content=[TextBlock(text=payload if hops else f"Không có liên kết từ '{entity}'.")],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    async def read_raw_turns(
        query: str,
        neighbor_window: int = 1,
    ) -> ToolChunk:
        """Tìm bản tóm tắt phù hợp rồi đọc lại nguyên văn các lượt thoại gốc kèm láng giềng."""
        hits = summary_index.search_summaries(query, top_k=2)
        if not hits:
            return ToolChunk(
                content=[TextBlock(text=f"Không tìm thấy tóm tắt phù hợp cho truy vấn: {query}")],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )
        blocks: list[str] = []
        for hit in hits:
            raw_turns = summary_index.readback_raw_turns(
                hit.summary_id,
                neighbor_window=max(0, min(2, neighbor_window)),
            )
            blocks.append(
                f"[{hit.summary_id}] Tóm tắt: {hit.text}\nNguyên văn:\n"
                + "\n".join(
                    f"  - ({t['turn_id']}, {t['timestamp']}, {t['speaker']}): {t['text']}"
                    for t in raw_turns
                )
            )
        return ToolChunk(
            content=[TextBlock(text="\n\n".join(blocks))],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    tools: list[ToolBase] = [
        FunctionTool(query_temporal_memory, is_read_only=True),
        FunctionTool(search_relation_graph, is_read_only=True),
        FunctionTool(read_raw_turns, is_read_only=True),
    ]

    if allow_write_tool:

        async def record_temporal_event(
            attribute: str,
            value: str,
            scope: str,
            valid_from: str,
            received_on: str,
            status: Literal["fact", "plan", "pending"] = "plan",
            quote: str = "",
        ) -> ToolChunk:
            """Ghi một sự kiện ký ức mới (chỉ dùng cho thực thể mặc định đã ghim trong closure)."""
            ev = temporal_store.record_event(
                entity=default_entity,
                attribute=attribute,
                value=value,
                scope=scope,
                valid_from=valid_from,
                received_on=received_on,
                status=status,
                source_turn_id="live-turn",
                quote=quote or value,
            )
            return ToolChunk(
                content=[TextBlock(text=f"Đã lưu {ev.event_id} (v{ev.version}): {ev.value}")],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )

        tools.append(FunctionTool(record_temporal_event, is_read_only=False))

    return tools


async def build_feya_agent(
    *,
    temporal_store: TemporalMemoryStore,
    relation_graph: RelationGraphMemory,
    summary_index: SummaryReadbackIndex,
    model: ChatModelBase | None = None,
    reme_workspace_dir: Path | str | None = None,
    enable_reme: bool = True,
    reme_mode: Literal["static_control", "agent_control", "both"] = "agent_control",
    allow_write_tool: bool = False,
    default_entity: str = "Minh",
    default_date: str = "2026-06-20",
    session_id: str | None = None,
) -> tuple[Agent, ReMeMiddleware | None]:
    """Khởi tạo trợ lý Feya kết hợp ReMeMiddleware và bộ công cụ ký ức có cấu trúc."""
    resolved_model = model or create_deepseek_model(
        temperature=0.0,
        thinking_enable=False,
        max_tokens=1000,
    )
    tools = build_feya_memory_tools(
        temporal_store=temporal_store,
        relation_graph=relation_graph,
        summary_index=summary_index,
        default_entity=default_entity,
        default_date=default_date,
        allow_write_tool=allow_write_tool,
    )

    middlewares: list[Any] = []
    reme_mw: ReMeMiddleware | None = None
    if enable_reme:
        ws = reme_workspace_dir or DEFAULT_REME_WORKSPACE_DIR
        reme_mw = create_reme_middleware(
            workspace_dir=ws,
            chat_model=resolved_model,
            mode=reme_mode,
            top_k=4,
            use_local_embedding=True,
        )
        tools.extend(await reme_mw.list_tools())
        middlewares.append(reme_mw)

    state_kwargs: dict[str, Any] = {}
    if session_id:
        state_kwargs["session_id"] = session_id
    if allow_write_tool:
        # Cấp quyền tường minh cho tool ghi đã ghim default_entity để chạy headless không treo ASK.
        state_kwargs["permission_context"] = PermissionContext(
            mode=PermissionMode.DEFAULT,
            allow_rules={
                "record_temporal_event": [
                    PermissionRule(
                        tool_name="record_temporal_event",
                        rule_content=None,
                        behavior=PermissionBehavior.ALLOW,
                        source="session",
                    ),
                ],
            },
        )

    agent = Agent(
        name="feya-assistant",
        system_prompt=build_feya_system_prompt(enable_reme=enable_reme),
        model=resolved_model,
        toolkit=Toolkit(tools=tools),
        middlewares=middlewares,
        state=AgentState(**state_kwargs),
    )
    return agent, reme_mw


async def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Trợ lý cá nhân Feya (Chương 5)")
    parser.add_argument("--mode", choices=["demo", "extract"], default="demo")
    parser.add_argument(
        "--message",
        default="Mình đang cân nhắc đổi sang đọc buổi sáng, chưa quyết định đâu, buổi tối vẫn giữ nguyên.",
    )
    args = parser.parse_args()

    if args.mode == "extract":
        res = await extract_memory_candidates(
            args.message,
            existing_memories=[
                "[plan] thoi_luong_doc_sach: 20 phút mỗi tối bằng sách giấy (scope=ke_hoach_doc_sach)"
            ],
            scope="ke_hoach_doc_sach",
        )
        kept, rejected = validate_candidates_against_source(res.candidates, args.message)
        print(json.dumps({"kept": [c.model_dump() for c in kept], "rejected": [c.model_dump() for c in rejected]}, ensure_ascii=False, indent=2))
        return

    data = load_feya_history()
    with TemporalMemoryStore(db_path=DEFAULT_TEMPORAL_DB_PATH) as store:
        graph, summaries = populate_stores_from_history(data, temporal_store=store)
        profile = UserProfileMemory(store)
        print(profile.render_profile("Minh", scope="ke_hoach_doc_sach", effective_at="2026-06-22", known_at="2026-06-22"))
        agent, reme_mw = await build_feya_agent(
            temporal_store=store,
            relation_graph=graph,
            summary_index=summaries,
            enable_reme=False,
        )
        try:
            trace = await collect_agent_trace(
                agent,
                UserMsg(name="user", content="Dự án Minh phụ trách dùng những công nghệ gì?"),
            )
            print(format_trace_markdown(trace, title="Feya Multi-Hop Demo Trace"))
        finally:
            if reme_mw is not None:
                await reme_mw.close()


if __name__ == "__main__":
    asyncio.run(_run_cli())
