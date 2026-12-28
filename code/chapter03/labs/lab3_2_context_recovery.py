"""Lab 3-2 (offline + --live): Offload tool result lớn qua LocalWorkspace, read-back và compress_context()."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from agentscope.agent import ContextConfig
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, FinishedReason

from chapter03.travel_assistant.context_middleware import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_OFFLOAD_DIR,
    build_context_agent,
)
from shared.trace_view import collect_agent_trace, format_trace_markdown


class _ScriptedOffloadModel(ChatModelBase):
    """Model giả lập chỉ để kiểm chứng pipeline offload gốc trong AgentScope (0 token)."""

    def __init__(self) -> None:
        super().__init__(
            credential=None,
            model="scripted-offline",
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
            context_size=12_000,
        )
        self._step = 0
        self.formatter = DeepSeekChatFormatter()

    async def _call_api(self, model_name: str, messages: list, tools=None, tool_choice=None, **kw):
        self._step += 1
        if self._step == 1:
            return ChatResponse(
                content=[ToolCallBlock(id="cat-1", name="load_hotel_catalog", input="{}")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=150, output_tokens=15, time=0.01),
            )
        return ChatResponse(
            content=[TextBlock(text="Catalog đã bị offload sang file tạm.")],
            is_last=True,
            finished_reason=FinishedReason.COMPLETED,
            usage=ChatUsage(input_tokens=900, output_tokens=15, time=0.01),
        )


async def run_offline() -> None:
    print("=== Lab 3-2 (Offline): Offload & Read-back + Pair Integrity ===")
    catalog_size = DEFAULT_CATALOG_PATH.stat().st_size
    with tempfile.TemporaryDirectory() as tmp:
        offload_dir = Path(tmp) / "offload"
        agent, _ = build_context_agent(
            max_input_tokens=12_000,
            offload_dir=offload_dir,
            model=_ScriptedOffloadModel(),
            tool_result_limit=600,
        )
        await agent.reply(UserMsg(name="user", content="Tải danh mục khách sạn Đà Lạt."))

        tr_text = ""
        for msg in agent.state.context:
            for block in msg.content:
                if isinstance(block, ToolResultBlock) and block.name == "load_hotel_catalog":
                    tr_text = "".join(p.text for p in block.output if isinstance(p, TextBlock))

        offloaded = next((offload_dir / "sessions").rglob("tool_result-*.txt"))
        print(f"- Kích thước gốc: {catalog_size} bytes")
        print(f"- Kích thước còn trong context: {len(tr_text.encode('utf-8'))} bytes")
        print(f"- File offload tạo ra: {offloaded}")
        print(f"- Đuôi chứa reminder: {'<<<TRUNCATED>>>' in tr_text}")

        read_tool = await agent.toolkit.get_tool("read_offloaded_file")
        assert read_tool is not None
        res = await read_tool(path=str(offloaded), query="DOC-SACH-3N2D", max_chars=900)
        payload = json.loads(res.content[0].text)
        print(f"- Read-back thành công: {payload['ok']} | found={payload['found']} | match_offset={payload['match_offset']}")

        # Kiểm chứng _split_context_for_compression giữ cặp tool_call/tool_result
        agent.state.context = [
            UserMsg(name="user", content="Yêu cầu cũ: " + "ràng buộc " * 60),
            AssistantMsg(
                name=agent.name,
                content=[
                    ToolCallBlock(id="p1", name="load_hotel_catalog", input="{}"),
                    ToolResultBlock(id="p1", name="load_hotel_catalog", output=[TextBlock(text="dữ liệu " * 60)]),
                ],
            ),
            UserMsg(name="user", content="Câu hỏi mới nhất."),
        ]
        compressed, reserved = await agent._split_context_for_compression(100, [])
        c_ids = {b.id for m in compressed for b in m.get_content_blocks("tool_call")}
        cr_ids = {b.id for m in compressed for b in m.get_content_blocks("tool_result")}
        r_ids = {b.id for m in reserved for b in m.get_content_blocks("tool_call")}
        rr_ids = {b.id for m in reserved for b in m.get_content_blocks("tool_result")}
        print(
            f"- Split integrity: compressed(calls={len(c_ids)}, results={len(cr_ids)}) | "
            f"reserved(calls={len(r_ids)}, results={len(rr_ids)})"
        )


async def run_live() -> None:
    print("=== Lab 3-2 (Live DeepSeek): Offload + Read-back + compress_context() ===")
    agent, cache_mw = build_context_agent(
        max_input_tokens=16_000,
        offload_dir=DEFAULT_OFFLOAD_DIR / "lab3_2",
        tool_result_limit=600,
    )
    prompt1 = (
        "Hãy ghi nhớ ràng buộc quan trọng sau: ngân sách tối đa 4.500.000 VND, đi 1 mình, "
        "ngày 3 phải rời trung tâm trước 16:00 ra sân bay Liên Khương. "
        "Bây giờ hãy gọi `load_hotel_catalog`, đọc lại mục `dalat-p10-42` (Villa Thông Xanh 42) "
        "từ tệp đã offload để nêu rõ giá phòng, mã ưu đãi và giờ trả phòng muộn."
    )
    s1 = await collect_agent_trace(agent, UserMsg(name="user", content=prompt1))
    print(format_trace_markdown(s1, title="Lượt 1: Offload & Read-back"))

    msgs_before = len(agent.state.context)
    await agent.compress_context(
        context_config=ContextConfig(
            trigger_ratio=0.05,
            reserve_ratio=0.02,
            context_buffer_ratio=0.01,
            tool_result_limit=600,
        )
    )
    print(
        f"\n[compress_context] messages: {msgs_before} -> {len(agent.state.context)}\n"
        f"[summary preview]\n{str(agent.state.summary)[:700]}\n"
    )

    prompt2 = (
        "Dựa vào ngữ cảnh hiện tại, nhắc lại chính xác: (1) tổng ngân sách tối đa, "
        "(2) giờ phải rời trung tâm ngày 3, (3) mã ưu đãi trả phòng muộn của Villa Thông Xanh 42."
    )
    s2 = await collect_agent_trace(agent, UserMsg(name="user", content=prompt2))
    print(format_trace_markdown(s2, title="Lượt 2: Trả lời sau khi compress_context()"))
    print()
    print(cache_mw.format_markdown(title="Cache Metrics"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3-2: Context Offload & Recovery")
    parser.add_argument("--live", action="store_true", help="Chạy thật với DeepSeek API.")
    args = parser.parse_args()
    asyncio.run(run_live() if args.live else run_offline())


if __name__ == "__main__":
    main()
