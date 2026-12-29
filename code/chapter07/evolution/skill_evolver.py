"""Tiến hóa `SKILL.md` động từ `TraceSummary` + nạp nóng qua `LocalSkillLoader` & ReMe.

Các đặc điểm đã xác minh trên `.venv` (`agentscope==2.0.13`):
- `LocalSkillLoader(directory, scan_subdir=True)` lưu cache `self._cache[path]` theo
  `os.path.getmtime(skill_md_path)`.
- Mỗi khi `Toolkit.get_skill_instructions()` hoặc công cụ `Skill` chạy, loader kiểm tra
  lại `mtime` và tự nạp bản `SKILL.md` mới nhất mà không cần khởi tạo lại Agent hay sửa code lõi.
- Vì vậy `evolve_skill_from_failure()` ghi nguyên tử (`tmp` + `os.replace`) và đảm bảo
  `mtime` tăng nghiêm ngặt so với bản cũ để luôn phá cache trên filesystem độ phân giải thấp.
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from typing import Any

import frontmatter

from agentscope.agent import Agent, ReActConfig
from agentscope.message import TextBlock, UserMsg
from agentscope.middleware import ReMeMiddleware, TracingMiddleware
from agentscope.model import ChatModelBase
from agentscope.skill import LocalSkillLoader, Skill
from agentscope.state import AgentState
from agentscope.tool import ToolBase, Toolkit

from shared.config import create_deepseek_model
from shared.trace_view import TraceSummary

from chapter05.feya_assistant.reme_bridge import (
    create_reme_middleware,
    search_reme_memories,
    write_reme_daily_card,
)
from chapter07.town.env import (
    MiniTownEnv,
    build_scoped_permission_context,
    build_town_tools,
)

from .candidate_archive import _atomic_write_text

CHAPTER07_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SKILLS_DIR = CHAPTER07_DIR / "outputs" / "skills"
DEFAULT_REME_WORKSPACE_DIR = CHAPTER07_DIR / "outputs" / "reme_workspace"

_OUTER_FENCE_RE = re.compile(r"^\s*```(?:markdown|md|yaml)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)


def _extract_text_from_response(resp: Any) -> str:
    content = getattr(resp, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, TextBlock):
                parts.append(block.text)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(getattr(block, "text")))
        return "".join(parts)
    return str(resp or "")


async def _call_chat_model(model: ChatModelBase, messages: list[UserMsg]) -> str:
    raw = await model(messages)
    if inspect.isasyncgen(raw):
        last_text = ""
        async for chunk in raw:
            last_text = _extract_text_from_response(chunk)
        return last_text
    return _extract_text_from_response(raw)


def _normalize_skill_markdown(
    raw_text: str,
    *,
    skill_name: str,
    description: str,
) -> str:
    """Đảm bảo tệp `SKILL.md` có YAML frontmatter hợp lệ (`name`, `description`) cho `LocalSkillLoader`."""
    cleaned = (raw_text or "").strip()
    fence_match = _OUTER_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = frontmatter.loads(cleaned)
    resolved_name = str(parsed.get("name") or skill_name).strip()
    resolved_desc = str(parsed.get("description") or description).strip()
    body = parsed.content.strip()
    if not body:
        raise ValueError("Nội dung SKILL.md sinh ra bị rỗng.")

    post = frontmatter.Post(body, name=resolved_name, description=resolved_desc)
    return frontmatter.dumps(post) + "\n"


def _write_skill_with_fresh_mtime(skill_path: Path, content: str) -> None:
    """Ghi nguyên tử và đảm bảo `st_mtime` mới nghiêm ngặt để `LocalSkillLoader` luôn hot-reload."""
    prev_mtime: float | None = None
    if skill_path.exists():
        prev_mtime = skill_path.stat().st_mtime
    _atomic_write_text(skill_path, content)
    if prev_mtime is not None:
        new_stat = skill_path.stat()
        if new_stat.st_mtime <= prev_mtime:
            bumped = prev_mtime + 0.05
            os.utime(skill_path, (bumped, bumped))


async def evolve_skill_from_failure(
    trace: TraceSummary,
    skill_path: Path,
    *,
    model: ChatModelBase | None = None,
    scenario_hint: str = "",
    existing_skill_text: str | None = None,
    skill_name: str = "mini-town-planner",
    description: str = "Quy trình kiểm tra địa điểm, tồn kho và tính tổng công suất trong Thị trấn Đèn Lồng.",
) -> Path:
    """Rút kinh nghiệm từ một `TraceSummary` để sinh hoặc cập nhật `SKILL.md` có frontmatter chuẩn.

    Args:
        trace: Bản tóm tắt trajectory (`turns`, `tool_calls`, `events`, `final_text`).
        skill_path: Đường dẫn file `SKILL.md` cần tạo mới hoặc cập nhật.
        model: `ChatModelBase` dùng để tổng hợp bài học (mặc định dùng DeepSeek).
        scenario_hint: Mô tả ngắn ngữ cảnh lỗi hoặc phản hồi môi trường bổ sung.
        existing_skill_text: Nội dung `SKILL.md` hiện tại (tự đọc từ `skill_path` nếu không truyền).
        skill_name: Tên skill mặc định ghi vào YAML frontmatter.
        description: Mô tả ngắn mặc định ghi vào YAML frontmatter.
    """
    target = Path(skill_path)
    if existing_skill_text is None and target.is_file():
        existing_skill_text = target.read_text(encoding="utf-8")

    llm = model or create_deepseek_model(
        temperature=0.0,
        thinking_enable=False,
        max_tokens=1200,
    )
    prompt = (
        "Bạn là bộ tối ưu kỹ năng (SkillOpt / Reflexion).\n"
        "Hãy phân tích execution trace dưới đây và viết lại file `SKILL.md` ngắn gọn, rõ ràng, có tính tổng quát.\n\n"
        "NGUYÊN TẮC BẮT BUỘC:\n"
        "- Trả trực tiếp nội dung Markdown có YAML frontmatter ở đầu gồm `name` và `description`.\n"
        "- `name` phải là `" + skill_name + "`.\n"
        "- CHỈ đúc kết các quy tắc, bước kiểm tra và bài học CÓ BẰNG CHỨNG trong `execution trace`, "
        "`bối cảnh bổ sung` hoặc `SKILL.md hiện tại` dưới đây; tuyệt đối KHÔNG tự bịa công thức, "
        "tên trường hay ràng buộc ẩn chưa từng xuất hiện trong trace.\n"
        "- KHÔNG hard-code con số đáp án của riêng một lần chạy; thay vào đó hãy hướng dẫn gọi công cụ "
        "để đọc dữ liệu hiện tại trước khi ra quyết định.\n"
        "- Nếu trace có ràng buộc riêng theo phạm vi/địa điểm, hãy ghi rõ phạm vi áp dụng để không làm ảnh hưởng tác vụ khác.\n"
        "- Giữ lại các bước đang hoạt động tốt trong `SKILL.md hiện tại` và chỉ chỉnh sửa có trọng tâm (bounded edits).\n\n"
        f"Bối cảnh bổ sung: {scenario_hint or '(không có)'}\n"
        f"Số turns: {trace.turns}\n"
        f"Tool calls theo thứ tự: {trace.tool_calls}\n"
        f"Chuỗi events: {trace.events[-20:]}\n"
        f"Kết quả / lỗi cuối:\n{trace.final_text}\n\n"
        f"SKILL.md hiện tại:\n{existing_skill_text or '(chưa có)'}\n"
    )
    raw = await _call_chat_model(llm, [UserMsg(name="user", content=prompt)])
    normalized = _normalize_skill_markdown(
        raw,
        skill_name=skill_name,
        description=description,
    )
    _write_skill_with_fresh_mtime(target, normalized)
    return target


async def reload_skill_loader(loader: LocalSkillLoader) -> list[Skill]:
    """Buộc quét lại thư mục `SKILL.md` qua `LocalSkillLoader` (tự làm mới khi `mtime` đổi)."""
    return await loader.list_skills()


def build_skill_toolkit(
    tools: list[ToolBase] | None,
    skills_dir: Path | str = DEFAULT_SKILLS_DIR,
    loader: LocalSkillLoader | None = None,
) -> tuple[Toolkit, LocalSkillLoader]:
    """Gắn `LocalSkillLoader(scan_subdir=True)` vào `Toolkit` để hỗ trợ hot-reload `SKILL.md`."""
    resolved_dir = Path(skills_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    skill_loader = loader or LocalSkillLoader(str(resolved_dir), scan_subdir=True)
    toolkit = Toolkit(tools=tools or [], skills_or_loaders=[skill_loader])
    return toolkit, skill_loader


async def create_town_agent(
    env: MiniTownEnv,
    *,
    skills_dir: Path | str | None = None,
    loader: LocalSkillLoader | None = None,
    model: ChatModelBase | None = None,
    reme_middleware: ReMeMiddleware | None = None,
    require_skill_read: bool = False,
    max_iters: int = 10,
    name: str = "XiaoDeng",
) -> tuple[Agent, LocalSkillLoader | None]:
    """Tạo Agent điều phối Thị trấn Đèn Lồng gắn `TracingMiddleware`, `PermissionContext` và optional `Skill`/`ReMe`."""
    tools = list(build_town_tools(env))
    if reme_middleware is not None:
        # Đăng ký tool của ReMeMiddleware (vd: `memory_search` ở mode agent_control/both) vào Toolkit.
        tools.extend(await reme_middleware.list_tools())
    skill_loader: LocalSkillLoader | None = None
    skill_instructions = ""
    if skills_dir is not None or loader is not None:
        base_dir = Path(skills_dir) if skills_dir is not None else Path(loader.directory)  # type: ignore[union-attr]
        toolkit, skill_loader = build_skill_toolkit(tools, base_dir, loader=loader)
        loaded_prompt = await toolkit.get_skill_instructions([])
        if loaded_prompt:
            skill_instructions = "\n\n" + loaded_prompt
    else:
        toolkit = Toolkit(tools=tools)

    skill_rule = (
        "TRƯỚC KHI làm bất kỳ bước nào, hãy dùng công cụ `Skill` để đọc hướng dẫn kỹ năng hiện có.\n"
        if require_skill_read and skill_instructions
        else ""
    )
    system_prompt = (
        "Bạn là Tiểu Đăng — quản lý lễ hội của Thị trấn Đèn Lồng (Mini Town).\n"
        f"{skill_rule}"
        "Nhiệm vụ: sử dụng các công cụ được cung cấp để nộp phương án bố trí thiết bị hợp lệ qua `submit_plan`.\n"
        "Sau khi nộp xong, tóm tắt ngắn gọn phương án, tổng công suất và phản hồi môi trường bằng tiếng Việt."
        f"{skill_instructions}"
    )

    middlewares: list[Any] = [TracingMiddleware()]
    if reme_middleware is not None:
        middlewares.append(reme_middleware)

    agent = Agent(
        name=name,
        system_prompt=system_prompt,
        model=model
        or create_deepseek_model(
            temperature=0.0,
            thinking_enable=False,
            max_tokens=1000,
        ),
        toolkit=toolkit,
        middlewares=middlewares,
        state=AgentState(
            permission_context=build_scoped_permission_context(
                ["preview_plan", "submit_plan"]
            )
        ),
        react_config=ReActConfig(max_iters=max_iters),
    )
    return agent, skill_loader


async def record_lesson_to_reme(
    workspace_dir: Path | str = DEFAULT_REME_WORKSPACE_DIR,
    *,
    name: str,
    description: str,
    session_id: str,
    content: str,
    date: str,
    use_local_embedding: bool = True,
) -> Any:
    """Lưu bài học tiến hóa (procedural memory) vào ReMe workspace (tái sử dụng `chapter05.feya_assistant.reme_bridge`)."""
    mw = create_reme_middleware(
        workspace_dir=workspace_dir,
        mode="both",
        top_k=5,
        use_local_embedding=use_local_embedding,
    )
    try:
        return await write_reme_daily_card(
            mw,
            name=name,
            description=description,
            session_id=session_id,
            content=content,
            date=date,
            metadata={"source": "chapter07_mini_town"},
            reindex=True,
        )
    finally:
        await mw.close()


async def recall_lessons_from_reme(
    query: str,
    *,
    workspace_dir: Path | str = DEFAULT_REME_WORKSPACE_DIR,
    limit: int = 3,
    use_local_embedding: bool = True,
) -> list[str]:
    """Truy hồi bài học kinh nghiệm từ ReMe workspace để tham khảo trước tác vụ mới."""
    mw = create_reme_middleware(
        workspace_dir=workspace_dir,
        mode="both",
        top_k=limit,
        use_local_embedding=use_local_embedding,
    )
    try:
        return await search_reme_memories(mw, query, limit=limit)
    finally:
        await mw.close()
