"""Hybrid Consultant Core: `FastConsultAgent` và pipeline `SOPEngine` 4 bước native."""

from __future__ import annotations

import inspect
import json
import os
import re
import tempfile
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

from agentscope.agent import Agent, ContextConfig, ReActConfig
from agentscope.event import (
    AgentEvent,
    CustomEvent,
    ExternalExecutionResultEvent,
    TextBlockDeltaEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import Msg, TextBlock, UserMsg
from agentscope.middleware import ReplyBudgetControlMiddleware, TracingMiddleware
from agentscope.model import ChatModelBase
from agentscope.sop import SOP, SOPEngine, SOPPhase, SOPStepBase, SOPStepRunState
from agentscope.state import AgentState
from agentscope.workspace import LocalWorkspace
from chapter06.studio.critic import (
    create_openjudge_deepseek_model,
    parse_openjudge_score,
)

from final_project.consultant.config import (
    BackendConfig,
    DEFAULT_OUTPUTS_DIR,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
    strip_gemma_thought_channels,
    strip_python_thought_channels,
)
from final_project.consultant.indexer import (
    ApiSymbolIndex,
    CourseIndexer,
    detect_relevant_chapters,
)
from final_project.consultant.memory import (
    ConsultantMemoryManager,
    ConsultationStore,
)
from final_project.consultant.tools import (
    _resolve_safe_blueprint_path,
    build_builder_permission_context,
    build_builder_toolkit,
    build_consult_permission_context,
    build_consult_toolkit,
)
from final_project.consultant.verifier import (
    REQUIRED_BLUEPRINT_FILES,
    VerificationReport,
    verify_blueprint,
)

EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

_MAX_GROUNDING_TOKENS = 1800
_MAX_ARCHITECT_BLUEPRINT_CHARS = 5000
_MAX_REPAIR_FILE_SNIPPET_CHARS = 3600
_CITATION_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"((?:docs|code)/[A-Za-z0-9_./-]+\.(?:md|py|toml|json|yaml|yml|sh)|README\.md)"
    r"(?::\d+(?:-\d+)?)?"
)
_DELIMITED_FILE_OPEN_RE = re.compile(
    r"^[ \t]*===[ \t]*FILE:[ \t]*([^\r\n=]+?)[ \t]*===[ \t]*\r?\n",
    re.MULTILINE,
)
_DELIMITED_FILE_CLOSE_RE = re.compile(
    r"(?:\r?\n)?^[ \t]*===[ \t]*END[ \t]+FILE[ \t]*===[ \t]*$",
    re.MULTILINE,
)
_THOUGHT_START_TOKEN = "<|channel>thought"
_THOUGHT_END_TOKEN = "<channel|>"
_FAST_CONSULT_SYSTEM_PROMPT = (
    "Bạn là AI-Agent Consultant chuyên sâu về AgentScope 2.0.13 và giáo trình "
    "`how-agentic-agentscope`.\n"
    "Quy tắc:\n"
    "- Trả lời đúng ngôn ngữ người dùng (ưu tiên tiếng Việt nếu câu hỏi tiếng Việt).\n"
    "- BẮT BUỘC gọi công cụ `search_course_hybrid(query=..., top_k=3)` (và `lookup_agentscope_api` khi cần) "
    "TRƯỚC KHI trả lời để giữ context gọn, không bị nén mất nguồn.\n"
    "- Kết thúc câu trả lời bằng mục `## Nguồn trích dẫn` liệt kê nguyên văn trường `source_path` "
    "(dạng `docs/...` hoặc `code/...`) do tool trả về; "
    "KHÔNG trích dẫn `chunk_id` (như `ch10_...`, `guide_...`) và TUYỆT ĐỐI KHÔNG tự bịa đường dẫn rút gọn như `docs/ch01/...` hay `code/ch02/...`.\n"
    "- Chỉ đề xuất API thật của `agentscope==2.0.13`; cấm gợi ý API cũ "
    "(`agentscope.agents`, `ReActAgent`, `DialogAgent`, `InMemoryMemory`, `agentscope.init`).\n"
    "- Không ghi file trong chế độ Fast Consult; trả lời súc tích, rõ ràng, thực chiến."
)
_ARCHITECT_SYSTEM_PROMPT = (
    "Bạn là ArchitectAgent thiết kế kiến trúc AI Agent dựa trên giáo trình "
    "`how-agentic-agentscope` và `agentscope==2.0.13`.\n"
    "Hãy xuất ĐÚNG nội dung tệp `BLUEPRINT.md` (Markdown gọn, súc tích <= 80 dòng) với đủ 3 mục bắt buộc:\n"
    "1. `## Ánh xạ chương` (BẮT BUỘC ghi nguyên văn ít nhất 1 đường dẫn `.md`/`.py` dạng `docs/...` hoặc `code/...` từ Grounding Packet; "
    "không tự bịa `part03`, không chỉ ghi `ch02`/`Ch 02` trơn, và KHÔNG bọc tên hàm minh họa từ giáo trình như `` `compress_context()` `` trong backtick nếu không cài đặt thật).\n"
    "2. `## Kiến trúc` (có sơ đồ Mermaid gọn và CHỈ liệt kê 3–6 lớp/hàm production sẽ cài đặt thật trong "
    "`tools.py` và `agent.py`; KHÔNG liệt kê `build_app`/`create_app`/helper kiểm thử `Mock*` làm symbol production).\n"
    "3. `## Checklist Production` (bảo mật, phân quyền tool, ngân sách token, sandbox, kiểm thử).\n"
    "Chỉ dùng API thật trong allowlist `agentscope==2.0.13`, KHÔNG dùng `shared.*`, `chapter*.*`, "
    "`ReActAgent`, `InMemoryMemory`, `agentscope.agents`, `agentscope.tools`, `agentscope.llm`."
)
_BUILDER_SYSTEM_PROMPT = (
    "Bạn là CodeBuilderAgent sinh mã Python Standalone chuẩn `agentscope==2.0.13`.\n"
    "Yêu cầu bắt buộc:\n"
    "- Tạo đủ 3 tệp phẳng trong thư mục blueprint: `tools.py`, `agent.py`, `test_offline.py` "
    "(mỗi tệp gọn 60–120 dòng, chạy offline không mạng/không GPU/không SSH thật).\n"
    "- Ưu tiên xuất trực tiếp cả 3 khối định dạng trong 1 lượt (KHÔNG bọc Markdown ```python bên trong):\n"
    "  === FILE: tools.py ===\n  ...mã Python thuần...\n  === END FILE ===\n"
    "  === FILE: agent.py ===\n  ...mã Python thuần...\n  === END FILE ===\n"
    "  === FILE: test_offline.py ===\n  ...mã Python thuần...\n  === END FILE ===\n"
    "  (Hoặc dùng `write_blueprint_file` từng tệp nhỏ.)\n"
    "- CHỈ import chính xác từ khối Verified Imports `agentscope==2.0.13` được cung cấp, stdlib, PyPI, "
    "hoặc import cục bộ giữa `tools` và `agent`.\n"
    "- CẤM `try/except ImportError` fallback sang module `agentscope.*` đoán mò.\n"
    "- TUYỆT ĐỐI CẤM `shared.*`, `chapter*.*`, `final_project.*`, `dotenv`, `.env`, `shell=True`, "
    "`os.system`, và module cũ/sai (`agentscope.agents`, `agentscope.tools`, `agentscope.llm`, "
    "`agentscope.tool.params`, `agentscope.mcp._base`, `ReActAgent`, `InMemoryMemory`).\n"
    "- Hợp đồng `Toolkit`, `Agent`, `AgentState`, `UserMsg`:\n"
    "  * `Toolkit(tools=[tool1, tool2])` (hoặc `toolkit.add_tool(t)`, tra cứu qua `await toolkit.get_tool_schemas()` / `toolkit.get_tool(name)` — KHÔNG có `.register_tool()` hay `.tools`!).\n"
    "  * `Agent(name='...', system_prompt='...', model=model, toolkit=toolkit, "
    "state=AgentState(session_id='s1'), context_config=ContextConfig(), react_config=ReActConfig(max_iters=4))` "
    "(KHÔNG dùng `llm=`, `tools=`, `config=`, và `AgentState` KHÔNG có `name=`).\n"
    "  * Gọi `await agent.reply(UserMsg(name='user', content='...'))` — TUYỆT ĐỐI KHÔNG truyền `str` thô.\n"
    "- Hợp đồng `ToolBase`: khai báo `name`, `description`, `input_schema = ParamsModel.model_json_schema()`, "
    "`async def check_permissions(self, tool_input, context) -> PermissionDecision` trả về "
    "`PermissionDecision(behavior=PermissionBehavior.ALLOW, message='ok')` (KHÔNG trả string `'PERMIT'`), và "
    "`async def call(self, **kwargs) -> ToolChunk` trả về "
    "`ToolChunk(content=[TextBlock(text=...)], state=ToolResultState.SUCCESS, is_last=True)` "
    "(LƯU Ý: `ToolResultState`, `TextBlock`, `UserMsg` nằm ở `agentscope.message`, KHÔNG phải `agentscope.tool`! "
    "Và `ToolResultState` chỉ có `SUCCESS`, `ERROR`, `INTERRUPTED`, `DENIED`, `RUNNING` — KHÔNG có `FAILURE`).\n"
    "- Hợp đồng mock `ChatModelBase` trong `test_offline.py`: gọi "
    "`super().__init__(credential=OpenAICredential(api_key='mock'), model='mock', "
    "parameters=OpenAIChatModel.Parameters(), stream=False); self.formatter = OpenAIChatFormatter()`, "
    "và cài `async def _call_api(self, model_name: str, messages: list, tools=None, tool_choice=None, **kwargs) -> ChatResponse` "
    "trả `ChatResponse(content=[TextBlock(text=...)], is_last=True)` (KHÔNG cài `generate()`!).\n"
    "- `test_offline.py` BẮT BUỘC có ít nhất 1 hàm ĐỒNG BỘ `def test_...():` chuẩn pytest (bên trong gọi `asyncio.run(...)` "
    "và `assert ...`) — TUYỆT ĐỐI KHÔNG dùng `async def test_...():` (pytest standalone không bật asyncio auto), "
    "và KHÔNG chỉ viết `run_offline_test()` hoặc `if __name__ == '__main__'`.\n"
    "- Giữ `tools.py`/`agent.py` tối giản: ưu tiên `Agent`, `Toolkit(tools=[...])`, `ReActConfig`, `ToolBase`, "
    "`ParamsBase`, `TextBlock`, `ToolChunk`, `ToolResultState`, `AgentState`, `Permission*`, `LocalWorkspace` "
    "(không cần kéo `AsyncSQLAlchemyStorage`/`InMemoryMessageBus`/`LocalWorkspaceManager` vào bản offline)."
)
_CORE_VERIFIED_IMPORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("agentscope.agent", ("Agent", "ContextConfig", "InjectionConfig", "ReActConfig")),
    ("agentscope.credential", ("DeepSeekCredential", "OpenAICredential")),
    ("agentscope.formatter", ("OpenAIChatFormatter",)),
    ("agentscope.message", ("TextBlock", "ToolResultState", "UserMsg")),
    ("agentscope.middleware", ("ReplyBudgetControlMiddleware",)),
    ("agentscope.model", ("ChatModelBase", "ChatResponse", "DeepSeekChatModel", "OpenAIChatModel")),
    ("agentscope.permission", ("PermissionBehavior", "PermissionContext", "PermissionDecision", "PermissionMode", "PermissionRule")),
    ("agentscope.state", ("AgentState",)),
    ("agentscope.tool", ("ParamsBase", "ToolBase", "ToolChunk", "Toolkit")),
    ("agentscope.workspace", ("LocalWorkspace",)),
)
_OUTER_FENCE_RE = re.compile(
    r"^(?:[ \t]*\r?\n)*(`{3,}|~{3,})[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n\1[ \t]*(?:\r?\n[ \t]*)*$",
    re.DOTALL,
)

__all__ = [
    "ArchitectStep",
    "BlueprintResult",
    "BuildAndVerifyStep",
    "CourseGroundStep",
    "FastConsultResult",
    "FinalizeStep",
    "build_blueprint_sop",
    "create_fast_consult_agent",
    "run_deep_blueprint",
    "run_fast_consult",
]


@dataclass
class FastConsultResult:
    """Kết quả trả về từ chế độ tư vấn nhanh `FastConsultAgent`."""

    session_id: str
    answer: str
    citations: list[str]
    backend: str
    model: str
    latency_s: float
    remembered: bool


@dataclass
class BlueprintResult:
    """Kết quả trả về từ pipeline thiết kế + kiểm chứng 4 bước `SOPEngine`."""

    session_id: str
    status: Literal["VERIFIED", "UNVERIFIED"]
    sop_phase: str
    output_dir: str
    blueprint_markdown: str
    generated_files: list[str]
    attempts_used: int
    verification_report: dict[str, Any]
    judge_report: dict[str, Any] | None
    backend: str
    model: str
    latency_s: float


def _fold_text(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower()


def _estimate_tokens(text: str) -> int:
    return int(len(text.encode("utf-8")) / 4 + 0.5)


def _truncate_to_token_budget(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or _estimate_tokens(text) <= max_tokens:
        return text
    max_bytes = max_tokens * 4
    lines = text.splitlines()
    kept: list[str] = []
    used = 0
    suffix = "\n...[truncated]..."
    budget = max(0, max_bytes - len(suffix.encode("utf-8")))
    for line in lines:
        line_bytes = len(line.encode("utf-8")) + 1
        if kept and used + line_bytes > budget:
            break
        if not kept and line_bytes > budget:
            raw = line.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
            return raw + suffix
        kept.append(line)
        used += line_bytes
    return "\n".join(kept) + suffix


def _extract_text_from_msg(msg: Msg | None) -> str:
    if msg is None:
        return ""
    parts: list[str] = []
    content = msg.content
    if isinstance(content, str):
        return content
    for block in content:
        if isinstance(block, TextBlock):
            parts.append(block.text)
    return "".join(parts)


def _extract_citations(text: str) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for match in _CITATION_RE.finditer(text or ""):
        path = match.group(1)
        if path not in seen:
            seen.add(path)
            citations.append(path)
    return citations


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pl_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(content)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _strip_outer_markdown_fence(content: str) -> str:
    """Loại bỏ một lớp Markdown fence bọc ngoài (```` ```python ... ``` ````) nếu có."""
    if not content:
        return content
    match = _OUTER_FENCE_RE.match(content)
    if match is None:
        return content
    return match.group(2) + "\n"


def _build_verified_import_block(symbol_index: ApiSymbolIndex) -> str:
    """Sinh khối import chuẩn `agentscope==2.0.13` được xác thực từ `symbol_index`."""
    lines: list[str] = []
    for module_name, symbols in _CORE_VERIFIED_IMPORTS:
        verified = [
            sym
            for sym in symbols
            if symbol_index.has_agentscope_symbol(module_name, sym)
        ]
        if verified:
            lines.append(f"from {module_name} import {', '.join(verified)}")
    return "\n".join(lines)


def _validate_and_write_blueprint_file(
    output_dir: Path,
    filename: str,
    raw_content: str,
) -> tuple[bool, str]:
    """Xác thực jail/allowlist y hệt `WriteBlueprintFileTool`, lọc thought channel và ghi nguyên tử."""
    clean_name = filename.strip()
    target, err = _resolve_safe_blueprint_path(output_dir, clean_name)
    if err is not None or target is None:
        return False, err or f"Rejected unsafe filename: {filename!r}"
    if clean_name.endswith(".py"):
        cleaned = strip_python_thought_channels(_strip_outer_markdown_fence(raw_content))
    else:
        cleaned = strip_gemma_thought_channels(raw_content)
    _atomic_write_text(target, cleaned)
    return True, str(target)


def _read_regular_blueprint_markdown(output_dir: Path) -> str | None:
    """Đọc `BLUEPRINT.md` nếu là tệp thường (không phải symlink); trả `None` nếu thiếu/lỗi."""
    bp_path = output_dir / "BLUEPRINT.md"
    if not bp_path.is_file() or bp_path.is_symlink():
        return None
    try:
        return bp_path.read_text(encoding="utf-8")
    except OSError:
        return None


def _extract_delimited_files(raw_text: str) -> list[tuple[str, str]]:
    """Tách khối `=== FILE: <name> === ... === END FILE ===` sau khi bỏ qua thought channel ngoài.

    Khác với việc chạy `strip_gemma_thought_channels` lên toàn văn (vốn có thể cắt nhầm
    literal `<|channel>thought...<channel|>` nằm bên trong mã Python không có Markdown fence),
    hàm này bỏ qua các thought block nằm ngoài khối tệp và giữ nguyên văn phần thân để bước ghi
    tự áp dụng `strip_python_thought_channels` (cho `.py`) hoặc `strip_gemma_thought_channels` (cho `.md`).
    """
    text = raw_text or ""
    extracted: list[tuple[str, str]] = []
    pos = 0
    length = len(text)

    while pos < length:
        thought_idx = text.find(_THOUGHT_START_TOKEN, pos)
        open_match = _DELIMITED_FILE_OPEN_RE.search(text, pos)
        open_idx = open_match.start() if open_match else -1

        if open_idx == -1:
            break
        if thought_idx != -1 and thought_idx < open_idx:
            end_idx = text.find(
                _THOUGHT_END_TOKEN, thought_idx + len(_THOUGHT_START_TOKEN)
            )
            if end_idx == -1:
                break
            pos = end_idx + len(_THOUGHT_END_TOKEN)
            continue

        assert open_match is not None
        fname = open_match.group(1).strip()
        body_start = open_match.end()
        close_match = _DELIMITED_FILE_CLOSE_RE.search(text, body_start)
        if close_match is None:
            pos = body_start
            continue
        if fname:
            body = text[body_start : close_match.start()]
            if fname.lower().endswith(".py"):
                body = _strip_outer_markdown_fence(body)
            extracted.append((fname, body))
        pos = close_match.end()

    return extracted


def _list_blueprint_files(output_dir: Path) -> list[str]:
    if not output_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in output_dir.iterdir()
        if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
    )


def _has_required_blueprint_sections(md: str) -> tuple[bool, list[str]]:
    folded = _fold_text(md or "")
    missing: list[str] = []
    if not any(k in folded for k in ("anh xa", "chapter mapping", "mapping")):
        missing.append("Ánh xạ chương / Mapping")
    if not any(k in folded for k in ("kien truc", "architecture")):
        missing.append("Kiến trúc / Architecture")
    if not any(k in folded for k in ("checklist", "production checklist", "production")):
        missing.append("Checklist Production")
    return not missing, missing


async def _emit_event(on_event: EventCallback | None, payload: dict[str, Any]) -> None:
    if on_event is None:
        return
    maybe_coro = on_event(payload)
    if inspect.isawaitable(maybe_coro):
        await maybe_coro


def _is_connection_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, OSError)):
        return True
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("connecterror", "apiconnectionerror", "timeout"))


def _wrap_backend_error_if_needed(
    exc: Exception,
    cfg: BackendConfig | None,
) -> Exception:
    if cfg is not None and cfg.backend == "vllm" and _is_connection_error(exc):
        return RuntimeError(format_local_backend_error(exc, cfg))
    return exc


def _resolve_model_and_labels(
    *,
    config: BackendConfig | None,
    model: ChatModelBase | None,
) -> tuple[ChatModelBase, BackendConfig | None, str, str]:
    if model is not None:
        backend_label = config.backend if config is not None else "custom"
        model_label = (
            config.model
            if config is not None
            else str(getattr(model, "model", "unknown"))
        )
        return model, config, backend_label, model_label
    resolved_cfg = config or resolve_backend_config()
    created_model = create_consultant_model(resolved_cfg)
    return created_model, resolved_cfg, resolved_cfg.backend, resolved_cfg.model


def _build_unverified_fallback_report(
    output_dir: Path,
    *,
    error_message: str,
) -> dict[str, Any]:
    return {
        "ok": False,
        "status": "UNVERIFIED",
        "layer1_ok": False,
        "layer2_ok": False,
        "sandbox_mode": "local_fallback",
        "issues": [
            {
                "layer": "layer1_static",
                "file": "pipeline",
                "line": None,
                "code": "PIPELINE_ERROR",
                "message": error_message,
                "hint": "Inspect backend connectivity, prompt limits, or step failure details.",
            }
        ],
        "pytest_stdout": "",
        "pytest_returncode": -1,
        "files_checked": _list_blueprint_files(output_dir),
        "reconcile_summary": {},
    }


async def _safe_close_auto_middleware(
    memory_manager: ConsultantMemoryManager,
    agent: Agent,
) -> None:
    auto_mws = [
        mw for mw in (agent.middlewares or []) if type(mw).__name__ == "ReMeMiddleware"
    ]
    for mw in auto_mws:
        if mw in memory_manager._auto_middlewares:
            memory_manager._auto_middlewares.remove(mw)
        try:
            await mw.close()
        except Exception:
            pass


def _format_failing_file_snippets(
    output_dir: Path,
    report: VerificationReport | None,
    *,
    max_chars: int = _MAX_REPAIR_FILE_SNIPPET_CHARS,
) -> str:
    if report is None or max_chars <= 0:
        return ""
    failing_files: list[str] = []
    has_layer2 = any(issue.layer == "layer2_sandbox" for issue in report.issues)
    if has_layer2:
        for name in ("tools.py", "agent.py", "test_offline.py"):
            if (output_dir / name).is_file() and name not in failing_files:
                failing_files.append(name)
    else:
        for issue in report.issues:
            if issue.file.endswith(".py") and issue.file not in failing_files:
                failing_files.append(issue.file)
    if not failing_files:
        for fallback in ("agent.py", "tools.py", "test_offline.py"):
            if (output_dir / fallback).is_file():
                failing_files.append(fallback)
    blocks: list[str] = []
    used = 0
    for fname in failing_files:
        target = output_dir / fname
        if not target.is_file() or target.is_symlink():
            continue
        content = target.read_text(encoding="utf-8", errors="replace").strip()
        snippet = content[:1200] + ("\n# ...[truncated]..." if len(content) > 1200 else "")
        block = f"Current {fname}:\n```python\n{snippet}\n```"
        if blocks and used + len(block) + 1 > max_chars:
            break
        blocks.append(block[:max_chars])
        used += len(block) + 1
    return "\n\n".join(blocks)


async def _evaluate_with_openjudge(
    *,
    request_text: str,
    output_dir: Path,
    blueprint_markdown: str,
    judge_model: Any | None = None,
) -> dict[str, Any]:
    """Chấm điểm tùy chọn bằng `py-openjudge==0.2.5` (cấm `text.similarity`/`jieba`)."""
    scores: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    active_judge: Any | None = judge_model

    try:
        from openjudge.graders.agent.response.response_completeness import (
            ResponseCompletenessGrader,
        )
        from openjudge.graders.code.code_bug_detection import CodeBugDetectionGrader
        from openjudge.graders.code.code_style import CodeStyleGrader
        from openjudge.graders.code.syntax_checker import SyntaxCheckGrader
        from openjudge.graders.common.instruction_following import (
            InstructionFollowingGrader,
        )
        from openjudge.models.schema.prompt_template import LanguageEnum

        code_sections: list[str] = []
        for fname in ("tools.py", "agent.py", "test_offline.py"):
            fpath = output_dir / fname
            if fpath.is_file() and not fpath.is_symlink():
                code_sections.append(
                    f"### {fname}\n```python\n{fpath.read_text(encoding='utf-8', errors='replace')}\n```"
                )
        combined_code_md = "\n\n".join(code_sections)
        full_response = (
            f"### BLUEPRINT.md\n\n{blueprint_markdown.strip()}\n\n{combined_code_md}"
        ).strip()

        for name, grader in (
            ("syntax_check", SyntaxCheckGrader()),
            ("code_style", CodeStyleGrader()),
        ):
            try:
                res = await grader.aevaluate(response=combined_code_md or full_response)
                score, reason, err = parse_openjudge_score(res)
                scores[name] = {
                    "score": score,
                    "scale": "0..1",
                    "reason": reason,
                    "error": err,
                }
                if err:
                    errors.append(err)
            except Exception as exc:
                err_msg = f"OpenJudge {name} error: {type(exc).__name__}: {exc}"
                scores[name] = {
                    "score": None,
                    "scale": "0..1",
                    "reason": err_msg,
                    "error": err_msg,
                }
                errors.append(err_msg)

        if active_judge is None:
            try:
                active_judge = create_openjudge_deepseek_model()
            except Exception as exc:
                errors.append(
                    f"OpenJudge model init failed: {type(exc).__name__}: {exc}"
                )

        if active_judge is not None:
            comp_grader = ResponseCompletenessGrader(
                model=active_judge, language=LanguageEnum.EN
            )
            inst_grader = InstructionFollowingGrader(
                model=active_judge, language=LanguageEnum.EN
            )
            bug_grader = CodeBugDetectionGrader(
                model=active_judge, language=LanguageEnum.EN
            )

            comp_res = await comp_grader.aevaluate(
                query=request_text, response=full_response
            )
            inst_res = await inst_grader.aevaluate(
                instruction=(
                    "Follow chapter mapping, standalone AgentScope 2.0.13 APIs, "
                    "security rules, and production checklist requirements."
                ),
                query=request_text,
                response=full_response,
            )
            bug_res = await bug_grader.aevaluate(
                query=request_text, response=combined_code_md or full_response
            )
            for name, res in (
                ("response_completeness", comp_res),
                ("instruction_following", inst_res),
                ("code_bug_detection", bug_res),
            ):
                score, reason, err = parse_openjudge_score(res)
                scores[name] = {
                    "score": score,
                    "scale": "1..5",
                    "reason": reason,
                    "error": err,
                }
                if err:
                    errors.append(err)
    except Exception as exc:
        errors.append(f"OpenJudge evaluation error: {type(exc).__name__}: {exc}")
    finally:
        client = getattr(active_judge, "client", None)
        if client is not None and hasattr(client, "close"):
            try:
                close_res = client.close()
                if inspect.isawaitable(close_res):
                    await close_res
            except Exception as close_exc:
                errors.append(
                    f"OpenJudge client close error: {type(close_exc).__name__}: {close_exc}"
                )

    llm_vals = [
        float(item["score"])
        for key, item in scores.items()
        if key in {"response_completeness", "instruction_following", "code_bug_detection"}
        and item["score"] is not None
    ]
    overall = round(sum(llm_vals) / len(llm_vals), 2) if (llm_vals and not errors) else None
    return {
        "backend": "openjudge:hybrid_llm",
        "ok": not errors,
        "error": "; ".join(errors) if errors else None,
        "overall_score": overall,
        "scores": scores,
    }


def _compute_trigger_ratio(model: ChatModelBase, *, default: float = 0.70) -> float:
    """Tính `trigger_ratio` trong `[0.55, 0.75]` để luôn giữ headroom cho completion."""
    ctx = getattr(model, "context_size", None)
    params = getattr(model, "parameters", None)
    max_tok = getattr(params, "max_tokens", None) if params is not None else None
    if (
        isinstance(ctx, (int, float))
        and not isinstance(ctx, bool)
        and ctx > 0
        and isinstance(max_tok, (int, float))
        and not isinstance(max_tok, bool)
        and max_tok > 0
    ):
        raw = (float(ctx) - float(max_tok)) / float(ctx)
        return round(min(0.75, max(0.55, raw)), 3)
    return min(0.75, max(0.55, default))


def create_fast_consult_agent(
    model: ChatModelBase,
    indexer: CourseIndexer,
    memory_manager: ConsultantMemoryManager,
    *,
    user_id: str = "default",
    offload_dir: Path,
    auto_memory: bool = False,
    token_budget: float = 16000.0,
) -> Agent:
    """Tạo `Agent` native cho chế độ tư vấn nhanh chỉ đọc (4 tool + 3 skill + offloader)."""
    offload_path = Path(offload_dir).resolve()
    offload_path.mkdir(parents=True, exist_ok=True)
    middlewares: list[Any] = [
        ReplyBudgetControlMiddleware(token_budget=token_budget),
        TracingMiddleware(),
    ]
    if auto_memory:
        middlewares.append(
            memory_manager.create_auto_memory_middleware(model, user_id=user_id)
        )

    return Agent(
        name="FastConsultAgent",
        system_prompt=_FAST_CONSULT_SYSTEM_PROMPT,
        model=model,
        toolkit=build_consult_toolkit(indexer, memory_manager, user_id=user_id),
        middlewares=middlewares,
        state=AgentState(permission_context=build_consult_permission_context()),
        offloader=LocalWorkspace(workdir=str(offload_path)),
        context_config=ContextConfig(
            tool_result_limit=1600,
            trigger_ratio=_compute_trigger_ratio(model),
        ),
        react_config=ReActConfig(max_iters=6),
    )


async def run_fast_consult(
    question: str,
    *,
    config: BackendConfig | None = None,
    model: ChatModelBase | None = None,
    indexer: CourseIndexer | None = None,
    store: ConsultationStore | None = None,
    memory_manager: ConsultantMemoryManager | None = None,
    user_id: str = "default",
    session_id: str | None = None,
    remember: bool = False,
    auto_memory: bool = False,
    on_event: EventCallback | None = None,
) -> FastConsultResult:
    """Chạy phiên tư vấn nhanh `FastConsultAgent` kèm trích dẫn và ghi nhớ 0-LLM tùy chọn."""
    started = time.perf_counter()
    sid = session_id or f"consult-{uuid.uuid4().hex[:12]}"
    active_model, active_cfg, backend_label, model_label = _resolve_model_and_labels(
        config=config, model=model
    )

    active_indexer = indexer or CourseIndexer()
    active_store = store or ConsultationStore(DEFAULT_OUTPUTS_DIR / "consultant.db")
    owns_memory = memory_manager is None
    active_memory = memory_manager or ConsultantMemoryManager(
        DEFAULT_OUTPUTS_DIR / "memory"
    )
    offload_dir = active_store.db_path.parent / "offload" / sid

    agent: Agent | None = None
    offloader: LocalWorkspace | None = None
    cleaned_answer = ""
    citations: list[str] = []
    remembered = False
    succeeded = False
    error_message: str | None = None

    try:
        if active_indexer._chunks is None and not active_indexer.chunks_path.is_file():
            await active_indexer.build(force=False)

        await active_store.upsert_session(
            session_id=sid,
            user_id=user_id,
            mode="consult",
            prompt=question,
            backend=backend_label,
            model=model_label,
            status="running",
        )
        await _emit_event(
            on_event,
            {"type": "CONSULT_STARTED", "session_id": sid, "backend": backend_label},
        )

        agent = create_fast_consult_agent(
            active_model,
            active_indexer,
            active_memory,
            user_id=user_id,
            offload_dir=offload_dir,
            auto_memory=auto_memory,
        )
        if isinstance(agent.offloader, LocalWorkspace):
            offloader = agent.offloader
            await offloader.initialize()

        final_msg: Msg | None = None
        delta_chunks: list[str] = []
        async for ev in agent.reply_stream(
            UserMsg(name="user", content=question),
            yield_final_msg=True,
        ):
            if isinstance(ev, Msg):
                final_msg = ev
            elif isinstance(ev, TextBlockDeltaEvent):
                if ev.delta:
                    delta_chunks.append(ev.delta)
                await _emit_event(on_event, {"type": "TEXT_DELTA", "delta": ev.delta})
            elif isinstance(ev, ToolCallStartEvent):
                await _emit_event(
                    on_event,
                    {"type": "TOOL_CALL_START", "name": getattr(ev, "name", "")},
                )
            elif isinstance(ev, ToolResultEndEvent):
                await _emit_event(
                    on_event,
                    {"type": "TOOL_RESULT_END", "name": getattr(ev, "name", "")},
                )

        raw_answer = _extract_text_from_msg(final_msg) or "".join(delta_chunks)
        cleaned_answer = strip_gemma_thought_channels(raw_answer).strip()
        citations = _extract_citations(cleaned_answer)
        chapters = detect_relevant_chapters(question)[:4]

        if remember and cleaned_answer:
            await active_memory.record_card(
                user_id=user_id,
                session_id=sid,
                title=question.strip()[:72] or "Fast Consult",
                summary=cleaned_answer[:1200],
                chapters=chapters,
                status="COMPLETED",
            )
            remembered = True

        succeeded = True
        latency_s = round(time.perf_counter() - started, 4)
        await _emit_event(
            on_event,
            {
                "type": "CONSULT_COMPLETED",
                "session_id": sid,
                "citations": citations,
                "remembered": remembered,
                "latency_s": latency_s,
            },
        )
        return FastConsultResult(
            session_id=sid,
            answer=cleaned_answer,
            citations=citations,
            backend=backend_label,
            model=model_label,
            latency_s=latency_s,
            remembered=remembered,
        )
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        raise _wrap_backend_error_if_needed(exc, active_cfg) from exc
    finally:
        latency_final = round(time.perf_counter() - started, 4)
        try:
            await active_store.upsert_session(
                session_id=sid,
                user_id=user_id,
                mode="consult",
                prompt=question,
                backend=backend_label,
                model=model_label,
                status="completed" if succeeded else "failed",
                result={
                    "citations": citations,
                    "remembered": remembered,
                    "latency_s": latency_final,
                    "error": error_message,
                },
            )
        except Exception:
            pass
        try:
            active_memory.append_trajectory(
                {
                    "session_id": sid,
                    "user_id": user_id,
                    "mode": "consult",
                    "status": "COMPLETED" if succeeded else "FAILED",
                    "reward": 1.0 if succeeded else 0.0,
                    "citations": citations,
                    "backend": backend_label,
                    "model": model_label,
                    "latency_s": latency_final,
                    "error": error_message,
                }
            )
        except Exception:
            pass
        if agent is not None and auto_memory:
            await _safe_close_auto_middleware(active_memory, agent)
        if offloader is not None:
            try:
                await offloader.close()
            except Exception:
                pass
        if owns_memory:
            try:
                await active_memory.close()
            except Exception:
                pass


class CourseGroundStep(SOPStepBase):
    """Bước 1 (0 LLM): dựng Grounding Packet gọn nhẹ từ RAG lai, ReMe và ApiSymbolIndex."""

    def __init__(
        self,
        request_text: str,
        indexer: CourseIndexer,
        memory_manager: ConsultantMemoryManager,
        run_ctx: dict[str, Any],
        *,
        user_id: str = "default",
    ) -> None:
        super().__init__(
            subject="CourseGround",
            description="Phát hiện chương, truy hồi RAG lai, ký ức user và chữ ký API 2.0.13.",
            max_attempts=1,
        )
        self._request_text = request_text
        self._indexer = indexer
        self._memory_manager = memory_manager
        self._run_ctx = run_ctx
        self._user_id = user_id

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        state.phase = SOPPhase.RUNNING
        chapters = detect_relevant_chapters(self._request_text)[:5]
        rag_hits = await self._indexer.search_hybrid(self._request_text, top_k=5)
        mem_hits = await self._memory_manager.search(
            self._request_text, user_id=self._user_id, top_k=3
        )
        symbol_index = self._indexer.get_symbol_index()
        symbol_compact = symbol_index.format_compact(chapters=chapters, max_chars=2600)

        sections: list[str] = [
            f"## Yêu cầu người dùng\n{self._request_text.strip()}",
            f"## Chương liên quan\n{', '.join(chapters)}",
        ]
        if rag_hits:
            rag_lines = []
            for hit in rag_hits:
                excerpt = str(hit.get("text", "")).strip().replace("\n", " ")[:280]
                rag_lines.append(
                    f"- [{hit['chapter']}] `{hit['source_path']}:{hit['line_start']}-{hit['line_end']}`: "
                    f"{excerpt}"
                )
            sections.append("## Trích dẫn khóa học (Hybrid RAG)\n" + "\n".join(rag_lines))
        if mem_hits:
            mem_lines = [
                f"- {str(hit.get('text', '')).strip().replace(chr(10), ' ')[:200]}"
                for hit in mem_hits
            ]
            sections.append("## Ký ức trước đó\n" + "\n".join(mem_lines))
        sections.append("## Allowlist API agentscope==2.0.13\n" + symbol_compact)

        packet = _truncate_to_token_budget("\n\n".join(sections), _MAX_GROUNDING_TOKENS)
        self._run_ctx["chapters"] = chapters
        self._run_ctx["symbol_index"] = symbol_index
        self._run_ctx["symbol_compact"] = symbol_compact
        self._run_ctx["grounding_packet"] = packet

        state.submission = [TextBlock(text=packet)]
        self.record(
            state,
            True,
            f"Grounded {len(chapters)} chapters, {len(rag_hits)} RAG hits, {len(mem_hits)} memory hits.",
            verifier="course_ground",
        )
        yield CustomEvent(
            name="COURSE_GROUNDED",
            value={"chapters": chapters, "rag_hits": len(rag_hits), "memory_hits": len(mem_hits)},
        )


class ArchitectStep(SOPStepBase):
    """Bước 2: `ArchitectAgent` clean-context sinh và kiểm tra cấu trúc `BLUEPRINT.md`."""

    def __init__(
        self,
        request_text: str,
        output_dir: Path,
        model: ChatModelBase,
        run_ctx: dict[str, Any],
        *,
        max_attempts: int = 2,
    ) -> None:
        super().__init__(
            subject="Architect",
            description="Sinh BLUEPRINT.md đầy đủ Ánh xạ chương, Kiến trúc và Checklist Production.",
            max_attempts=max_attempts,
        )
        self._request_text = request_text
        self._output_dir = Path(output_dir).resolve()
        self._model = model
        self._run_ctx = run_ctx

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        state.phase = SOPPhase.RUNNING
        packet = str(self._run_ctx.get("grounding_packet", ""))
        retry_feedback = (
            state.verifications[-1].message
            if state.verifications and not state.verifications[-1].passed
            else ""
        )
        prompt = (
            f"{packet}\n\n"
            f"Hãy tạo `BLUEPRINT.md` hoàn chỉnh cho yêu cầu: {self._request_text.strip()}"
        )
        if retry_feedback:
            prompt += f"\n\nLần trước bị từ chối vì: {retry_feedback}\nHãy bổ sung đủ các mục."

        architect = Agent(
            name="ArchitectAgent",
            system_prompt=_ARCHITECT_SYSTEM_PROMPT,
            model=self._model,
            middlewares=[
                ReplyBudgetControlMiddleware(token_budget=12000.0),
                TracingMiddleware(),
            ],
            context_config=ContextConfig(tool_result_limit=2400, trigger_ratio=0.75),
            react_config=ReActConfig(max_iters=2),
        )

        final_msg: Msg | None = None
        deltas: list[str] = []
        async for ev in architect.reply_stream(
            UserMsg(name="user", content=prompt),
            yield_final_msg=True,
        ):
            if isinstance(ev, Msg):
                final_msg = ev
            elif isinstance(ev, TextBlockDeltaEvent) and ev.delta:
                deltas.append(ev.delta)
            else:
                yield ev

        raw_output = _extract_text_from_msg(final_msg) or "".join(deltas)
        cleaned_md = strip_gemma_thought_channels(raw_output).strip()
        ok_write, write_info = _validate_and_write_blueprint_file(
            self._output_dir, "BLUEPRINT.md", cleaned_md
        )
        if not ok_write:
            self.record(state, False, write_info, verifier="blueprint_write")
            return

        self._run_ctx["blueprint_markdown"] = cleaned_md
        self._run_ctx["generated_files"] = _list_blueprint_files(self._output_dir)
        has_sections, missing = _has_required_blueprint_sections(cleaned_md)
        if not has_sections:
            self.record(
                state,
                False,
                "Missing required BLUEPRINT.md sections: " + ", ".join(missing),
                verifier="blueprint_section_check",
            )
            return

        state.submission = [TextBlock(text=cleaned_md)]
        self.record(
            state,
            True,
            "BLUEPRINT.md validated with required sections.",
            verifier="blueprint_section_check",
        )


class BuildAndVerifyStep(SOPStepBase):
    """Bước 3: `CodeBuilderAgent` clean-context + kiểm chứng hai lớp và tự sửa trong `SOPEngine`."""

    def __init__(
        self,
        output_dir: Path,
        model: ChatModelBase,
        indexer: CourseIndexer,
        run_ctx: dict[str, Any],
        *,
        max_attempts: int = 3,
        prefer_bwrap: bool = True,
        on_event: EventCallback | None = None,
    ) -> None:
        super().__init__(
            subject="BuildAndVerify",
            description="Sinh mã Standalone (tools.py, agent.py, test_offline.py) và chạy Verifier 2 lớp.",
            max_attempts=max_attempts,
        )
        self._output_dir = Path(output_dir).resolve()
        self._model = model
        self._indexer = indexer
        self._run_ctx = run_ctx
        self._prefer_bwrap = prefer_bwrap
        self._on_event = on_event

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        state.phase = SOPPhase.RUNNING
        attempt = len(state.verifications) + 1
        self._run_ctx["attempts_used"] = attempt

        symbol_index: ApiSymbolIndex = (
            self._run_ctx.get("symbol_index") or self._indexer.get_symbol_index()
        )
        chapters = list(self._run_ctx.get("chapters") or [])
        symbol_compact = str(
            self._run_ctx.get("symbol_compact")
            or symbol_index.format_compact(chapters=chapters, max_chars=2600)
        )
        blueprint_md = str(self._run_ctx.get("blueprint_markdown", "")).strip()
        if not blueprint_md:
            blueprint_md = (
                _read_regular_blueprint_markdown(self._output_dir) or ""
            ).strip()
        clipped_bp = blueprint_md[:_MAX_ARCHITECT_BLUEPRINT_CHARS]

        verified_imports = _build_verified_import_block(symbol_index)
        verified_section = (
            f"\n\n## Verified Imports (copy verbatim — NO try/except fallbacks)\n```python\n{verified_imports}\n```"
            if verified_imports
            else ""
        )
        if attempt == 1:
            prompt = (
                f"## BLUEPRINT.md\n{clipped_bp}{verified_section}\n\n"
                f"## Allowlist API agentscope==2.0.13\n{symbol_compact}\n\n"
                "Hãy sinh `tools.py`, `agent.py`, `test_offline.py` Standalone chạy offline "
                "(mỗi tệp gọn 60–120 dòng, xuất bằng `=== FILE: <name> === ... === END FILE ===` "
                "KHÔNG bọc ```python bên trong)."
            )
        else:
            prev_repair = (
                state.verifications[-1].message if state.verifications else ""
            )
            prev_report: VerificationReport | None = self._run_ctx.get(
                "verification_report"
            )
            snippets = _format_failing_file_snippets(self._output_dir, prev_report)
            prompt = (
                f"## Sửa lỗi lần {attempt}/{self.max_attempts}\n"
                f"{prev_repair}\n\n"
                f"{snippets}{verified_section}\n\n"
                f"## BLUEPRINT.md (rút gọn)\n{clipped_bp[:2400]}\n\n"
                f"## Allowlist API agentscope==2.0.13\n{symbol_compact}\n\n"
                "Hãy xuất lại các tệp đã sửa lỗi (dùng `=== FILE: <name> === ... === END FILE ===` "
                "không bọc ```python bên trong, hoặc `write_blueprint_file`). Copy chính xác import từ Verified Imports; "
                "nếu có lỗi `DOC_CODE_MISMATCH`, hãy cài đặt symbol thiếu trong `agent.py`/`tools.py` "
                "hoặc xuất lại `=== FILE: BLUEPRINT.md ===` đã đồng bộ với code."
            )

        builder = Agent(
            name="CodeBuilderAgent",
            system_prompt=_BUILDER_SYSTEM_PROMPT,
            model=self._model,
            toolkit=build_builder_toolkit(self._output_dir),
            middlewares=[
                ReplyBudgetControlMiddleware(token_budget=16000.0),
                TracingMiddleware(),
            ],
            state=AgentState(
                permission_context=build_builder_permission_context(self._output_dir)
            ),
            context_config=ContextConfig(
                tool_result_limit=2400,
                trigger_ratio=_compute_trigger_ratio(self._model),
            ),
            react_config=ReActConfig(max_iters=6),
        )

        final_msg: Msg | None = None
        deltas: list[str] = []
        async for ev in builder.reply_stream(
            UserMsg(name="user", content=prompt),
            yield_final_msg=True,
        ):
            if isinstance(ev, Msg):
                final_msg = ev
            elif isinstance(ev, TextBlockDeltaEvent) and ev.delta:
                deltas.append(ev.delta)
            else:
                yield ev

        raw_output = _extract_text_from_msg(final_msg) or "".join(deltas)
        rejected_files: list[str] = []
        for fname, fbody in _extract_delimited_files(raw_output):
            ok_write, info = _validate_and_write_blueprint_file(
                self._output_dir, fname, fbody
            )
            if not ok_write:
                rejected_files.append(f"{fname}: {info}")

        disk_blueprint_md = _read_regular_blueprint_markdown(self._output_dir)
        if disk_blueprint_md is not None:
            self._run_ctx["blueprint_markdown"] = disk_blueprint_md

        self._run_ctx["generated_files"] = _list_blueprint_files(self._output_dir)
        report = await verify_blueprint(
            self._output_dir,
            symbol_index,
            prefer_bwrap=self._prefer_bwrap,
        )
        self._run_ctx["verification_report"] = report
        await _emit_event(
            self._on_event,
            {
                "type": "VERIFICATION_RESULT",
                "attempt": attempt,
                "status": report.status,
                "sandbox_mode": report.sandbox_mode,
                "issue_count": len(report.issues),
                "rejected_files": rejected_files,
            },
        )
        yield CustomEvent(
            name="BLUEPRINT_VERIFIED" if report.ok else "BLUEPRINT_RETRY",
            value={
                "attempt": attempt,
                "status": report.status,
                "sandbox_mode": report.sandbox_mode,
                "issue_count": len(report.issues),
            },
        )

        if report.ok:
            summary = (
                f"VERIFIED on attempt {attempt} ({report.sandbox_mode}): "
                f"files={', '.join(self._run_ctx['generated_files'])}"
            )
            state.submission = [TextBlock(text=summary)]
            self.record(
                state,
                True,
                summary,
                verifier=f"two_layer_verifier:{report.sandbox_mode}",
            )
            return

        max_repair_chars = 3200
        if rejected_files:
            rejected_suffix = f"\nRejected filenames: {'; '.join(rejected_files)}"
            if len(rejected_suffix) > max_repair_chars // 2:
                rejected_suffix = rejected_suffix[: max_repair_chars // 2 - 3] + "..."
            base_budget = max(200, max_repair_chars - len(rejected_suffix))
            repair_prompt = (
                report.format_compact_repair_prompt(symbol_index, max_chars=base_budget)
                + rejected_suffix
            )
        else:
            repair_prompt = report.format_compact_repair_prompt(
                symbol_index, max_chars=max_repair_chars
            )
        self.record(
            state,
            False,
            repair_prompt or "Verification failed.",
            verifier=f"two_layer_verifier:{report.sandbox_mode}",
        )


class FinalizeStep(SOPStepBase):
    """Bước 4 (chỉ chạy khi VERIFIED): xác nhận đầu ra và chấm `OpenJudge` tùy chọn."""

    def __init__(
        self,
        request_text: str,
        output_dir: Path,
        run_ctx: dict[str, Any],
        *,
        enable_judge: bool = False,
        judge_model: Any | None = None,
    ) -> None:
        super().__init__(
            subject="Finalize",
            description="Xác nhận tệp bắt buộc, trạng thái VERIFIED và chấm OpenJudge tùy chọn.",
            max_attempts=1,
        )
        self._request_text = request_text
        self._output_dir = Path(output_dir).resolve()
        self._run_ctx = run_ctx
        self._enable_judge = enable_judge
        self._judge_model = judge_model

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        state.phase = SOPPhase.RUNNING
        report: VerificationReport | None = self._run_ctx.get("verification_report")
        missing = [
            name
            for name in REQUIRED_BLUEPRINT_FILES
            if not (self._output_dir / name).is_file()
        ]
        if report is None or not report.ok or missing:
            msg = (
                f"Finalize refused: verified={bool(report and report.ok)}, missing={missing}"
            )
            self.record(state, False, msg, verifier="finalize_gate")
            return

        if self._enable_judge:
            disk_blueprint_md = _read_regular_blueprint_markdown(self._output_dir)
            blueprint_md = (
                disk_blueprint_md
                if disk_blueprint_md
                else str(self._run_ctx.get("blueprint_markdown", ""))
            )
            judge_report = await _evaluate_with_openjudge(
                request_text=self._request_text,
                output_dir=self._output_dir,
                blueprint_markdown=blueprint_md,
                judge_model=self._judge_model,
            )
            self._run_ctx["judge_report"] = judge_report
            yield CustomEvent(
                name="OPENJUDGE_COMPLETED",
                value={
                    "ok": judge_report["ok"],
                    "overall_score": judge_report["overall_score"],
                },
            )

        files = _list_blueprint_files(self._output_dir)
        self._run_ctx["generated_files"] = files
        summary = f"Blueprint finalized VERIFIED in {self._output_dir}: {', '.join(files)}"
        state.submission = [TextBlock(text=summary)]
        self.record(state, True, summary, verifier="finalize_gate")


def build_blueprint_sop(
    request_text: str,
    output_dir: Path,
    *,
    model: ChatModelBase,
    indexer: CourseIndexer,
    memory_manager: ConsultantMemoryManager,
    user_id: str = "default",
    max_repair_rounds: int = 2,
    prefer_bwrap: bool = True,
    enable_judge: bool = False,
    judge_model: Any | None = None,
    on_event: EventCallback | None = None,
) -> tuple[SOPEngine, dict[str, Any]]:
    """Dựng trực tiếp `SOPEngine` 4 bước native cùng dict ngữ cảnh dùng chung."""
    if max_repair_rounds < 0:
        raise ValueError(f"max_repair_rounds must be >= 0, got {max_repair_rounds}.")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ctx: dict[str, Any] = {
        "request_text": request_text,
        "output_dir": str(out_dir),
        "chapters": [],
        "grounding_packet": "",
        "symbol_compact": "",
        "blueprint_markdown": "",
        "generated_files": [],
        "attempts_used": 0,
        "verification_report": None,
        "judge_report": None,
    }

    steps: list[SOPStepBase] = [
        CourseGroundStep(
            request_text,
            indexer,
            memory_manager,
            run_ctx,
            user_id=user_id,
        ),
        ArchitectStep(
            request_text,
            out_dir,
            model,
            run_ctx,
            max_attempts=2,
        ),
        BuildAndVerifyStep(
            out_dir,
            model,
            indexer,
            run_ctx,
            max_attempts=max_repair_rounds + 1,
            prefer_bwrap=prefer_bwrap,
            on_event=on_event,
        ),
        FinalizeStep(
            request_text,
            out_dir,
            run_ctx,
            enable_judge=enable_judge,
            judge_model=judge_model,
        ),
    ]
    sop = SOP(
        name="deep-blueprint-consultant",
        description="Quy trình 4 bước native (CourseGround -> Architect -> BuildAndVerify -> Finalize).",
        steps=steps,
    )
    return SOPEngine(sop=sop), run_ctx


async def run_deep_blueprint(
    request_text: str,
    *,
    output_dir: Path | None = None,
    config: BackendConfig | None = None,
    model: ChatModelBase | None = None,
    indexer: CourseIndexer | None = None,
    store: ConsultationStore | None = None,
    memory_manager: ConsultantMemoryManager | None = None,
    user_id: str = "default",
    session_id: str | None = None,
    enable_judge: bool = False,
    max_repair_rounds: int = 2,
    prefer_bwrap: bool = True,
    on_event: EventCallback | None = None,
) -> BlueprintResult:
    """Chạy `SOPEngine` 4 bước và luôn ghi báo cáo + trạng thái đơn điệu trong `finally`."""
    if max_repair_rounds < 0:
        raise ValueError(f"max_repair_rounds must be >= 0, got {max_repair_rounds}.")
    started = time.perf_counter()
    sid = session_id or f"blueprint-{uuid.uuid4().hex[:12]}"
    out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (DEFAULT_OUTPUTS_DIR / sid).resolve()
    )

    active_model, active_cfg, backend_label, model_label = _resolve_model_and_labels(
        config=config, model=model
    )
    active_indexer = indexer or CourseIndexer()
    active_store = store or ConsultationStore(DEFAULT_OUTPUTS_DIR / "consultant.db")
    owns_memory = memory_manager is None
    active_memory = memory_manager or ConsultantMemoryManager(
        DEFAULT_OUTPUTS_DIR / "memory"
    )

    engine: SOPEngine | None = None
    run_ctx: dict[str, Any] = {
        "chapters": [],
        "blueprint_markdown": "",
        "generated_files": [],
        "attempts_used": 0,
        "verification_report": None,
        "judge_report": None,
    }
    error_message: str | None = None
    session_claimed = False

    async def persist_blueprint_outcome() -> BlueprintResult:
        latency_s = round(time.perf_counter() - started, 4)
        sop_phase_obj = engine.phase if engine is not None else SOPPhase.FAILED
        sop_phase = sop_phase_obj.value
        report_obj: VerificationReport | None = run_ctx.get("verification_report")
        is_verified = (
            error_message is None
            and sop_phase_obj is SOPPhase.COMPLETED
            and report_obj is not None
            and report_obj.ok
        )
        final_status: Literal["VERIFIED", "UNVERIFIED"] = (
            "VERIFIED" if is_verified else "UNVERIFIED"
        )
        db_status = "verified" if is_verified else "failed"
        report_dict = (
            report_obj.to_dict()
            if report_obj is not None
            else _build_unverified_fallback_report(
                out_dir,
                error_message=error_message or f"SOP terminated in phase {sop_phase}.",
            )
        )
        report_dict["status"] = final_status
        report_dict["ok"] = is_verified
        try:
            _atomic_write_text(
                out_dir / "verification_report.json",
                json.dumps(report_dict, ensure_ascii=False, indent=2),
            )
        except Exception:
            pass

        judge_report: dict[str, Any] | None = run_ctx.get("judge_report")
        if judge_report is not None:
            try:
                _atomic_write_text(
                    out_dir / "judge_report.json",
                    json.dumps(judge_report, ensure_ascii=False, indent=2),
                )
            except Exception:
                pass

        generated_files = _list_blueprint_files(out_dir)
        attempts_used = int(run_ctx.get("attempts_used") or 0)
        disk_blueprint_md = _read_regular_blueprint_markdown(out_dir)
        blueprint_md = (
            disk_blueprint_md
            if disk_blueprint_md
            else str(run_ctx.get("blueprint_markdown") or "")
        )

        try:
            await active_store.upsert_session(
                session_id=sid,
                user_id=user_id,
                mode="blueprint",
                prompt=request_text,
                backend=backend_label,
                model=model_label,
                status=db_status,
                output_dir=str(out_dir),
                result={
                    "status": final_status,
                    "sop_phase": sop_phase,
                    "attempts_used": attempts_used,
                    "generated_files": generated_files,
                    "sandbox_mode": report_dict.get("sandbox_mode"),
                    "judge_ok": judge_report.get("ok") if judge_report else None,
                    "error": error_message,
                    "latency_s": latency_s,
                },
            )
        except Exception:
            pass

        try:
            await active_memory.record_card(
                user_id=user_id,
                session_id=sid,
                title=f"Blueprint ({final_status}): {request_text.strip()[:56]}",
                summary=(
                    f"Status={final_status}, SOP={sop_phase}, attempts={attempts_used}, "
                    f"files={', '.join(generated_files)}, output={out_dir}"
                ),
                chapters=list(run_ctx.get("chapters") or []),
                status=final_status,
            )
        except Exception:
            pass

        try:
            active_memory.append_trajectory(
                {
                    "session_id": sid,
                    "user_id": user_id,
                    "mode": "blueprint",
                    "status": final_status,
                    "sop_phase": sop_phase,
                    "reward": 1.0 if is_verified else 0.0,
                    "attempts_used": attempts_used,
                    "chapters": list(run_ctx.get("chapters") or []),
                    "backend": backend_label,
                    "model": model_label,
                    "latency_s": latency_s,
                    "error": error_message,
                }
            )
        except Exception:
            pass

        try:
            await _emit_event(
                on_event,
                {
                    "type": "BLUEPRINT_FINISHED",
                    "session_id": sid,
                    "status": final_status,
                    "sop_phase": sop_phase,
                    "attempts_used": attempts_used,
                    "output_dir": str(out_dir),
                },
            )
        except Exception:
            pass

        return BlueprintResult(
            session_id=sid,
            status=final_status,
            sop_phase=sop_phase,
            output_dir=str(out_dir),
            blueprint_markdown=blueprint_md,
            generated_files=generated_files,
            attempts_used=attempts_used,
            verification_report=report_dict,
            judge_report=judge_report,
            backend=backend_label,
            model=model_label,
            latency_s=latency_s,
        )

    result: BlueprintResult | None = None
    try:
        if active_indexer._chunks is None and not active_indexer.chunks_path.is_file():
            await active_indexer.build(force=False)

        # Chấp nhận session pending đã được tạo trước (ví dụ từ HTTP 202 ở Task 6).
        await active_store.upsert_session(
            session_id=sid,
            user_id=user_id,
            mode="blueprint",
            prompt=request_text,
            backend=backend_label,
            model=model_label,
            status="running",
            output_dir=str(out_dir),
        )
        session_claimed = True

        out_dir.mkdir(parents=True, exist_ok=True)
        engine, run_ctx = build_blueprint_sop(
            request_text,
            out_dir,
            model=active_model,
            indexer=active_indexer,
            memory_manager=active_memory,
            user_id=user_id,
            max_repair_rounds=max_repair_rounds,
            prefer_bwrap=prefer_bwrap,
            enable_judge=enable_judge,
            on_event=on_event,
        )

        async for ev in engine.reply_stream(UserMsg(name="user", content=request_text)):
            if isinstance(ev, CustomEvent):
                await _emit_event(
                    on_event,
                    {
                        "type": ev.name,
                        "session_id": sid,
                        "value": ev.value,
                    },
                )
            elif isinstance(ev, TextBlockDeltaEvent) and ev.delta:
                await _emit_event(
                    on_event,
                    {"type": "TEXT_DELTA", "session_id": sid, "delta": ev.delta},
                )
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        raise _wrap_backend_error_if_needed(exc, active_cfg) from exc
    finally:
        try:
            if session_claimed:
                result = await persist_blueprint_outcome()
        finally:
            if owns_memory:
                try:
                    await active_memory.close()
                except Exception:
                    pass

    assert result is not None
    return result
