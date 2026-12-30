"""5 công cụ `ToolBase` bị giam phạm vi, `PermissionContext` và `Toolkit` native."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    AdditionalWorkingDirectory,
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionRule,
)
from agentscope.skill import LocalSkillLoader
from agentscope.tool import (
    ParamsBase,
    ToolBase,
    ToolChunk,
    Toolkit,
    ToolMiddlewareBase,
)

from final_project.consultant.config import (
    strip_gemma_thought_channels,
    strip_python_thought_channels,
)
from final_project.consultant.indexer import CourseIndexer, DEFAULT_SKILLS_DIR
from final_project.consultant.memory import ConsultantMemoryManager

ALLOWED_BLUEPRINT_EXACT_NAMES: frozenset[str] = frozenset(
    {"BLUEPRINT.md", "README.md", "pyproject.toml"}
)
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_READONLY_CONSULT_TOOLS: tuple[str, ...] = (
    "search_course_hybrid",
    "read_course_excerpt",
    "lookup_agentscope_api",
    "search_memory",
)

__all__ = [
    "ALLOWED_BLUEPRINT_EXACT_NAMES",
    "LookupAgentScopeApiTool",
    "ReadCourseExcerptTool",
    "SearchCourseHybridTool",
    "SearchMemoryTool",
    "WriteBlueprintFileTool",
    "build_builder_permission_context",
    "build_builder_toolkit",
    "build_consult_permission_context",
    "build_consult_toolkit",
]


def _json_chunk(payload: dict[str, Any], *, is_error: bool = False) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False, indent=2))],
        state=ToolResultState.ERROR if is_error else ToolResultState.SUCCESS,
        is_last=True,
    )


def _text_chunk(text: str, *, is_error: bool = False) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=text)],
        state=ToolResultState.ERROR if is_error else ToolResultState.SUCCESS,
        is_last=True,
    )


def _resolve_safe_blueprint_path(
    output_dir: Path,
    filename: str,
) -> tuple[Path | None, str | None]:
    """Xác thực tên file nằm trong allowlist phẳng và không thoát khỏi `output_dir`."""
    if not isinstance(filename, str) or not filename:
        return None, "filename must be a non-empty string."
    if "\x00" in filename:
        return None, "Null bytes are not allowed in filename."
    if "/" in filename or "\\" in filename:
        return None, f"Subdirectories and path separators are blocked: {filename!r}"
    if filename.startswith("."):
        return None, f"Hidden files and env files are blocked: {filename!r}"
    if ".." in filename:
        return None, f"Path traversal sequence '..' is blocked: {filename!r}"
    if not _SAFE_FILENAME_RE.match(filename):
        return None, f"Filename contains disallowed characters: {filename!r}"
    if filename not in ALLOWED_BLUEPRINT_EXACT_NAMES and not (
        filename.endswith(".py") and filename != ".py"
    ):
        return (
            None,
            f"Filename {filename!r} is not in allowlist "
            "(BLUEPRINT.md, README.md, pyproject.toml, or *.py).",
        )

    resolved_base = output_dir.resolve()
    raw_target = resolved_base / filename
    if raw_target.is_symlink():
        return None, f"Symlink target is blocked: {filename!r}"
    if raw_target.exists() and raw_target.is_dir():
        return None, f"Target path is a directory, not a file: {filename!r}"

    try:
        resolved_target = raw_target.resolve(strict=False)
    except OSError as exc:
        return None, f"Unable to resolve target path {filename!r}: {exc}"

    if not resolved_target.is_relative_to(resolved_base) or resolved_target == resolved_base:
        return None, f"Path escapes output directory jail: {filename!r}"
    if resolved_target != raw_target or resolved_target.is_symlink():
        return None, f"Symlink redirection is blocked: {filename!r}"
    return raw_target, None


class SearchCourseHybridParams(ParamsBase):
    query: str = Field(min_length=1, description="Câu truy vấn tiếng Việt hoặc tiếng Anh.")
    chapter: str | None = Field(
        default=None,
        description="Bộ lọc chương tùy chọn (ví dụ 'ch02', 'ch10').",
    )
    kind: Literal["doc", "code"] | None = Field(
        default=None,
        description="Chỉ tìm trong tài liệu ('doc') hoặc mã nguồn ('code').",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Số kết quả tối đa.")


class SearchCourseHybridTool(ToolBase):
    """Tìm kiếm lai Hybrid RAG (`ZvecStore` ∪ BM25 + RRF) trên giáo trình và mã nguồn."""

    name: str = "search_course_hybrid"
    description: str = (
        "Tìm các đoạn giáo trình (`docs/`) và mã nguồn (`code/chapter01..10`) "
        "liên quan kèm đường dẫn tệp và phạm vi dòng chính xác."
    )
    input_schema: dict[str, Any] = SearchCourseHybridParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    def __init__(
        self,
        indexer: CourseIndexer,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._indexer = indexer

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Công cụ chỉ đọc chỉ mục khóa học cục bộ.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        try:
            params = SearchCourseHybridParams.model_validate(kwargs)
        except ValidationError as exc:
            return _json_chunk({"ok": False, "error": str(exc)}, is_error=True)

        results = await self._indexer.search_hybrid(
            params.query,
            chapter=params.chapter,
            kind=params.kind,
            top_k=params.top_k,
        )
        return _json_chunk({"ok": True, "query": params.query, "results": results})


class ReadCourseExcerptParams(ParamsBase):
    rel_path: str = Field(
        min_length=1,
        description="Đường dẫn tương đối bên trong `docs/` hoặc `code/`.",
    )
    start_line: int = Field(default=1, ge=1, description="Dòng bắt đầu (1-based).")
    end_line: int = Field(default=120, ge=1, description="Dòng kết thúc (1-based).")


class ReadCourseExcerptTool(ToolBase):
    """Đọc trích đoạn UTF-8 bị giam trong `docs/` và `code/` (chặn `.env`, traversal, symlink)."""

    name: str = "read_course_excerpt"
    description: str = (
        "Đọc trích đoạn có đánh số dòng từ tệp nằm trong `docs/` hoặc `code/`. "
        "Từ chối tuyệt đối `.env`, đường dẫn tuyệt đối, `..` và symlink thoát phạm vi."
    )
    input_schema: dict[str, Any] = ReadCourseExcerptParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    def __init__(
        self,
        indexer: CourseIndexer,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._indexer = indexer

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Công cụ chỉ đọc trích đoạn trong docs/ và code/ đã kiểm tra jail.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        try:
            params = ReadCourseExcerptParams.model_validate(kwargs)
            excerpt = self._indexer.read_excerpt(
                params.rel_path,
                start_line=params.start_line,
                end_line=params.end_line,
            )
        except (ValidationError, ValueError) as exc:
            return _json_chunk({"ok": False, "error": str(exc)}, is_error=True)

        return _text_chunk(excerpt, is_error=False)


class LookupAgentScopeApiParams(ParamsBase):
    query: str = Field(
        default="",
        description="Tên lớp/hàm `agentscope.*`, module hoặc từ khóa mô tả.",
    )
    limit: int = Field(default=10, ge=1, le=30, description="Số biểu tượng tối đa.")


class LookupAgentScopeApiTool(ToolBase):
    """Tra cứu chữ ký thật của API `agentscope==2.0.13` trong Standalone allowlist."""

    name: str = "lookup_agentscope_api"
    description: str = (
        "Tra cứu tên module, chữ ký hàm/lớp thật của `agentscope==2.0.13` "
        "và danh sách API cũ bị cấm trước khi sinh mã Standalone."
    )
    input_schema: dict[str, Any] = LookupAgentScopeApiParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    def __init__(
        self,
        indexer: CourseIndexer,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._indexer = indexer

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Công cụ chỉ đọc chỉ mục chữ ký API agentscope==2.0.13.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        try:
            params = LookupAgentScopeApiParams.model_validate(kwargs)
        except ValidationError as exc:
            return _json_chunk({"ok": False, "error": str(exc)}, is_error=True)

        sym_index = self._indexer.get_symbol_index()
        matches = sym_index.lookup(params.query, limit=params.limit)
        return _json_chunk(
            {
                "ok": True,
                "query": params.query,
                "results": [
                    {
                        "module": entry.module,
                        "symbol": entry.symbol,
                        "signature": entry.signature,
                        "chapters": entry.chapters,
                        "kind": entry.kind,
                        "doc_summary": entry.doc_summary,
                    }
                    for entry in matches
                ],
                "banned_apis": list(sym_index.banned_apis),
            }
        )


class SearchMemoryParams(ParamsBase):
    query: str = Field(min_length=1, description="Từ khóa cần tra cứu trong ký ức phiên cũ.")
    top_k: int = Field(default=4, ge=1, le=10, description="Số thẻ ký ức tối đa.")


class SearchMemoryTool(ToolBase):
    """Tìm ký ức tư vấn trước đó của đúng `user_id` qua ReMe 0-LLM."""

    name: str = "search_memory"
    description: str = (
        "Tra cứu các thẻ thiết kế/tư vấn đã lưu trước đây của người dùng hiện tại "
        "bằng ReMe cục bộ (không tốn LLM)."
    )
    input_schema: dict[str, Any] = SearchMemoryParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    def __init__(
        self,
        memory_manager: ConsultantMemoryManager,
        *,
        user_id: str = "default",
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._memory_manager = memory_manager
        self._user_id = user_id

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Công cụ chỉ đọc ký ức cục bộ của đúng user_id.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        try:
            params = SearchMemoryParams.model_validate(kwargs)
        except ValidationError as exc:
            return _json_chunk({"ok": False, "error": str(exc)}, is_error=True)

        results = await self._memory_manager.search(
            params.query,
            user_id=self._user_id,
            top_k=params.top_k,
        )
        return _json_chunk({"ok": True, "query": params.query, "results": results})


class WriteBlueprintFileParams(ParamsBase):
    filename: str = Field(
        min_length=1,
        description="Tên file phẳng trong allowlist: BLUEPRINT.md, README.md, pyproject.toml hoặc *.py.",
    )
    content: str = Field(description="Nội dung UTF-8 cần ghi vào thư mục blueprint.")


class WriteBlueprintFileTool(ToolBase):
    """Ghi file blueprint bị giam chặt trong `output_dir` (chặn traversal, symlink, `.env`)."""

    name: str = "write_blueprint_file"
    description: str = (
        "Ghi nguyên tử một file trong thư mục blueprint đích (`BLUEPRINT.md`, `README.md`, "
        "`pyproject.toml`, hoặc `*.py` phẳng). Tự động loại bỏ thought channel Gemma bị rò."
    )
    input_schema: dict[str, Any] = WriteBlueprintFileParams.model_json_schema()
    is_concurrency_safe: bool = False
    is_read_only: bool = False

    def __init__(
        self,
        output_dir: Path,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._output_dir = Path(output_dir).resolve()

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        if "filename" in tool_input:
            _, err = _resolve_safe_blueprint_path(
                self._output_dir, tool_input["filename"]
            )
            if err is not None:
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message=err,
                    decision_reason="blueprint_jail",
                )

        if context.working_directories:
            in_scope = any(
                self._output_dir.is_relative_to(Path(wd.path).resolve())
                for wd in context.working_directories.values()
            )
            if not in_scope:
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message=(
                        f"Output directory {str(self._output_dir)!r} is outside "
                        "authorized working_directories."
                    ),
                    decision_reason="working_directory_mismatch",
                )

        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message="Kiểm tra quyền ghi blueprint theo allow_rules/deny_rules của PermissionContext.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        try:
            params = WriteBlueprintFileParams.model_validate(kwargs)
        except ValidationError as exc:
            return _json_chunk({"ok": False, "error": str(exc)}, is_error=True)

        target, err = _resolve_safe_blueprint_path(self._output_dir, params.filename)
        if err is not None or target is None:
            return _json_chunk(
                {"ok": False, "error": "path_rejected", "message": err},
                is_error=True,
            )

        cleaned_content = (
            strip_python_thought_channels(params.content)
            if params.filename.endswith(".py")
            else strip_gemma_thought_channels(params.content)
        )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".bp_",
            suffix=".tmp",
            dir=str(self._output_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(cleaned_content)
            os.replace(tmp_name, target)
        except Exception as exc:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            return _json_chunk(
                {"ok": False, "error": "write_failed", "message": str(exc)},
                is_error=True,
            )

        return _json_chunk(
            {
                "ok": True,
                "filename": params.filename,
                "path": str(target),
                "bytes_written": len(cleaned_content.encode("utf-8")),
            }
        )


def build_consult_permission_context() -> PermissionContext:
    """`PermissionContext` cho pha tư vấn chỉ đọc: chặn cứng `write_blueprint_file`."""
    return PermissionContext(
        mode=PermissionMode.DEFAULT,
        deny_rules={
            "write_blueprint_file": [
                PermissionRule(
                    tool_name="write_blueprint_file",
                    rule_content=None,
                    behavior=PermissionBehavior.DENY,
                    source="consultPolicy",
                )
            ]
        },
        allow_rules={
            name: [
                PermissionRule(
                    tool_name=name,
                    rule_content=None,
                    behavior=PermissionBehavior.ALLOW,
                    source="consultPolicy",
                )
            ]
            for name in _READONLY_CONSULT_TOOLS
        },
    )


def build_builder_permission_context(output_dir: Path) -> PermissionContext:
    """`PermissionContext` cho pha dựng mã: chỉ cho phép ghi trong `output_dir`."""
    resolved = Path(output_dir).resolve()
    return PermissionContext(
        mode=PermissionMode.DEFAULT,
        working_directories={
            str(resolved): AdditionalWorkingDirectory(
                path=str(resolved),
                source="builderPolicy",
            )
        },
        allow_rules={
            "write_blueprint_file": [
                PermissionRule(
                    tool_name="write_blueprint_file",
                    rule_content=None,
                    behavior=PermissionBehavior.ALLOW,
                    source="builderPolicy",
                )
            ]
        },
    )


def build_consult_toolkit(
    indexer: CourseIndexer,
    memory_manager: ConsultantMemoryManager,
    *,
    user_id: str = "default",
    skills_dir: Path = DEFAULT_SKILLS_DIR,
) -> Toolkit:
    """Tạo `Toolkit` native cho pha tư vấn gồm 4 công cụ chỉ đọc và 3 Agent Skills."""
    loader = LocalSkillLoader(directory=str(Path(skills_dir)), scan_subdir=True)
    return Toolkit(
        tools=[
            SearchCourseHybridTool(indexer),
            ReadCourseExcerptTool(indexer),
            LookupAgentScopeApiTool(indexer),
            SearchMemoryTool(memory_manager, user_id=user_id),
        ],
        skills_or_loaders=[loader],
    )


def build_builder_toolkit(
    output_dir: Path,
    *,
    skills_dir: Path = DEFAULT_SKILLS_DIR,
) -> Toolkit:
    """Tạo `Toolkit` native cho pha dựng mã gồm `WriteBlueprintFileTool` và 3 Agent Skills."""
    loader = LocalSkillLoader(directory=str(Path(skills_dir)), scan_subdir=True)
    return Toolkit(
        tools=[WriteBlueprintFileTool(output_dir)],
        skills_or_loaders=[loader],
    )
