"""Khởi tạo 4 vai trò agent của Tech Editorial & Code Studio và bộ công cụ bị cô lập trong workspace."""

from __future__ import annotations

from pathlib import Path

from agentscope.agent import Agent, ReActConfig
from agentscope.message import TextBlock, ToolResultState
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

from .reconciler import format_reconciliation_report, reconcile_artifacts

CHAPTER06_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BRIEF_PATH = CHAPTER06_DIR / "data" / "briefs" / "async_rate_limiter.md"
# Mọi artifact runtime mặc định nằm dưới code/chapter06/outputs/ (đã gitignore), không ghi vào data/.
DEFAULT_STUDIO_OUTPUT_DIR = CHAPTER06_DIR / "outputs" / "studio_run"


def resolve_within_workspace(workspace_dir: Path, rel_path: str) -> Path:
    """Giải đường dẫn tương đối bên trong `workspace_dir`, chặn path traversal."""
    root = Path(workspace_dir).resolve()
    raw = Path(rel_path)
    if raw.is_absolute():
        raise ValueError(f"Không cho phép đường dẫn tuyệt đối ngoài workspace: {rel_path}")
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Đường dẫn vượt khỏi workspace ({root}): {rel_path}") from exc
    return target


def build_workspace_permission_context(
    allowed_write_tools: list[str] | None = None,
) -> PermissionContext:
    """Tạo PermissionContext chế độ DEFAULT với allow_rules tường minh cho tool ghi/thực thi mã."""
    allow_rules: dict[str, list[PermissionRule]] = {}
    for tool_name in allowed_write_tools or []:
        allow_rules[tool_name] = [
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="session",
            ),
        ]
    return PermissionContext(
        mode=PermissionMode.DEFAULT,
        allow_rules=allow_rules,
    )


def build_workspace_tools(
    workspace_dir: Path,
    *,
    allow_write: bool = False,
    include_reconciler: bool = False,
) -> list[ToolBase]:
    """Tạo bộ công cụ thao tác tệp an toàn bị cô lập trong `workspace_dir`."""
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)

    async def list_workspace_files() -> ToolChunk:
        """Liệt kê tất cả tệp hiện có trong workspace của studio."""
        files = sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file())
        body = "\n".join(files) if files else "(workspace hiện đang trống)"
        return ToolChunk(
            content=[TextBlock(text=body)],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    async def read_workspace_file(rel_path: str) -> ToolChunk:
        """Đọc nội dung một tệp tương đối trong workspace."""
        try:
            target = resolve_within_workspace(ws, rel_path)
            if not target.is_file():
                return ToolChunk(
                    content=[TextBlock(text=f"Không tìm thấy tệp: {rel_path}")],
                    state=ToolResultState.ERROR,
                    is_last=True,
                )
            text = target.read_text(encoding="utf-8")
            return ToolChunk(
                content=[TextBlock(text=text)],
                state=ToolResultState.SUCCESS,
                is_last=True,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolChunk(
                content=[TextBlock(text=f"Lỗi đọc tệp {rel_path}: {exc}")],
                state=ToolResultState.ERROR,
                is_last=True,
            )

    tools: list[ToolBase] = [
        FunctionTool(list_workspace_files, is_read_only=True),
        FunctionTool(read_workspace_file, is_read_only=True),
    ]

    if allow_write:

        async def write_workspace_file(rel_path: str, content: str) -> ToolChunk:
            """Ghi đè hoặc tạo mới tệp văn bản/code bên trong workspace của studio."""
            try:
                target = resolve_within_workspace(ws, rel_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return ToolChunk(
                    content=[TextBlock(text=f"Đã ghi {rel_path} ({len(content)} ký tự).")],
                    state=ToolResultState.SUCCESS,
                    is_last=True,
                )
            except Exception as exc:  # noqa: BLE001
                return ToolChunk(
                    content=[TextBlock(text=f"Lỗi ghi tệp {rel_path}: {exc}")],
                    state=ToolResultState.ERROR,
                    is_last=True,
                )

        tools.append(FunctionTool(write_workspace_file, is_read_only=False))

    if include_reconciler:

        async def run_reconcile_check(
            doc_rel_path: str = "article.md",
            code_rel_path: str = "rate_limiter.py",
        ) -> ToolChunk:
            """Chạy kiểm tra đồng bộ tài liệu ↔ code và chạy thử mã Python thực thi."""
            try:
                doc_p = resolve_within_workspace(ws, doc_rel_path)
                code_p = resolve_within_workspace(ws, code_rel_path)
                report = reconcile_artifacts(doc_p, code_p, run_code_check=True)
                return ToolChunk(
                    content=[TextBlock(text=format_reconciliation_report(report))],
                    state=ToolResultState.SUCCESS if report["ok"] else ToolResultState.ERROR,
                    is_last=True,
                )
            except Exception as exc:  # noqa: BLE001
                return ToolChunk(
                    content=[TextBlock(text=f"Lỗi reconcile: {exc}")],
                    state=ToolResultState.ERROR,
                    is_last=True,
                )

        # run_reconcile_check thực thi mã Python do LLM sinh qua subprocess.run
        # (env đã lọc secret, chạy với `-I` và rlimit CPU/RAM), vẫn bắt buộc
        # is_read_only=False để đi qua PermissionEngine.allow_rules.
        tools.append(FunctionTool(run_reconcile_check, is_read_only=False))

    return tools


def _default_model(max_tokens: int = 1800) -> ChatModelBase:
    return create_deepseek_model(
        temperature=0.0,
        thinking_enable=False,
        max_tokens=max_tokens,
    )


def create_editor_in_chief(
    workspace_dir: Path,
    *,
    model: ChatModelBase | None = None,
    max_iters: int = 8,
) -> Agent:
    """Leader của TeamPipeline: lập kế hoạch, giao việc qua TeamAssign, tổng hợp & kiểm duyệt cuối."""
    system_prompt = (
        "Bạn là EditorInChief điều phối đội Tech Editorial & Code Studio.\n"
        "Bạn KHÔNG tự viết bài hay code dài. Hãy giao việc qua công cụ `TeamAssign` cho đúng thành viên:\n"
        "1. Gọi `Researcher` để tóm tắt yêu cầu kỹ thuật, hợp đồng API và edge-case.\n"
        "2. Gọi `EngineerWriter` (truyền ĐẦY ĐỦ brief + hợp đồng API từ Researcher) để ghi `rate_limiter.py` và `article.md`.\n"
        "3. Gọi `Reviewer` để đọc trực tiếp tệp trên đĩa và chạy kiểm tra đồng bộ `run_reconcile_check`.\n"
        "4. Nếu `Reviewer` báo FAIL, giao lại cho `EngineerWriter` kèm lỗi cụ thể rồi nhờ `Reviewer` kiểm tra lại.\n"
        "Lưu ý: Thành viên KHÔNG nhìn thấy ngữ cảnh của bạn, vì vậy mỗi prompt `TeamAssign` phải đủ dữ kiện.\n"
        "Sau khi `run_reconcile_check` đạt PASS, tóm tắt kết quả cuối cùng ngắn gọn bằng tiếng Việt."
    )
    tools = build_workspace_tools(workspace_dir, allow_write=False, include_reconciler=True)
    return Agent(
        name="EditorInChief",
        system_prompt=system_prompt,
        model=model or _default_model(max_tokens=3000),
        toolkit=Toolkit(tools=tools),
        state=AgentState(
            permission_context=build_workspace_permission_context(
                allowed_write_tools=["run_reconcile_check"]
            )
        ),
        react_config=ReActConfig(max_iters=max_iters),
    )


def create_researcher(
    workspace_dir: Path,
    *,
    model: ChatModelBase | None = None,
    max_iters: int = 4,
) -> Agent:
    """Worker chỉ đọc: phân tích brief, chốt hợp đồng API và edge-case."""
    system_prompt = (
        "Bạn là Researcher của Tech Editorial & Code Studio.\n"
        "Chỉ đọc brief và tóm tắt NGẮN GỌN (<= 200 từ) bằng tiếng Việt:\n"
        "- Danh sách chính xác tên lớp, phương thức, tham số, kiểu trả về.\n"
        "- Danh sách edge-case bắt buộc (ví dụ `tokens > capacity`, `time.monotonic()`, `asyncio.Lock`).\n"
        "- Khung mục lục ngắn gọn cho `article.md`.\n"
        "Không tạo tệp; chỉ trả bản tóm tắt rõ ràng để EditorInChief chuyển cho EngineerWriter."
    )
    tools = build_workspace_tools(workspace_dir, allow_write=False, include_reconciler=False)
    return Agent(
        name="Researcher",
        system_prompt=system_prompt,
        model=model or _default_model(max_tokens=800),
        toolkit=Toolkit(tools=tools),
        state=AgentState(permission_context=build_workspace_permission_context()),
        react_config=ReActConfig(max_iters=max_iters),
    )


def create_engineer_writer(
    workspace_dir: Path,
    *,
    model: ChatModelBase | None = None,
    max_iters: int = 6,
) -> Agent:
    """Worker có quyền ghi trong workspace: tạo `rate_limiter.py` và `article.md` đồng bộ."""
    system_prompt = (
        "Bạn là EngineerWriter của Tech Editorial & Code Studio.\n"
        "Nhiệm vụ: dùng công cụ `write_workspace_file` tạo chính xác 2 tệp trong workspace:\n"
        "1. `rate_limiter.py` — Python 3.12 stdlib only, code sạch, đầy đủ validation và khối `if __name__ == '__main__':` tự kiểm chứng in `OK: ...`.\n"
        "2. `article.md` — bài viết tiếng Việt súc tích (250–450 từ) có mục bài toán, nguyên lý, ví dụ ```python``` khớp 100% tên lớp/hàm với `rate_limiter.py`, và mục edge-case.\n"
        "Nếu nhận góp ý sửa lỗi, hãy đọc tệp hiện có rồi ghi lại bản đã sửa hoàn chỉnh.\n"
        "Kết thúc bằng báo cáo ngắn liệt kê tệp đã ghi và các tên lớp/phương thức công khai."
    )
    tools = build_workspace_tools(workspace_dir, allow_write=True, include_reconciler=False)
    return Agent(
        name="EngineerWriter",
        system_prompt=system_prompt,
        model=model or _default_model(max_tokens=4096),
        toolkit=Toolkit(tools=tools),
        state=AgentState(
            permission_context=build_workspace_permission_context(
                allowed_write_tools=["write_workspace_file"]
            )
        ),
        react_config=ReActConfig(max_iters=max_iters),
    )


def create_reviewer(
    workspace_dir: Path,
    *,
    model: ChatModelBase | None = None,
    max_iters: int = 5,
) -> Agent:
    """Worker phản biện không có quyền ghi tệp; chạy `run_reconcile_check` qua allow_rules tường minh."""
    system_prompt = (
        "Bạn là Reviewer độc lập của Tech Editorial & Code Studio.\n"
        "Tuyệt đối KHÔNG tin lời tự báo cáo. Luôn:\n"
        "1. Gọi `run_reconcile_check` với `doc_rel_path='article.md'` và `code_rel_path='rate_limiter.py'`.\n"
        "2. Đọc nhanh `article.md` và `rate_limiter.py` bằng `read_workspace_file` để kiểm tra ví dụ, edge-case và tên API.\n"
        "3. Trả kết luận ngắn gọn: `PASS` hoặc `FAIL`, kèm lỗi cụ thể và hướng sửa nếu chưa đạt."
    )
    tools = build_workspace_tools(workspace_dir, allow_write=False, include_reconciler=True)
    return Agent(
        name="Reviewer",
        system_prompt=system_prompt,
        model=model or _default_model(max_tokens=1200),
        toolkit=Toolkit(tools=tools),
        state=AgentState(
            permission_context=build_workspace_permission_context(
                allowed_write_tools=["run_reconcile_check"]
            )
        ),
        react_config=ReActConfig(max_iters=max_iters),
    )
