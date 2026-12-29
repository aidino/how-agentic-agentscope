"""Agent Harness cho Travel Assistant v2 trên `agentscope==2.0.13`.

Bao gồm đầy đủ các primitive native của AgentScope 2.0.13:
- `ToolBase` + `ParamsBase` (Pydantic JSON Schema bỏ trường `title`)
- `ToolMiddlewareBase` (`RecoveryToolMiddleware` bắt lỗi schema/validation/runtime)
- `ReadPlanTool` / `SavePlanTool` với optimistic concurrency (`expected_version` + Lock + atomic replace)
- `BookStayTool` mô phỏng thao tác ghi có `idempotency_key` và yêu cầu xác nhận HITL (`ASK`)
- `LocalSkillLoader` (`scan_subdir=True`) để nạp `SKILL.md` theo nhu cầu qua công cụ `Skill`
- `ToolGroup` + `ResetTools` để kiểm soát phạm vi hiển thị schema gửi cho LLM
- `PermissionEngine` + `PermissionRule` + `PermissionMode`
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Sequence

import tiktoken
from pydantic import Field, ValidationError

from agentscope.exception import DeveloperOrientedException
from agentscope.mcp import MCPClient
from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.skill import LocalSkillLoader
from agentscope.tool import (
    ToolBase,
    ToolChunk,
    ToolGroup,
    Toolkit,
    ToolMiddlewareBase,
    ParamsBase,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SKILLS_DIR = DEFAULT_DATA_DIR / "skills"

# Danh mục lưu trú Đà Lạt tự chứa cho Chương 2 (không phụ thuộc trực tiếp vào Chapter 1).
SIMULATED_STAYS: list[dict[str, Any]] = [
    {
        "id": "stay-tuyenlam-pine",
        "name": "Pine Hollow Retreat (mô phỏng)",
        "area": "Hồ Tuyền Lâm",
        "price_per_night": 980_000,
        "quiet": True,
        "distance_to_center_km": 6.5,
        "note": "View rừng thông, rất yên tĩnh; cách trung tâm khoảng 15-20 phút đi taxi.",
    },
    {
        "id": "stay-tuyenlam-mist",
        "name": "Misty Lake Villa (mô phỏng)",
        "area": "Hồ Tuyền Lâm",
        "price_per_night": 1_150_000,
        "quiet": True,
        "distance_to_center_km": 7.2,
        "note": "Gần bờ hồ Tuyền Lâm, không gian nghỉ dưỡng tĩnh lặng.",
    },
    {
        "id": "stay-p4-moc",
        "name": "Mộc Garden Homestay (mô phỏng)",
        "area": "Phường 4 — gần trung tâm",
        "price_per_night": 620_000,
        "quiet": True,
        "distance_to_center_km": 2.1,
        "note": "Hẻm nhỏ nhiều cây xanh, yên tĩnh ban đêm, dễ gọi xe công nghệ.",
    },
    {
        "id": "stay-phudong-hill",
        "name": "Đồi Thông Nhỏ House (mô phỏng)",
        "area": "Đường Phù Đổng Thiên Vương",
        "price_per_night": 680_000,
        "quiet": True,
        "distance_to_center_km": 3.0,
        "note": "Không gian đọc sách yên tĩnh, thuận tiện đi khu vực đồi thông phía Bắc.",
    },
    {
        "id": "stay-hoabinh-central",
        "name": "Hòa Bình Mini Hotel (mô phỏng)",
        "area": "Khu Hòa Bình — trung tâm",
        "price_per_night": 520_000,
        "quiet": False,
        "distance_to_center_km": 0.3,
        "note": "Ngay sát chợ đêm, đi bộ thuận tiện nhưng khá ồn vào buổi tối cuối tuần.",
    },
]

DEFAULT_READONLY_LOCAL_TOOLS: tuple[str, ...] = (
    "read_travel_doc",
    "search_stays",
    "estimate_budget",
    "read_plan",
    "lookup_transport_options",
    "lookup_local_cafes",
    "lookup_museum_hours",
)

_PLAN_LOCKS_GUARD = threading.Lock()
_PLAN_LOCKS: dict[Path, threading.Lock] = {}


def _get_plan_lock(plan_dir: Path) -> threading.Lock:
    resolved = plan_dir.resolve()
    with _PLAN_LOCKS_GUARD:
        lock = _PLAN_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PLAN_LOCKS[resolved] = lock
        return lock


def _json_chunk(
    payload: dict[str, Any],
    *,
    is_error: bool = False,
    metadata: dict[str, Any] | None = None,
) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.ERROR if is_error else ToolResultState.SUCCESS,
        is_last=True,
        metadata=metadata or {},
    )


def _compact_schema_hint(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Trích phần tóm tắt nhỏ của JSON Schema (required + properties.type) để gợi ý sửa lỗi."""
    if not isinstance(schema, dict):
        return {}
    props = schema.get("properties", {})
    compact_props: dict[str, Any] = {}
    if isinstance(props, dict):
        for name, spec in props.items():
            if not isinstance(spec, dict):
                continue
            info: dict[str, Any] = {}
            if "type" in spec:
                info["type"] = spec["type"]
            if "minimum" in spec:
                info["minimum"] = spec["minimum"]
            if "maximum" in spec:
                info["maximum"] = spec["maximum"]
            if "minLength" in spec:
                info["minLength"] = spec["minLength"]
            compact_props[name] = info
    return {
        "required": list(schema.get("required", [])),
        "properties": compact_props,
    }


def _file_snapshot(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "version": "missing", "content": ""}
    content = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return {"exists": True, "version": digest, "content": content}


def _resolve_safe_file(base_dir: Path, filename: str) -> tuple[Path | None, str | None]:
    cleaned = filename.strip() if isinstance(filename, str) else ""
    if not cleaned:
        return None, "Tên file không được để trống."
    if "\x00" in cleaned:
        return None, "Tên file chứa ký tự null không hợp lệ."
    rel = Path(cleaned)
    if rel.is_absolute() or rel.drive:
        return None, "Chỉ cho phép đường dẫn tương đối bên trong thư mục được phép."
    try:
        resolved_base = base_dir.resolve()
        target = (resolved_base / rel).resolve()
        if not target.is_relative_to(resolved_base):
            return None, "Đường dẫn vượt ra ngoài phạm vi thư mục được phép."
        if target == resolved_base or target.is_dir():
            return None, "Đường dẫn phải trỏ tới một file, không phải thư mục."
    except (ValueError, OSError):
        return None, "Đường dẫn file không hợp lệ."
    return target, None


def estimate_schema_tokens(schemas: list[dict[str, Any]], encoding: str = "cl100k_base") -> int:
    """Ước lượng số token của danh sách JSON Schema công cụ gửi kèm cho LLM."""
    enc = tiktoken.get_encoding(encoding)
    serialized = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
    return len(enc.encode(serialized))


class RecoveryToolMiddleware(ToolMiddlewareBase):
    """Middleware bắt lỗi validation/type/runtime và trả `ToolChunk` có gợi ý khắc phục.

    Không nuốt `asyncio.CancelledError` hay `DeveloperOrientedException` (lỗi lập trình),
    và tuyệt đối không rò rỉ traceback nội bộ sang ngữ cảnh LLM.
    """

    async def on_tool_call(
        self,
        tool: ToolBase,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[ToolChunk, None]],
    ) -> AsyncGenerator[ToolChunk, None]:
        schema_hint = _compact_schema_hint(getattr(tool, "input_schema", None))
        try:
            async for chunk in next_handler(**input_kwargs):
                yield chunk
        except (asyncio.CancelledError, DeveloperOrientedException):
            raise
        except ValidationError as exc:
            invalid_fields = [
                {
                    "field": ".".join(str(part) for part in err.get("loc", ())),
                    "type": err.get("type", "invalid"),
                    "message": err.get("msg", "Giá trị không hợp lệ."),
                }
                for err in exc.errors()
            ]
            payload = {
                "ok": False,
                "error_type": "validation_error",
                "tool_name": tool.name,
                "message": "Tham số không khớp với ràng buộc Pydantic của công cụ.",
                "invalid_fields": invalid_fields,
                "expected_schema": schema_hint,
                "hint": (
                    "Kiểm tra lại các trường trong `invalid_fields` và `expected_schema`, "
                    "bổ sung trường còn thiếu hoặc đổi đúng kiểu/khoảng giá trị rồi gọi lại."
                ),
            }
            yield _json_chunk(
                payload,
                is_error=True,
                metadata={"recovered_by": "RecoveryToolMiddleware", "error_type": "validation_error"},
            )
        except TypeError as exc:
            payload = {
                "ok": False,
                "error_type": "type_error",
                "tool_name": tool.name,
                "message": f"Sai chữ ký hoặc kiểu tham số: {exc}",
                "expected_schema": schema_hint,
                "hint": (
                    "Đối chiếu danh sách `required` và kiểu dữ liệu trong `expected_schema`, "
                    "loại bỏ khóa thừa và truyền đúng kiểu trước khi gọi lại."
                ),
            }
            yield _json_chunk(
                payload,
                is_error=True,
                metadata={"recovered_by": "RecoveryToolMiddleware", "error_type": "type_error"},
            )
        except ValueError as exc:
            payload = {
                "ok": False,
                "error_type": "value_error",
                "tool_name": tool.name,
                "message": str(exc),
                "expected_schema": schema_hint,
                "hint": (
                    "Điều chỉnh giá trị tham số theo thông báo lỗi ở `message` "
                    "rồi thử gọi lại."
                ),
            }
            yield _json_chunk(
                payload,
                is_error=True,
                metadata={"recovered_by": "RecoveryToolMiddleware", "error_type": "value_error"},
            )
        except Exception as exc:  # noqa: BLE001 — middleware phục hồi mọi lỗi runtime còn lại
            is_read_only = bool(getattr(tool, "is_read_only", False))
            recovery_hint = (
                "Công cụ chỉ đọc gặp sự cố tạm thời; có thể thử lại với tham số hợp lệ "
                "hoặc chọn phương án dự phòng."
                if is_read_only
                else (
                    "Công cụ có tác dụng phụ gặp lỗi và kết quả thực thi có thể chưa rõ "
                    "(unknown outcome). Hãy đọc lại trạng thái thực tế (`read_plan`) hoặc "
                    "giữ nguyên `idempotency_key` trước khi cân nhắc thử lại."
                )
            )
            payload = {
                "ok": False,
                "error_type": "runtime_error",
                "tool_name": tool.name,
                "exception_class": type(exc).__name__,
                "message": str(exc) or "Công cụ gặp lỗi trong quá trình thực thi.",
                "hint": recovery_hint,
            }
            yield _json_chunk(
                payload,
                is_error=True,
                metadata={"recovered_by": "RecoveryToolMiddleware", "error_type": "runtime_error"},
            )


# ---------------------------------------------------------------------------
# Pydantic ParamsBase schemas & ToolBase implementations
# ---------------------------------------------------------------------------


class ReadTravelDocParams(ParamsBase):
    filename: str = Field(
        min_length=1,
        description="Tên file tương đối trong thư mục dữ liệu, ví dụ 'preferences.md'.",
    )


class ReadTravelDocTool(ToolBase):
    """Đọc tài liệu UTF-8 trong thư mục dữ liệu du lịch cục bộ (chặn traversal/symlink)."""

    name: str = "read_travel_doc"
    description: str = (
        "Đọc tài liệu du lịch UTF-8 trong thư mục dữ liệu cục bộ "
        "(ví dụ 'preferences.md', 'constraints.md')."
    )
    input_schema: dict[str, Any] = ReadTravelDocParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    def __init__(self, data_dir: Path, middlewares: list[ToolMiddlewareBase] | None = None) -> None:
        super().__init__(middlewares=middlewares)
        self._data_dir = data_dir.resolve()

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Chỉ đọc tài liệu học tập cục bộ.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = ReadTravelDocParams.model_validate(kwargs)
        target, err = _resolve_safe_file(self._data_dir, params.filename)
        if err is not None or target is None:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "path_rejected",
                    "message": err,
                    "hint": "Chỉ truyền tên file tương đối như 'preferences.md' hoặc 'constraints.md'.",
                },
                is_error=True,
            )
        if not target.is_file():
            return _json_chunk(
                {
                    "ok": False,
                    "error": "file_not_found",
                    "message": f"Không tìm thấy tài liệu '{params.filename}'.",
                    "hint": "Kiểm tra lại tên file (có sẵn: 'preferences.md', 'constraints.md').",
                },
                is_error=True,
            )
        return _json_chunk(
            {
                "ok": True,
                "filename": params.filename.strip(),
                "content": target.read_text(encoding="utf-8"),
            }
        )


class SearchStaysParams(ParamsBase):
    area: str = Field(
        default="",
        description="Từ khóa khu vực (ví dụ 'Hồ Tuyền Lâm', 'Phường 4'). Để trống để tìm tất cả.",
    )
    max_price_per_night: int = Field(
        default=1_500_000,
        ge=0,
        description="Giá tối đa mỗi đêm (VND).",
    )
    quiet_only: bool = Field(
        default=False,
        description="Nếu true, chỉ trả về nơi lưu trú yên tĩnh.",
    )


class SearchStaysTool(ToolBase):
    """Tra cứu danh mục nơi lưu trú mô phỏng tại Đà Lạt."""

    name: str = "search_stays"
    description: str = (
        "Tra cứu danh mục nơi lưu trú mô phỏng tại Đà Lạt theo khu vực, giá tối đa/đêm và độ yên tĩnh."
    )
    input_schema: dict[str, Any] = SearchStaysParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Tra cứu danh mục lưu trú mô phỏng chỉ đọc.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = SearchStaysParams.model_validate(kwargs)
        area_query = params.area.strip().lower()
        matches = [
            stay
            for stay in SIMULATED_STAYS
            if stay["price_per_night"] <= params.max_price_per_night
            and (not params.quiet_only or stay["quiet"])
            and (not area_query or area_query in stay["area"].lower())
        ]
        matches.sort(key=lambda item: item["price_per_night"])
        return _json_chunk(
            {
                "ok": True,
                "simulated": True,
                "disclaimer": (
                    "Dữ liệu lưu trú mô phỏng học tập; cần kiểm tra giá và phòng trống thực tế."
                ),
                "count": len(matches),
                "stays": matches,
            }
        )


class EstimateBudgetParams(ParamsBase):
    nightly_rate: int = Field(ge=0, description="Giá phòng mỗi đêm (VND).")
    nights: int = Field(ge=0, description="Số đêm lưu trú.")
    daily_food: int = Field(ge=0, description="Chi phí ăn uống/cà phê mỗi ngày (VND).")
    days: int = Field(ge=0, description="Số ngày chuyến đi.")
    local_transport: int = Field(ge=0, description="Tổng chi phí di chuyển nội thành (VND).")
    tickets: int = Field(ge=0, description="Tổng vé tham quan (VND).")
    budget_limit: int = Field(default=4_500_000, ge=0, description="Trần ngân sách (VND).")


class EstimateBudgetTool(ToolBase):
    """Tính dự toán chi phí bằng số học xác định."""

    name: str = "estimate_budget"
    description: str = (
        "Tính tổng dự toán chi phí chuyến đi bằng số học xác định và kiểm tra within_budget."
    )
    input_schema: dict[str, Any] = EstimateBudgetParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Phép tính thuần không có tác dụng phụ.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = EstimateBudgetParams.model_validate(kwargs)
        stay_cost = params.nightly_rate * params.nights
        food_cost = params.daily_food * params.days
        total_cost = stay_cost + food_cost + params.local_transport + params.tickets
        delta_vnd = params.budget_limit - total_cost
        reserve_ratio = (
            round(delta_vnd / params.budget_limit * 100.0, 1)
            if params.budget_limit > 0
            else 0.0
        )
        return _json_chunk(
            {
                "ok": True,
                "stay_cost": stay_cost,
                "food_cost": food_cost,
                "local_transport": params.local_transport,
                "tickets": params.tickets,
                "total_cost": total_cost,
                "budget_limit": params.budget_limit,
                "within_budget": total_cost <= params.budget_limit,
                "delta_vnd": delta_vnd,
                "reserve_percent": reserve_ratio,
            }
        )


class ReadPlanParams(ParamsBase):
    name: str = Field(
        default="itinerary.md",
        min_length=1,
        description="Tên file kế hoạch trong thư mục chạy (mặc định 'itinerary.md').",
    )


class ReadPlanTool(ToolBase):
    """Đọc file kế hoạch kèm mã phiên bản hash nội dung (`missing` nếu chưa tồn tại)."""

    name: str = "read_plan"
    description: str = (
        "Đọc file lịch trình (mặc định 'itinerary.md') và trả về `version` để dùng khi gọi `save_plan`."
    )
    input_schema: dict[str, Any] = ReadPlanParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    def __init__(self, plan_dir: Path, middlewares: list[ToolMiddlewareBase] | None = None) -> None:
        super().__init__(middlewares=middlewares)
        self._plan_dir = plan_dir.resolve()
        self._lock = _get_plan_lock(self._plan_dir)

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Đọc file kế hoạch cục bộ chỉ đọc.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = ReadPlanParams.model_validate(kwargs)
        target, err = _resolve_safe_file(self._plan_dir, params.name)
        if err is not None or target is None:
            return _json_chunk(
                {"ok": False, "error": "path_rejected", "message": err},
                is_error=True,
            )
        try:
            with self._lock:
                if target.is_dir():
                    return _json_chunk(
                        {
                            "ok": False,
                            "error": "path_rejected",
                            "message": "Đường dẫn phải trỏ tới một file, không phải thư mục.",
                        },
                        is_error=True,
                    )
                snap = _file_snapshot(target)
        except UnicodeDecodeError:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "decode_error",
                    "message": "Không thể giải mã file kế hoạch theo UTF-8.",
                    "hint": "Kiểm tra lại mã hóa UTF-8 của file trước khi đọc.",
                },
                is_error=True,
            )
        except ValueError:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "path_rejected",
                    "message": "Đường dẫn file không hợp lệ.",
                },
                is_error=True,
            )
        return _json_chunk({"ok": True, "name": params.name.strip(), **snap})


class SavePlanParams(ParamsBase):
    name: str = Field(
        default="itinerary.md",
        min_length=1,
        description="Tên file kế hoạch (chỉ cho phép file tương đối trong thư mục kế hoạch).",
    )
    text: str = Field(
        min_length=1,
        description="Nội dung Markdown đầy đủ cần lưu.",
    )
    expected_version: str = Field(
        min_length=1,
        description="Mã `version` lấy từ `read_plan` trước đó (hoặc 'missing' nếu tạo file mới).",
    )


class SavePlanTool(ToolBase):
    """Lưu file kế hoạch có khóa lạc quan (optimistic concurrency) và ghi nguyên tử."""

    name: str = "save_plan"
    description: str = (
        "Lưu lịch trình vào thư mục kế hoạch. Bắt buộc truyền `expected_version` lấy từ `read_plan` "
        "(hoặc 'missing' khi tạo mới) để tránh ghi đè dữ liệu mới hơn."
    )
    input_schema: dict[str, Any] = SavePlanParams.model_json_schema()
    is_concurrency_safe: bool = False
    is_read_only: bool = False

    def __init__(self, plan_dir: Path, middlewares: list[ToolMiddlewareBase] | None = None) -> None:
        super().__init__(middlewares=middlewares)
        self._plan_dir = plan_dir.resolve()
        self._lock = _get_plan_lock(self._plan_dir)

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Chỉ ghi file kế hoạch trong thư mục chạy đã cô lập.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = SavePlanParams.model_validate(kwargs)
        target, err = _resolve_safe_file(self._plan_dir, params.name)
        if err is not None or target is None:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "path_rejected",
                    "message": err,
                    "hint": "Chỉ lưu file tương đối như 'itinerary.md'.",
                },
                is_error=True,
            )

        with self._lock:
            try:
                if target.is_dir():
                    return _json_chunk(
                        {
                            "ok": False,
                            "error": "path_rejected",
                            "message": "Đường dẫn phải trỏ tới một file, không phải thư mục.",
                            "hint": "Chỉ lưu file tương đối như 'itinerary.md'.",
                        },
                        is_error=True,
                    )
                current = _file_snapshot(target)
            except UnicodeDecodeError:
                return _json_chunk(
                    {
                        "ok": False,
                        "error": "decode_error",
                        "message": "File kế hoạch hiện có không phải UTF-8 hợp lệ.",
                        "hint": "Kiểm tra lại file trên đĩa trước khi ghi đè.",
                    },
                    is_error=True,
                )
            except ValueError:
                return _json_chunk(
                    {
                        "ok": False,
                        "error": "path_rejected",
                        "message": "Đường dẫn file không hợp lệ.",
                        "hint": "Chỉ lưu file tương đối như 'itinerary.md'.",
                    },
                    is_error=True,
                )
            if current["version"] != params.expected_version:
                return _json_chunk(
                    {
                        "ok": False,
                        "error": "version_conflict",
                        "message": (
                            f"Phiên bản hiện tại là '{current['version']}', không khớp "
                            f"expected_version='{params.expected_version}'."
                        ),
                        "current_version": current["version"],
                        "hint": "Hãy gọi `read_plan` để đọc nội dung mới nhất, hợp nhất thay đổi rồi lưu lại.",
                    },
                    is_error=True,
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".plan_",
                suffix=".tmp",
                dir=str(target.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                    tmp_file.write(params.text)
                os.replace(tmp_name, target)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            after = _file_snapshot(target)

        return _json_chunk(
            {
                "ok": True,
                "name": params.name.strip(),
                "version": after["version"],
                "bytes_written": len(params.text.encode("utf-8")),
            }
        )


class BookStayParams(ParamsBase):
    stay_id: str = Field(min_length=1, description="Mã nơi lưu trú từ kết quả `search_stays`.")
    nights: int = Field(ge=1, le=30, description="Số đêm đặt phòng.")
    guest_name: str = Field(min_length=1, description="Tên khách đại diện.")
    idempotency_key: str = Field(
        min_length=1,
        description="Khóa định danh logic để khử trùng lặp nếu phải thử lại sau timeout.",
    )


class BookStayTool(ToolBase):
    """Công cụ đặt phòng MÔ PHỎNG có tác dụng phụ: yêu cầu HITL (`ASK`) và hỗ trợ `idempotency_key`."""

    name: str = "book_stay_simulated"
    description: str = (
        "Đặt phòng mô phỏng (KHÔNG giao dịch thật). Thao tác ghi dữ liệu, bắt buộc có xác nhận "
        "từ người dùng và phải truyền `idempotency_key` để tránh đặt trùng khi thử lại."
    )
    input_schema: dict[str, Any] = BookStayParams.model_json_schema()
    is_concurrency_safe: bool = False
    is_read_only: bool = False

    def __init__(
        self,
        booking_store: dict[str, dict[str, Any]] | None = None,
        middlewares: list[ToolMiddlewareBase] | None = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._store = booking_store if booking_store is not None else {}
        self._lock = threading.Lock()

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="Cần người dùng xác nhận trước khi gọi book_stay_simulated.",
            decision_reason="Thao tác đặt chỗ mô phỏng làm thay đổi trạng thái (không read-only).",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = BookStayParams.model_validate(kwargs)
        stay = next((item for item in SIMULATED_STAYS if item["id"] == params.stay_id), None)
        if stay is None:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "stay_not_found",
                    "message": f"Không tìm thấy stay_id='{params.stay_id}'.",
                    "hint": "Gọi `search_stays` để lấy stay_id hợp lệ.",
                },
                is_error=True,
            )

        with self._lock:
            existing = self._store.get(params.idempotency_key)
            if existing is not None:
                return _json_chunk({**existing, "deduplicated": True})

            booking_id = f"SIM-{len(self._store) + 1:04d}"
            record = {
                "ok": True,
                "simulated": True,
                "booking_id": booking_id,
                "idempotency_key": params.idempotency_key,
                "stay_id": stay["id"],
                "stay_name": stay["name"],
                "guest_name": params.guest_name,
                "nights": params.nights,
                "total_vnd": stay["price_per_night"] * params.nights,
                "deduplicated": False,
            }
            self._store[params.idempotency_key] = record
            return _json_chunk(record)


# ---------------------------------------------------------------------------
# Nhóm công cụ mở rộng (trip_extras) phục vụ Lab 2-5 (so sánh schema tokens)
# ---------------------------------------------------------------------------


class TransportQueryParams(ParamsBase):
    origin: str = Field(default="Sân bay Liên Khương", description="Điểm xuất phát.")
    destination: str = Field(default="Trung tâm Đà Lạt", description="Điểm đến.")


class LookupTransportTool(ToolBase):
    name: str = "lookup_transport_options"
    description: str = (
        "Tra cứu phương án di chuyển mô phỏng (xe bus sân bay, taxi, xe công nghệ) "
        "kèm ước tính thời gian và chi phí một chiều tại Đà Lạt."
    )
    input_schema: dict[str, Any] = TransportQueryParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Chỉ đọc thông tin di chuyển mô phỏng.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = TransportQueryParams.model_validate(kwargs)
        return _json_chunk(
            {
                "ok": True,
                "simulated": True,
                "route": f"{params.origin} -> {params.destination}",
                "options": [
                    {"mode": "Xe bus sân bay", "duration_min": 50, "est_vnd": 50_000},
                    {"mode": "Taxi / xe công nghệ 4 chỗ", "duration_min": 40, "est_vnd": 250_000},
                ],
            }
        )


class CafeQueryParams(ParamsBase):
    quiet_only: bool = Field(default=True, description="Chỉ lọc quán yên tĩnh phù hợp đọc sách.")
    indoor_friendly: bool = Field(
        default=True,
        description="Ưu tiên không gian trong nhà tránh mưa chiều.",
    )


class LookupCafesTool(ToolBase):
    name: str = "lookup_local_cafes"
    description: str = (
        "Gợi ý quán cà phê yên tĩnh mô phỏng tại Đà Lạt phù hợp đọc sách hoặc trú mưa buổi chiều."
    )
    input_schema: dict[str, Any] = CafeQueryParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Chỉ đọc gợi ý quán cà phê mô phỏng.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = CafeQueryParams.model_validate(kwargs)
        cafes = [
            {"name": "Lặng Coffee (mô phỏng)", "quiet": True, "indoor": True, "area": "Phường 4"},
            {"name": "Thông Nắng Roastery (mô phỏng)", "quiet": True, "indoor": True, "area": "Đồi thông phía Bắc"},
            {"name": "Chợ Đêm Espresso (mô phỏng)", "quiet": False, "indoor": False, "area": "Khu Hòa Bình"},
        ]
        filtered = [
            c
            for c in cafes
            if (not params.quiet_only or c["quiet"])
            and (not params.indoor_friendly or c["indoor"])
        ]
        return _json_chunk({"ok": True, "simulated": True, "cafes": filtered})


class MuseumQueryParams(ParamsBase):
    area: str = Field(default="", description="Lọc khu vực tùy chọn.")


class LookupMuseumsTool(ToolBase):
    name: str = "lookup_museum_hours"
    description: str = (
        "Tra cứu điểm tham quan trong nhà/kiến trúc lịch sử mô phỏng (Ga Đà Lạt, Dinh Bảo Đại, Bảo tàng Lâm Đồng)."
    )
    input_schema: dict[str, Any] = MuseumQueryParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Chỉ đọc giờ mở cửa mô phỏng.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        params = MuseumQueryParams.model_validate(kwargs)
        places = [
            {
                "name": "Ga Đà Lạt (mô phỏng)",
                "area": "Phường 10",
                "hours": "07:30-17:00",
                "ticket_vnd": 50_000,
                "indoor": True,
            },
            {
                "name": "Dinh Bảo Đại III (mô phỏng)",
                "area": "Phường 4",
                "hours": "07:00-17:30",
                "ticket_vnd": 40_000,
                "indoor": True,
            },
            {
                "name": "Bảo tàng Lâm Đồng (mô phỏng)",
                "area": "Phường 10",
                "hours": "08:00-16:30",
                "ticket_vnd": 30_000,
                "indoor": True,
            },
        ]
        if params.area.strip():
            key = params.area.strip().lower()
            places = [
                p
                for p in places
                if key in p["area"].lower() or key in p["name"].lower()
            ]
        return _json_chunk({"ok": True, "simulated": True, "places": places})


# ---------------------------------------------------------------------------
# Builders (giữ đúng chữ ký public theo brief)
# ---------------------------------------------------------------------------


def build_harness_toolkit(
    *,
    skills_dir: Path,
    include_groups: bool = True,
    data_dir: Path | None = None,
    plan_dir: Path | None = None,
    mcp_clients: list[MCPClient] | None = None,
    middlewares: list[ToolMiddlewareBase] | None = None,
    booking_store: dict[str, dict[str, Any]] | None = None,
) -> Toolkit:
    """Xây dựng `Toolkit` chuẩn AgentScope 2.0.13 cho Travel Assistant v2."""
    resolved_data = (data_dir or DEFAULT_DATA_DIR).resolve()
    resolved_plan = (plan_dir or (resolved_data.parent / "outputs" / "plans")).resolve()
    active_middlewares = (
        list(middlewares) if middlewares is not None else [RecoveryToolMiddleware()]
    )

    basic_tools: list[ToolBase] = [
        ReadTravelDocTool(data_dir=resolved_data, middlewares=active_middlewares),
        SearchStaysTool(middlewares=active_middlewares),
        EstimateBudgetTool(middlewares=active_middlewares),
        ReadPlanTool(plan_dir=resolved_plan, middlewares=active_middlewares),
        SavePlanTool(plan_dir=resolved_plan, middlewares=active_middlewares),
    ]
    booking_tools: list[ToolBase] = [
        BookStayTool(booking_store=booking_store, middlewares=active_middlewares),
    ]
    extra_tools: list[ToolBase] = [
        LookupTransportTool(middlewares=active_middlewares),
        LookupCafesTool(middlewares=active_middlewares),
        LookupMuseumsTool(middlewares=active_middlewares),
    ]

    skill_loader = LocalSkillLoader(directory=str(skills_dir), scan_subdir=True)

    if not include_groups:
        return Toolkit(
            tools=basic_tools + booking_tools + extra_tools,
            skills_or_loaders=[skill_loader],
            mcps=list(mcp_clients or []),
        )

    tool_groups = [
        ToolGroup(
            name="trip_extras",
            description=(
                "Các công cụ tra cứu bổ sung chỉ đọc: phương án di chuyển sân bay, "
                "quán cà phê yên tĩnh trong nhà và giờ mở cửa bảo tàng/kiến trúc lịch sử."
            ),
            instructions=(
                "Dùng các công cụ trong nhóm này khi cần bổ sung hoạt động trong nhà trú mưa chiều "
                "hoặc ước tính di chuyển sân bay."
            ),
            tools=extra_tools,
        ),
        ToolGroup(
            name="booking",
            description=(
                "Thao tác đặt phòng mô phỏng có tác dụng phụ (bắt buộc xác nhận người dùng HITL "
                "và dùng idempotency_key)."
            ),
            instructions=(
                "Chỉ kích hoạt nhóm `booking` khi người dùng chủ động yêu cầu đặt phòng; "
                "không tự ý gọi khi chỉ mới lập kế hoạch."
            ),
            tools=booking_tools,
        ),
    ]
    return Toolkit(
        tools=basic_tools,
        skills_or_loaders=[skill_loader],
        mcps=list(mcp_clients or []),
        tool_groups=tool_groups,
    )


def build_permission_engine(
    *,
    auto_approve_readonly: bool = True,
    mode: PermissionMode = PermissionMode.DEFAULT,
    trusted_mcp_tools: Sequence[str] = (),
    deny_tools: Sequence[str] = (),
    ask_tools: Sequence[str] = ("book_stay_simulated",),
) -> PermissionEngine:
    """Tạo `PermissionEngine` thực thi nguyên tắc đặc quyền tối thiểu.

    Thứ tự ưu tiên trong `PermissionEngine` của `agentscope==2.0.13`:
    1. `deny_rules` (cao nhất ở mọi mode)
    2. `ask_rules` (chặn cả read-only fast path ở bước 3; thành `DENY` ở `DONT_ASK`)
    3. read-only fast path (`tool.check_read_only()`)
    4. `tool.check_permissions()`
    5. `allow_rules`
    6. Fallback theo `PermissionMode`
    """
    context = PermissionContext(mode=mode)
    engine = PermissionEngine(context)

    for tool_name in deny_tools:
        engine.add_rule(
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.DENY,
                source="harnessPolicy",
            )
        )

    for tool_name in ask_tools:
        engine.add_rule(
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ASK,
                source="harnessPolicy",
            )
        )

    if not auto_approve_readonly:
        for tool_name in DEFAULT_READONLY_LOCAL_TOOLS:
            engine.add_rule(
                PermissionRule(
                    tool_name=tool_name,
                    rule_content=None,
                    behavior=PermissionBehavior.ASK,
                    source="harnessPolicy",
                )
            )

    for mcp_tool_name in trusted_mcp_tools:
        engine.add_rule(
            PermissionRule(
                tool_name=mcp_tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="trustedMcpAllowlist",
            )
        )

    return engine
