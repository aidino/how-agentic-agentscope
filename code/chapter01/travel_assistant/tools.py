"""Các công cụ đọc tài liệu, tra nơi lưu trú mô phỏng và dự toán chi phí cho Chương 1.

Tất cả công cụ đều là read-only/pure (`is_read_only=True`). Trong `agentscope==2.0.13`,
`FunctionTool(permission=None)` chỉ rơi về `PermissionBehavior.ASK` khi `is_read_only=False`
(mặc định); với `is_read_only=True`, bước 3 (read-only fast path) của `PermissionEngine`
đã tự động cho phép trước bước 4 (`tool.check_permissions()`). Do đó `_READ_ONLY_ALLOW`
được giữ như tài liệu phòng thủ tường minh; muốn ép HITL `ASK` lên tool chỉ đọc thì phải
cấu hình `ask_rules`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, ToolChunk, Toolkit

_READ_ONLY_ALLOW = PermissionDecision(
    behavior=PermissionBehavior.ALLOW,
    message="Công cụ chỉ đọc/tính toán an toàn trên dữ liệu học tập cục bộ.",
)

# Danh mục lưu trú Đà Lạt mô phỏng (không phải giá phòng thời gian thực).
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


def _json_chunk(payload: dict[str, Any], *, is_error: bool = False) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.ERROR if is_error else ToolResultState.SUCCESS,
        is_last=True,
    )


def build_travel_toolkit(data_dir: Path) -> Toolkit:
    """Tạo `Toolkit` của AgentScope 2.0.13 gồm 3 công cụ cho Travel Assistant v1.

    Args:
        data_dir: Thư mục chứa các file dữ liệu chuyến đi (`preferences.md`, `constraints.md`).
    """
    base_dir = data_dir.resolve()

    def read_travel_doc(
        filename: Annotated[
            str,
            Field(description="Tên file tương đối trong thư mục dữ liệu, ví dụ 'preferences.md'."),
        ],
    ) -> ToolChunk:
        """Đọc tài liệu UTF-8 trong thư mục dữ liệu du lịch cục bộ."""
        if not isinstance(filename, str) or not filename.strip():
            return _json_chunk(
                {"ok": False, "error": "Tên file không được để trống."},
                is_error=True,
            )

        raw_name = filename.strip()
        if "\x00" in raw_name:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "Tên file chứa ký tự null byte không hợp lệ.",
                },
                is_error=True,
            )

        try:
            relative = Path(raw_name)
            if relative.is_absolute() or relative.drive:
                return _json_chunk(
                    {
                        "ok": False,
                        "error": "Chỉ cho phép đọc đường dẫn tương đối bên trong thư mục dữ liệu.",
                    },
                    is_error=True,
                )

            # Resolve cả symlink trước khi kiểm tra is_relative_to để chặn thoát khỏi thư mục dữ liệu.
            target = (base_dir / relative).resolve()
            if not target.is_relative_to(base_dir):
                return _json_chunk(
                    {
                        "ok": False,
                        "error": "Đường dẫn vượt ra ngoài phạm vi thư mục dữ liệu được phép.",
                    },
                    is_error=True,
                )

            if not target.is_file():
                return _json_chunk(
                    {
                        "ok": False,
                        "error": f"Không tìm thấy tài liệu '{raw_name}' trong thư mục dữ liệu.",
                    },
                    is_error=True,
                )
        except ValueError:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "Đường dẫn tài liệu không hợp lệ.",
                },
                is_error=True,
            )

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return _json_chunk(
                {
                    "ok": False,
                    "error": f"Không thể giải mã tài liệu '{relative.as_posix()}' theo chuẩn UTF-8.",
                },
                is_error=True,
            )
        except ValueError:
            return _json_chunk(
                {
                    "ok": False,
                    "error": "Đường dẫn tài liệu không hợp lệ.",
                },
                is_error=True,
            )

        return _json_chunk(
            {
                "ok": True,
                "filename": relative.as_posix(),
                "content": content,
            }
        )

    def search_stays(
        area: Annotated[
            str,
            Field(
                description="Từ khóa khu vực muốn tìm (ví dụ 'Hồ Tuyền Lâm', 'Phường 4'). Để trống để tìm toàn bộ."
            ),
        ] = "",
        max_price_per_night: Annotated[
            int,
            Field(description="Giá tối đa mỗi đêm theo VND.", ge=0),
        ] = 1_500_000,
        quiet_only: Annotated[
            bool,
            Field(description="Nếu true, chỉ trả về nơi lưu trú yên tĩnh."),
        ] = False,
    ) -> ToolChunk:
        """Tra cứu danh mục nơi lưu trú mô phỏng tại Đà Lạt theo khu vực, giá và độ yên tĩnh."""
        if max_price_per_night < 0:
            return _json_chunk(
                {"ok": False, "error": "max_price_per_night phải >= 0."},
                is_error=True,
            )

        area_query = area.strip().lower()
        matches = [
            stay
            for stay in SIMULATED_STAYS
            if stay["price_per_night"] <= max_price_per_night
            and (not quiet_only or stay["quiet"])
            and (not area_query or area_query in stay["area"].lower())
        ]
        matches.sort(key=lambda item: item["price_per_night"])
        return _json_chunk(
            {
                "ok": True,
                "simulated": True,
                "disclaimer": "Dữ liệu lưu trú mô phỏng cho mục đích học tập; cần kiểm tra giá và phòng trống thực tế trước khi đặt.",
                "filters": {
                    "area": area.strip(),
                    "max_price_per_night": max_price_per_night,
                    "quiet_only": quiet_only,
                },
                "count": len(matches),
                "stays": matches,
            }
        )

    def estimate_budget(
        nightly_rate: Annotated[int, Field(description="Giá phòng mỗi đêm (VND).", ge=0)],
        nights: Annotated[int, Field(description="Số đêm lưu trú.", ge=0)],
        daily_food: Annotated[int, Field(description="Chi phí ăn uống và cà phê mỗi ngày (VND).", ge=0)],
        days: Annotated[int, Field(description="Số ngày chuyến đi.", ge=0)],
        local_transport: Annotated[int, Field(description="Tổng chi phí di chuyển nội thành (VND).", ge=0)],
        tickets: Annotated[int, Field(description="Tổng vé tham quan (VND).", ge=0)],
        budget_limit: Annotated[int, Field(description="Ngân sách tối đa (VND).", ge=0)] = 4_500_000,
    ) -> ToolChunk:
        """Tính tổng dự toán chi phí chuyến đi bằng số học xác định và kiểm tra giới hạn ngân sách."""
        values = {
            "nightly_rate": nightly_rate,
            "nights": nights,
            "daily_food": daily_food,
            "days": days,
            "local_transport": local_transport,
            "tickets": tickets,
            "budget_limit": budget_limit,
        }
        negatives = [k for k, v in values.items() if v < 0]
        if negatives:
            return _json_chunk(
                {
                    "ok": False,
                    "error": f"Các tham số chi phí phải >= 0: {', '.join(negatives)}.",
                },
                is_error=True,
            )

        stay_cost = nightly_rate * nights
        food_cost = daily_food * days
        total_cost = stay_cost + food_cost + local_transport + tickets
        delta_vnd = budget_limit - total_cost
        return _json_chunk(
            {
                "ok": True,
                "stay_cost": stay_cost,
                "food_cost": food_cost,
                "local_transport": local_transport,
                "tickets": tickets,
                "total_cost": total_cost,
                "budget_limit": budget_limit,
                "within_budget": total_cost <= budget_limit,
                "delta_vnd": delta_vnd,
            }
        )

    return Toolkit(
        tools=[
            FunctionTool(
                read_travel_doc,
                name="read_travel_doc",
                is_read_only=True,
                permission=_READ_ONLY_ALLOW,
            ),
            FunctionTool(
                search_stays,
                name="search_stays",
                is_read_only=True,
                permission=_READ_ONLY_ALLOW,
            ),
            FunctionTool(
                estimate_budget,
                name="estimate_budget",
                is_read_only=True,
                permission=_READ_ONLY_ALLOW,
            ),
        ]
    )
