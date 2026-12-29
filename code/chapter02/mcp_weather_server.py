"""Local StdIO MCP Server (mô phỏng) cung cấp dự báo thời tiết Đà Lạt cho Chương 2.

Dùng `MCPServer` của MCP Python SDK 2.x (`mcp>=2.0`, thay cho `FastMCP` của bản 1.x).
Lưu ý giao thức StdIO: KHÔNG bao giờ ghi log ra `stdout` vì `stdout` dành riêng cho
các bản tin JSON-RPC của MCP.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("dalat-weather")

_SIMULATED_FORECASTS: dict[str, list[dict[str, Any]]] = {
    "đà lạt": [
        {
            "day": 1,
            "summary": "Sáng nắng nhẹ mát mẻ, chiều có mưa rào nhẹ sau 14:00",
            "temp_min_c": 15,
            "temp_max_c": 23,
            "rain_probability": 65,
            "afternoon_rain_risk": True,
            "advice": "Ưu tiên tham quan ngoài trời (hồ/đồi thông) buổi sáng; chuyển sang cà phê yên tĩnh hoặc bảo tàng trong nhà buổi chiều.",
        },
        {
            "day": 2,
            "summary": "Sáng sương mù dịu, trưa hửng nắng; chiều nhiều mây và mưa phùn rải rác",
            "temp_min_c": 14,
            "temp_max_c": 22,
            "rain_probability": 55,
            "afternoon_rain_risk": True,
            "advice": "Đi rừng thông/Hồ Tuyền Lâm từ 07:30–11:00; buổi chiều ghé Ga Đà Lạt, Dinh Bảo Đại hoặc đọc sách tại quán cà phê trong nhà.",
        },
        {
            "day": 3,
            "summary": "Sáng trời trong, chiều mát và có khả năng mưa nhẹ sau 15:00",
            "temp_min_c": 15,
            "temp_max_c": 24,
            "rain_probability": 45,
            "afternoon_rain_risk": False,
            "advice": "Phù hợp đi dạo nhẹ buổi sáng, ăn trưa rồi rời trung tâm trước 16:00 để tránh kẹt xe đường đèo ra sân bay Liên Khương.",
        },
    ],
    "hà nội": [
        {
            "day": 1,
            "summary": "Nắng nhẹ, độ ẩm trung bình",
            "temp_min_c": 20,
            "temp_max_c": 27,
            "rain_probability": 20,
            "afternoon_rain_risk": False,
            "advice": "Thuận lợi cho các hoạt động đi bộ khu phố cổ cả ngày.",
        },
        {
            "day": 2,
            "summary": "Trời nhiều mây, chiều tối có thể có mưa rào ngắn",
            "temp_min_c": 19,
            "temp_max_c": 26,
            "rain_probability": 50,
            "afternoon_rain_risk": True,
            "advice": "Mang theo ô gấp gọn khi ra ngoài buổi chiều.",
        },
        {
            "day": 3,
            "summary": "Se lạnh sáng sớm, trời khô ráo",
            "temp_min_c": 18,
            "temp_max_c": 25,
            "rain_probability": 15,
            "afternoon_rain_risk": False,
            "advice": "Thích hợp dạo Hồ Tây buổi sáng.",
        },
    ],
}


def _normalize_city_key(name: str) -> str:
    """Chuẩn hóa tên thành phố: hạ chữ thường, bỏ dấu tiếng Việt (kể cả đ/Đ) và khoảng trắng."""
    decomposed = unicodedata.normalize("NFD", name.strip().lower().replace("đ", "d"))
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return "".join(stripped.split())


@server.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    )
)
def get_weather_forecast(city: str, days: int = 3) -> dict[str, Any]:
    """Lấy dự báo thời tiết mô phỏng theo ngày cho thành phố du lịch tại Việt Nam.

    Server tự gắn annotation `readOnlyHint=True`. Phía client vẫn nên dùng
    `trust_annotations=False` nếu không tin tưởng hoàn toàn nguồn MCP bên ngoài.
    """
    cleaned_city = city.strip()
    if not cleaned_city:
        return {
            "ok": False,
            "error": "Tên thành phố không được để trống.",
            "hint": "Truyền city='Đà Lạt' hoặc 'Hà Nội'.",
        }
    if days < 1 or days > 7:
        return {
            "ok": False,
            "error": "Số ngày dự báo phải trong khoảng 1..7.",
            "hint": "Truyền days=3 cho chuyến đi 3 ngày 2 đêm.",
        }

    normalized = _normalize_city_key(cleaned_city)
    if "dalat" in normalized:
        key = "đà lạt"
    elif "hanoi" in normalized:
        key = "hà nội"
    else:
        key = cleaned_city.lower()

    series = _SIMULATED_FORECASTS.get(key)
    if series is None:
        return {
            "ok": False,
            "city": cleaned_city,
            "simulated": True,
            "error": f"Chưa có dữ liệu mô phỏng cho '{cleaned_city}'.",
            "supported_cities": ["Đà Lạt", "Hà Nội"],
        }

    forecast = series[: min(days, len(series))]
    return {
        "ok": True,
        "city": cleaned_city,
        "simulated": True,
        "disclaimer": (
            "Dữ liệu thời tiết mô phỏng phục vụ học tập MCP StdIO; "
            "cần kiểm tra dự báo thời tiết thực tế trước khi khởi hành."
        ),
        "days_requested": days,
        "days_returned": len(forecast),
        "daily_forecast": forecast,
    }


@server.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    )
)
def get_packing_checklist(condition: str = "rainy_cool") -> dict[str, Any]:
    """Gợi ý đồ cần mang theo theo kiểu thời tiết mô phỏng (rainy_cool hoặc clear_mild)."""
    normalized = condition.strip().lower()
    if "rain" in normalized:
        items = [
            "Áo khoác gió chống thấm nhẹ",
            "Ô gấp gọn hoặc áo mưa mỏng",
            "Giày đế bám tốt, hạn chế trơn trượt khi đi đồi thông",
            "Túi zip chống nước cho điện thoại/giấy tờ",
        ]
    else:
        items = [
            "Áo khoác mỏng buổi tối (Đà Lạt se lạnh sau 18:00)",
            "Kem chống nắng và mũ nhẹ",
            "Giày đi bộ êm chân",
        ]
    return {
        "ok": True,
        "simulated": True,
        "condition": normalized or "clear_mild",
        "items": items,
    }


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
