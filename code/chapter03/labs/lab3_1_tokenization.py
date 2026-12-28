"""Lab 3-1 (offline): So sánh tokenization tiếng Việt vs tiếng Anh, JSON format và ước lượng byte/4."""

from __future__ import annotations

import json

from chapter03.travel_assistant.context_middleware import (
    estimate_tokens,
    estimate_utf8_byte_tokens,
)

SAMPLES = [
    (
        "Yêu cầu du lịch Đà Lạt",
        "Hãy lập lịch trình du lịch Đà Lạt 3 ngày 2 đêm cho một người, ưu tiên phòng yên tĩnh gần rừng thông, "
        "có thể tự nhận phòng linh hoạt, tránh quán cà phê đông đúc và kiểm tra dự báo mưa chiều trước khi sắp xếp điểm ngoài trời. "
        "Tổng ngân sách tối đa tại Đà Lạt là bốn triệu năm trăm nghìn đồng.",
        "Plan a 3-day, 2-night Da Lat trip for one traveler, preferring a quiet room near the pine forest "
        "with flexible self check-in, avoiding crowded cafes, and checking the afternoon rain forecast before scheduling outdoor stops. "
        "The total on-ground budget in Da Lat is four million five hundred thousand dong.",
    ),
    (
        "Ràng buộc đặt phòng & hủy",
        "Không tự đặt phòng khi chưa có xác nhận tường minh từ người dùng. Miễn phí hủy trước 36 giờ, trả phòng muộn miễn phí tới 15:30.",
        "Do not book a room automatically without explicit user confirmation. Free cancellation up to 36 hours prior, free late checkout until 15:30.",
    ),
]


def run_lab() -> None:
    print("=== Lab 3-1: Tokenization Tiếng Việt vs Tiếng Anh (Offline) ===\n")
    print("| Mẫu | Ngôn ngữ | Ký tự | UTF-8 Bytes | `bytes/4` (AgentScope) | `cl100k_base` | `o200k_base` |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for label, vi, en in SAMPLES:
        for lang, text in (("VI", vi), ("EN", en)):
            print(
                f"| {label} | {lang} | {len(text)} | {len(text.encode('utf-8'))} | "
                f"{estimate_utf8_byte_tokens(text)} | "
                f"{estimate_tokens(text, encoding_name='cl100k_base')} | "
                f"{estimate_tokens(text, encoding_name='o200k_base')} |"
            )

    payload = {
        "destination": "Đà Lạt",
        "nights": 2,
        "budget_vnd": 4_500_000,
        "preferences": ["rừng thông", "phòng yên tĩnh", "cà phê đọc sách"],
        "must_leave_before": "16:00",
    }
    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    pretty_json = json.dumps(payload, ensure_ascii=False, indent=2)
    escaped_json = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))

    print("\n=== So sánh định dạng JSON (chi phí token ẩn của Tool Output) ===\n")
    print("| Định dạng JSON | Bytes | `cl100k_base` | `o200k_base` |")
    print("| --- | ---: | ---: | ---: |")
    for name, s in (
        ("Compact UTF-8 (`ensure_ascii=False`)", compact_json),
        ("Pretty indent=2 (`ensure_ascii=False`)", pretty_json),
        ("Escaped ASCII (`ensure_ascii=True`)", escaped_json),
    ):
        print(
            f"| {name} | {len(s.encode('utf-8'))} | "
            f"{estimate_tokens(s, encoding_name='cl100k_base')} | "
            f"{estimate_tokens(s, encoding_name='o200k_base')} |"
        )


if __name__ == "__main__":
    run_lab()
