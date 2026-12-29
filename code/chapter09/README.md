# Chương 9 — Embodied Agent (*Tabletop Kitchen 2D Sim*, `SteeringMiddleware`, `PermissionEngine` & `RealtimeAgent`)

Mã nguồn thực hành cho [Chương 9: Embodied Agent](../../docs/part02/chapter09.md), chạy trực tiếp trên CPU với `agentscope==2.0.13` và `DeepSeekChatModel` (**không cần MuJoCo, GPU hay robot vật lý**; phần VLA / SmolVLA / Flow Matching / MuJoCo & ROS2 được phân tích sâu về nguyên lý và lộ trình mở rộng trong tài liệu).

## Cấu trúc thư mục

```text
code/chapter09/
├── kitchen_sim/
│   ├── __init__.py
│   ├── world.py                   # TabletopKitchen2D (bàn 6×5, hot_stove, inject_slip=True, evaluator)
│   ├── safety.py                  # evaluate_robot_action_safety() & PermissionEngine (chặn hot_stove/speed/payload)
│   ├── robot_tools.py             # ToolBase subclasses: observe_scene (read-only), move_arm, grasp, release, serve_dish
│   └── main.py                    # build_kitchen_agent() (Agent + SteeringMiddleware) & build_kitchen_sop() (SOPEngine)
├── labs/
│   ├── __init__.py
│   ├── lab9_1_robot_interface.py  # Lab 9-1: Phát lại quỹ đạo mẫu & probe 3 lệnh nguy hiểm (0 LLM token)
│   ├── lab9_2_closed_loop_recovery.py  # Lab 9-2: Open-loop mù vs Closed-loop recovery (inject_slip=True)
│   └── lab9_3_realtime_steering.py     # Lab 9-3: PermissionEngine DENY + SteeringMiddleware + TurnAggregator/TurnMetrics
└── tests/
    ├── test_ch09_offline.py       # 6 test tất định offline (0 LLM token)
    └── test_ch09_live.py          # 2 kịch bản live DeepSeek (tổng 8 test; mỗi kịch bản cô lập world & agent)
```

> **Thư mục dữ liệu tạm:** Mọi file JSON trace (`lab9_1_interface_demo.json`, `live_closed_loop_recovery.json`, `live_safety_steering.json`) mặc định ghi vào `code/chapter09/outputs/` (đã nằm trong `.gitignore`, tự tạo bằng `mkdir(parents=True, exist_ok=True)`).

## Chạy nhanh

```bash
# 1. Lab 9-1 offline: phát lại quỹ đạo mẫu & kiểm thử chốt an toàn (0 token)
uv run python -m chapter09.labs.lab9_1_robot_interface

# 2. Lab 9-2 live: so sánh open-loop thất bại vs closed-loop recovery (inject_slip=True)
uv run python -m chapter09.labs.lab9_2_closed_loop_recovery

# 3. Lab 9-3 live: chặn hot_stove/overspeed + đổi món giữa chừng qua SteeringMiddleware
uv run python -m chapter09.labs.lab9_3_realtime_steering

# 4. Chạy chỉ bộ test offline (0 token)
uv run pytest code/chapter09/tests/test_ch09_offline.py -v

# 5. Chạy toàn bộ test offline + 2 kịch bản live DeepSeek
uv run pytest code/chapter09/tests/ -v -s
```

## Ghi chú an toàn & kiến trúc

- **Quyền công cụ trung thực:** Chỉ `observe_scene` đặt `is_read_only=True`; 4 công cụ thay đổi trạng thái vật lý (`move_arm`, `grasp`, `release`, `serve_dish`) đều đặt `is_read_only=False`.
- **Chi tiết quan trọng về `PermissionEngine` (`agentscope==2.0.13`):**
  - `ToolBase.check_permissions()` chạy ở bước 4 trong `DEFAULT`, `ACCEPT_EDITS`, `BYPASS` và `DONT_ASK`; quyết định `DENY` được trả về nguyên vẹn **kể cả trong chế độ `BYPASS`**, đồng thời giữ nguyên thông điệp chẩn đoán chi tiết (tọa độ `hot_stove`, giới hạn tốc độ `<= 1.0`, tải trọng `<= 1500g`, hành lang vòng an toàn).
  - Ngược lại, `PermissionRule(DENY)` ở bước 1 (`_check_deny_rules`) luôn ghi đè thông báo thành chuỗi chung `"Permission to use <tool> has been denied"`, nên chỉ dùng cho luật cấm thô bên ngoài.
  - Ở chế độ `EXPLORE`, chỉ `observe_scene` được phép đi qua nhánh nhanh `check_read_only`; mọi lệnh chấp hành đều bị `DENY`.
- **Kiểm tra đường đi cắt qua `hot_stove`:** `move_arm` dùng `bresenham_cells()` kiểm tra mọi ô dọc đoạn thẳng nối `(arm_pos -> target)` trước khi tác động vào `TabletopKitchen2D`.
- **Tách bạch tác nhân và bộ đánh giá:** Giống nguyên tắc của `how-agentic` Chương 9, phản hồi lỗi `grasp` khi trượt (`status="slipped"`) không trả sẵn tọa độ mới — buộc Agent phải gọi lại `observe_scene` để hình thành vòng kín thực sự. Đồng thời `ServeDishTool` không phơi tham số `order_items` cho LLM (luôn chấm theo `active_order` của môi trường), và `TabletopKitchen2D(enforce_hardware_limits=True)` chặn trực tiếp ở tầng firmware các lệnh quá tốc, `hot_stove`, vật nóng hoặc quá tải.
