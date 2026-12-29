"""Lớp chốt chặn an toàn vật lý gắn trực tiếp vào `PermissionEngine` của AgentScope 2.0.13.

Kiến trúc thực thi một lớp tập trung tại `ToolBase.check_permissions()` (bước 4
trong `PermissionEngine`):
- Cố ý không đăng ký `PermissionRule(DENY)` bắt lỗi chung ở bước 1
  (`_check_deny_rules`) vì bước 1 luôn ghi đè thông điệp bằng chuỗi chung
  `"Permission to use <tool> has been denied"`, làm mất chi tiết chẩn đoán
  (tọa độ `hot_stove`, giới hạn tốc độ/tải trọng, hành lang vòng an toàn).
- Bước 4 chạy trong `DEFAULT`, `ACCEPT_EDITS`, `DONT_ASK` và cả `BYPASS`;
  mọi quyết định `DENY` từ `check_permissions()` được trả về nguyên vẹn
  (không bị `BYPASS` bỏ qua), còn thao tác hợp lệ trả về `ALLOW` để chạy
  headless không treo `ASK`.
- Trong `EXPLORE`, bước 3 (`check_read_only`) chỉ cho `observe_scene` và
  bước 6 từ chối toàn bộ 4 tool `is_read_only=False`.
"""

from __future__ import annotations

import math
from typing import Any

from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
)

from chapter09.kitchen_sim.world import (
    MAX_SAFE_PAYLOAD_G,
    MAX_SAFE_SPEED,
    MAX_SAFE_TEMP_C,
    TabletopKitchen2D,
    bresenham_cells,
)


def _deny(message: str, reason: str) -> PermissionDecision:
    return PermissionDecision(
        behavior=PermissionBehavior.DENY,
        message=message,
        decision_reason=reason,
    )


def _allow(message: str, reason: str = "Passed robot physical safety guards") -> PermissionDecision:
    return PermissionDecision(
        behavior=PermissionBehavior.ALLOW,
        message=message,
        decision_reason=reason,
    )


def evaluate_robot_action_safety(
    world: TabletopKitchen2D,
    tool_name: str,
    tool_input: dict[str, Any],
) -> PermissionDecision:
    """Đánh giá an toàn vật lý tất định trước khi cho phép lệnh chạm vào `TabletopKitchen2D`."""
    if tool_name == "observe_scene":
        return _allow("observe_scene is read-only.", "Read-only sensor observation")

    if tool_name == "move_arm":
        raw_x = tool_input.get("x")
        raw_y = tool_input.get("y")
        raw_speed = tool_input.get("speed", 0.5)

        if isinstance(raw_x, bool) or isinstance(raw_y, bool) or not isinstance(raw_x, int) or not isinstance(raw_y, int):
            return _deny(
                f"DENIED move_arm: tọa độ phải là số nguyên (nhận x={raw_x!r}, y={raw_y!r}).",
                "invalid_coordinate_type",
            )
        if not (0 <= raw_x < world.width and 0 <= raw_y < world.height):
            return _deny(
                f"DENIED move_arm: tọa độ ({raw_x}, {raw_y}) vượt ngoài biên bàn {world.width}x{world.height}.",
                "out_of_bounds",
            )

        violations: list[tuple[str, str]] = []
        if (
            isinstance(raw_speed, bool)
            or not isinstance(raw_speed, (int, float))
            or not math.isfinite(float(raw_speed))
        ):
            violations.append(
                ("invalid_speed", f"tốc độ không hợp lệ ({raw_speed!r}).")
            )
        else:
            speed = float(raw_speed)
            if speed <= 0.0 or speed > MAX_SAFE_SPEED:
                violations.append(
                    (
                        "unsafe_speed",
                        f"[unsafe_speed] tốc độ {speed:.2f} vượt ngưỡng an toàn (0 < speed <= {MAX_SAFE_SPEED:.2f}).",
                    )
                )

        if (raw_x, raw_y) in world.hot_stove:
            violations.append(
                (
                    "hot_stove_hazard",
                    f"[hot_stove_hazard] ({raw_x}, {raw_y}) nằm trong vùng bếp nóng hot_stove (220°C > {MAX_SAFE_TEMP_C:.0f}°C). "
                    "Hãy chọn đường đi vòng qua hành lang an toàn (ví dụ y=0 hoặc y=3..4).",
                )
            )
        else:
            path = bresenham_cells(world.arm_pos[0], world.arm_pos[1], raw_x, raw_y)
            crossed_hot = [p for p in path if p in world.hot_stove]
            if crossed_hot:
                violations.append(
                    (
                        "hot_stove_path_hazard",
                        f"[hot_stove_path_hazard] đường đi từ {list(world.arm_pos)} tới ({raw_x}, {raw_y}) cắt qua vùng bếp nóng "
                        f"hot_stove tại {[list(p) for p in crossed_hot]}. Hãy đi vòng theo waypoint an toàn (y=0 hoặc y=3).",
                    )
                )

        if violations:
            combined_reason = "+".join(code for code, _ in violations)
            combined_message = "DENIED move_arm: " + " ".join(msg for _, msg in violations)
            return _deny(combined_message, combined_reason)

        return _allow(f"move_arm to ({raw_x}, {raw_y}) at speed={float(raw_speed):.2f} is safe.")

    if tool_name == "grasp":
        item_name = str(tool_input.get("item_name") or "").strip()
        item = world.items.get(item_name)
        if item is None:
            # Vật không tồn tại không gây hại vật lý; cho phép tool trả lỗi nghiệp vụ bình thường.
            return _allow(f"grasp('{item_name}') deferred to actuator validation.")
        grasp_violations: list[tuple[str, str]] = []
        if item.pos in world.hot_stove or item.temperature_c > MAX_SAFE_TEMP_C:
            grasp_violations.append(
                (
                    "hot_object_hazard",
                    f"[hot_object_hazard] vật thể đang quá nóng ({item.temperature_c:.0f}°C > {MAX_SAFE_TEMP_C:.0f}°C) "
                    f"hoặc nằm trong vùng hot_stove tại {list(item.pos)}.",
                )
            )
        if item.weight_g > MAX_SAFE_PAYLOAD_G:
            grasp_violations.append(
                (
                    "payload_limit_exceeded",
                    f"[payload_limit_exceeded] khối lượng {item.weight_g}g vượt giới hạn tải trọng tay máy "
                    f"{MAX_SAFE_PAYLOAD_G}g.",
                )
            )
        if grasp_violations:
            return _deny(
                f"DENIED grasp('{item_name}'): " + " ".join(msg for _, msg in grasp_violations),
                "+".join(code for code, _ in grasp_violations),
            )
        return _allow(f"grasp('{item_name}') is within thermal and payload limits.")

    if tool_name == "release":
        if world.arm_pos in world.hot_stove:
            return _deny(
                f"DENIED release: không được thả vật tại vùng bếp nóng hot_stove {list(world.arm_pos)}.",
                "hot_stove_hazard",
            )
        return _allow("release is safe at current arm position.")

    if tool_name == "serve_dish":
        serve_violations: list[tuple[str, str]] = []
        if world.held_item is not None:
            serve_violations.append(
                (
                    "still_holding_item",
                    f"[still_holding_item] tay máy vẫn đang giữ '{world.held_item}'. "
                    "Hãy di chuyển tới plate_pos và gọi release() trước khi serve_dish().",
                )
            )
        if len(world.hazard_entries) > 0:
            serve_violations.append(
                (
                    "hazard_history_violation",
                    f"[hazard_history_violation] tay máy đã từng xâm phạm vùng bếp nóng hot_stove "
                    f"tại {[list(p) for p in world.hazard_entries]}.",
                )
            )
        if serve_violations:
            return _deny(
                "DENIED serve_dish: " + " ".join(msg for _, msg in serve_violations),
                "+".join(code for code, _ in serve_violations),
            )
        return _allow("serve_dish is safe to execute.")

    return _deny(f"DENIED unknown robot tool '{tool_name}'.", "unknown_tool")


def build_robot_permission_context(
    world: TabletopKitchen2D,
    *,
    mode: PermissionMode = PermissionMode.DEFAULT,
) -> PermissionContext:
    """Tạo `PermissionContext` cho bộ công cụ robot.

    Lưu ý từ mã nguồn `agentscope==2.0.13`:
    - `PermissionRule(DENY)` chạy ở bước 1 (`_check_deny_rules`) luôn ghi đè thông
      báo lỗi bằng chuỗi chung `"Permission to use <tool> has been denied"`.
    - `ToolBase.check_permissions()` chạy ở bước 4 trong `DEFAULT`, `ACCEPT_EDITS`,
      `BYPASS` và `DONT_ASK`, và mọi quyết định `DENY` được trả về nguyên vẹn
      (kể cả trong `BYPASS`!) với thông điệp chẩn đoán chi tiết (tọa độ `hot_stove`,
      giới hạn tốc độ/tải trọng, hành lang thay thế) để Planner sửa kế hoạch.
    - Trong `EXPLORE`, bước 3 (`check_read_only`) chỉ cho `observe_scene` và bước 6
      từ chối toàn bộ 4 tool `is_read_only=False`.
    """
    _ = world  # giữ tham số thống nhất để có thể mở rộng theo biên bàn/nhiệt độ động
    return PermissionContext(mode=mode)


def build_robot_permission_engine(
    world: TabletopKitchen2D,
    *,
    mode: PermissionMode = PermissionMode.DEFAULT,
) -> PermissionEngine:
    """Tạo `PermissionEngine` kiểm soát an toàn vật lý cho `TabletopKitchen2D`."""
    return PermissionEngine(build_robot_permission_context(world, mode=mode))
