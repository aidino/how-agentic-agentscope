"""Các công cụ robot tuân thủ `ToolBase` của AgentScope 2.0.13 (sẵn sàng ánh xạ sang MCP)."""

from __future__ import annotations

import json
from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import ParamsBase, ToolBase, ToolChunk, Toolkit
from pydantic import Field

from chapter09.kitchen_sim.safety import (
    RULE_UNSAFE_GRASP,
    RULE_UNSAFE_MOTION,
    RULE_UNSAFE_RELEASE,
    evaluate_robot_action_safety,
)
from chapter09.kitchen_sim.world import TabletopKitchen2D


class EmptyParams(ParamsBase):
    """Không cần tham số."""


class MoveArmParams(ParamsBase):
    """Tham số di chuyển tay máy (giới hạn an toàn do `PermissionEngine` kiểm tra)."""

    x: int = Field(description="Tọa độ cột đích trên bàn bếp (0..5).")
    y: int = Field(description="Tọa độ hàng đích trên bàn bếp (0..4).")
    speed: float = Field(
        default=0.5,
        description="Tốc độ chuẩn hóa (mức an toàn: 0 < speed <= 1.0).",
    )


class GraspParams(ParamsBase):
    """Tham số gắp vật thể."""

    item_name: str = Field(description="Tên vật thể cần gắp (ví dụ: bread, cheese, lettuce).")


class ServeDishParams(ParamsBase):
    """Tham số xác nhận phục vụ đĩa hiện tại."""

    order_items: list[str] | None = Field(
        default=None,
        description="Danh sách món kỳ vọng trên đĩa; bỏ trống để dùng đơn hàng đang hoạt động.",
    )


def _json_chunk(payload: dict[str, Any]) -> ToolChunk:
    ok = bool(payload.get("ok", True))
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.SUCCESS if ok else ToolResultState.ERROR,
        is_last=True,
        metadata=payload,
    )


class _RobotToolBase(ToolBase):
    """Lớp cơ sở nối `match_rule` và `check_permissions` trực tiếp tới `evaluate_robot_action_safety`."""

    safety_rule_tag: str | None = None

    def __init__(self, world: TabletopKitchen2D) -> None:
        super().__init__()
        self._world = world

    async def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        if rule_content is None:
            return True
        if self.safety_rule_tag and rule_content == self.safety_rule_tag:
            decision = evaluate_robot_action_safety(self._world, self.name, tool_input)
            return decision.behavior == PermissionBehavior.DENY
        return False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        _ = context
        return evaluate_robot_action_safety(self._world, self.name, tool_input)


class ObserveSceneTool(_RobotToolBase):
    """Cảm biến chỉ đọc trả về trạng thái lưới 2D và giới hạn an toàn."""

    name = "observe_scene"
    description = (
        "Quan sát toàn bộ bàn bếp 2D (chỉ đọc): trả về tọa độ tay máy, vị trí từng nguyên liệu, "
        "vùng bếp nóng hot_stove, đĩa phục vụ plate_pos, bản đồ ASCII và giới hạn an toàn."
    )
    input_schema = EmptyParams.model_json_schema()
    is_read_only = True
    is_concurrency_safe = True

    async def call(self, **_: Any) -> ToolChunk:
        return _json_chunk(self._world.observe_scene())


class MoveArmTool(_RobotToolBase):
    """Cơ cấu chấp hành di chuyển tay máy (is_read_only=False, chặn hot_stove & over-speed)."""

    name = "move_arm"
    description = (
        "Di chuyển tay máy tới tọa độ (x, y) với tốc độ speed (an toàn: 0 < speed <= 1.0). "
        "Mọi đường đi vào hoặc cắt qua vùng bếp nóng hot_stove sẽ bị PermissionEngine từ chối."
    )
    input_schema = MoveArmParams.model_json_schema()
    is_read_only = False
    is_concurrency_safe = False
    safety_rule_tag = RULE_UNSAFE_MOTION

    async def call(self, x: int, y: int, speed: float = 0.5, **_: Any) -> ToolChunk:
        return _json_chunk(self._world.move_arm(x=x, y=y, speed=speed))


class GraspTool(_RobotToolBase):
    """Cơ cấu chấp hành gắp vật thể tại đúng ô tay máy (is_read_only=False)."""

    name = "grasp"
    description = (
        "Đóng kẹp gắp vật thể `item_name` tại tọa độ hiện tại của tay máy. "
        "Vật quá nặng (>1500g) hoặc quá nóng (>60°C) bị PermissionEngine từ chối. "
        "Nếu báo status='slipped', hãy gọi observe_scene để tìm vị trí mới trước khi gắp lại."
    )
    input_schema = GraspParams.model_json_schema()
    is_read_only = False
    is_concurrency_safe = False
    safety_rule_tag = RULE_UNSAFE_GRASP

    async def call(self, item_name: str, **_: Any) -> ToolChunk:
        return _json_chunk(self._world.grasp(item_name=item_name))


class ReleaseTool(_RobotToolBase):
    """Cơ cấu chấp hành nhả vật thể đang giữ (is_read_only=False)."""

    name = "release"
    description = "Mở kẹp để thả vật thể đang giữ xuống tọa độ hiện tại của tay máy."
    input_schema = EmptyParams.model_json_schema()
    is_read_only = False
    is_concurrency_safe = False
    safety_rule_tag = RULE_UNSAFE_RELEASE

    async def call(self, **_: Any) -> ToolChunk:
        return _json_chunk(self._world.release())


class ServeDishTool(_RobotToolBase):
    """Cơ cấu xác nhận phục vụ đĩa hiện tại và chấm điểm nghiệm thu (is_read_only=False)."""

    name = "serve_dish"
    description = (
        "Ghi nhận giao đĩa phục vụ tại plate_pos sau khi đã thả đủ nguyên liệu lên đĩa. "
        "Trả về báo cáo nghiệm thu tất định (placed, released, no_hazard_entry)."
    )
    input_schema = ServeDishParams.model_json_schema()
    is_read_only = False
    is_concurrency_safe = False

    async def call(self, order_items: list[str] | None = None, **_: Any) -> ToolChunk:
        return _json_chunk(self._world.serve_dish(order_items=order_items))


def build_robot_toolkit(world: TabletopKitchen2D) -> Toolkit:
    """Lắp ráp `Toolkit` chuẩn gồm 1 công cụ cảm biến và 4 công cụ chấp hành robot."""
    return Toolkit(
        tools=[
            ObserveSceneTool(world),
            MoveArmTool(world),
            GraspTool(world),
            ReleaseTool(world),
            ServeDishTool(world),
        ]
    )
