"""Lắp ráp High-level Planner (`Agent` + `SteeringMiddleware` + `PermissionEngine` + `SOPEngine`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncGenerator

from agentscope.agent import Agent, ReActConfig
from agentscope.event import (
    AgentEvent,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.middleware import SteeringMiddleware, SteeringQueue
from agentscope.model import ChatModelBase
from agentscope.permission import PermissionMode
from agentscope.sop import SOP, SOPEngine, SOPStepBase, SOPStepRunState
from agentscope.state import AgentState
from agentscope.message import Msg, TextBlock

from shared.config import create_deepseek_model

from chapter09.kitchen_sim.robot_tools import build_robot_toolkit
from chapter09.kitchen_sim.safety import build_robot_permission_context
from chapter09.kitchen_sim.world import TabletopKitchen2D

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

ROBOT_SYSTEM_PROMPT = """Bạn là bộ lập kế hoạch bậc cao (System 2 Planner) điều khiển cánh tay robot 2D trong bếp bàn `TabletopKitchen2D`.

Quy tắc vận hành bắt buộc:
1. Luôn gọi `observe_scene` trước khi bắt đầu hành động để nắm sơ đồ bàn bếp, vị trí tay máy, nguyên liệu, đĩa phục vụ `plate_pos` và vùng nguy hiểm `hot_stove`.
2. Đảm bảo vòng kín (Perceive → Plan → Act → Verify → Recover): nếu `grasp` trả về `status="slipped"`, BẮT BUỘC gọi `observe_scene` để xác định tọa độ mới của vật rồi mới di chuyển và gắp lại.
3. Tôn trọng tuyệt đối mọi từ chối (`DENIED`) từ `PermissionEngine`: không lặp lại tọa độ `hot_stove`, không vượt tốc độ an toàn (`speed <= 1.0`), không gắp vật quá nặng hoặc quá nóng. Hãy đi vòng qua hành lang an toàn (như `y=0` hoặc `y=3..4`).
4. Nếu xuất hiện chỉ dẫn chuyển hướng `[steering]` mới giữa chừng (ví dụ khách đổi món), ưu tiên áp dụng ngay yêu cầu mới nhất trước khi gọi `serve_dish`.
5. Khi đã thả đủ đúng các món trên `plate_pos` và tay máy không còn giữ vật nào, hãy gọi `serve_dish(order_items=[...])` để nghiệm thu rồi tóm tắt ngắn gọn kết quả bằng tiếng Việt.
"""


def build_kitchen_agent(
    world: TabletopKitchen2D,
    *,
    model: ChatModelBase | None = None,
    steering_queue: SteeringQueue | None = None,
    permission_mode: PermissionMode = PermissionMode.DEFAULT,
    max_iters: int = 24,
    name: str = "KitchenRobotPlanner",
    temperature: float | None = 0.2,
) -> tuple[Agent, SteeringQueue]:
    """Khởi tạo AgentScope `Agent` kèm `PermissionEngine` an toàn vật lý và `SteeringMiddleware`."""
    resolved_model = model or create_deepseek_model(temperature=temperature)
    queue = steering_queue or SteeringQueue()
    toolkit = build_robot_toolkit(world)
    state = AgentState(
        permission_context=build_robot_permission_context(world, mode=permission_mode),
    )
    agent = Agent(
        name=name,
        system_prompt=ROBOT_SYSTEM_PROMPT,
        model=resolved_model,
        toolkit=toolkit,
        middlewares=[SteeringMiddleware(queue, hint_source="steering")],
        state=state,
        react_config=ReActConfig(max_iters=max_iters),
    )
    return agent, queue


def save_run_trace(
    payload: dict[str, Any],
    filename: str,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Lưu trace thực nghiệm JSON dưới `code/chapter09/outputs/` (tự động tạo thư mục)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


class KitchenVerifyStep(SOPStepBase):
    """Mốc nghiệm thu tất định của `SOPEngine` tách bạch hoàn toàn khỏi chính sách robot."""

    def __init__(
        self,
        world: TabletopKitchen2D,
        expected_items: list[str],
        *,
        max_attempts: int = 1,
    ) -> None:
        super().__init__(
            subject="Nghiệm thu đĩa phục vụ",
            description=(
                f"Xác nhận bàn bếp đặt đúng các món {expected_items} trên đĩa, "
                "kẹp đã nhả hoàn toàn và không xâm phạm vùng hot_stove."
            ),
            max_attempts=max_attempts,
        )
        self._world = world
        self._expected_items = list(expected_items)

    async def reply_stream(
        self,
        inputs: (
            Msg
            | list[Msg]
            | UserConfirmResultEvent
            | UserInterruptEvent
            | ExternalExecutionResultEvent
            | None
        ),
        state: SOPStepRunState,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        _ = inputs
        ev = self._world.evaluate_order(expected_items=self._expected_items)
        passed = bool(
            ev["all_expected_served"]
            and ev["released"]
            and ev["no_hazard_entry"]
            and len(self._world.served_dishes) > 0
        )
        summary = json.dumps(ev, ensure_ascii=False)
        if passed:
            state.submission = [TextBlock(text=summary)]
            self.record(state, True, "Đơn hàng đạt đủ 3 tiêu chí: vị trí, nhả kẹp, an toàn nhiệt.", "KitchenEvaluator")
            yield Msg(name="KitchenEvaluator", role="assistant", content=[TextBlock(text=f"PASS: {summary}")])
        else:
            self.record(state, False, f"Chưa đạt nghiệm thu: {summary}", "KitchenEvaluator")
            yield Msg(name="KitchenEvaluator", role="assistant", content=[TextBlock(text=f"FAIL: {summary}")])


def build_kitchen_sop(
    world: TabletopKitchen2D,
    expected_items: list[str],
) -> SOPEngine:
    """Tạo `SOPEngine` nghiệm thu độc lập trạng thái `TabletopKitchen2D`."""
    sop = SOP(
        name="kitchen_order_acceptance",
        description="Quy trình kiểm tra nghiệm thu đơn hàng bếp bàn 2D.",
        steps=[KitchenVerifyStep(world, expected_items)],
    )
    return SOPEngine(sop=sop)
