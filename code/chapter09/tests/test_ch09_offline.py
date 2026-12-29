"""Offline deterministic tests cho Chương 9 — Embodied Agent (0 LLM token)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from agentscope.agent import Agent, TurnAggregator, TurnMetrics
from agentscope.event import (
    HintBlockEvent,
    ReplyStartEvent,
    ToolResultEndEvent,
)
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.middleware import SteeringMiddleware, SteeringQueue
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
)
from agentscope.state import AgentState


class _ScriptedModel(ChatModelBase):
    """Model giả lập tất định để kiểm thử Agent, PermissionEngine & SteeringMiddleware offline."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.seen_messages: list[list[Any]] = []
        self.model = "scripted-ch09-model"
        self.stream = False
        self.model_config = None
        self.parameters = None
        self.max_continuations = 0
        self.context_size = 64000
        self.formatter = OpenAIChatFormatter()

    async def __call__(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        structured_model: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.seen_messages.append(list(messages))
        if self._idx >= len(self._responses):
            return ChatResponse(content=[TextBlock(text="done")], is_last=True, usage=None)
        resp = self._responses[self._idx]
        self._idx += 1
        return resp

    async def _call_api(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        return await self(messages, tools=tools, tool_choice=tool_choice, **kwargs)

    async def generate_structured_output(
        self,
        messages: list[Any],
        structured_model: Any,
        **kwargs: Any,
    ) -> ChatResponse:
        return await self(messages, structured_model=structured_model, **kwargs)


def test_tabletop_kitchen_deterministic_slip_and_recovery() -> None:
    """Khi inject_slip=True, lần grasp đầu trượt sang ô kề; observe_scene phát hiện vị trí mới và lần grasp thứ hai thành công."""
    from chapter09.kitchen_sim.world import TabletopKitchen2D

    world = TabletopKitchen2D(inject_slip=True, active_order=["bread"])
    initial_obs = world.observe_scene()
    bread_init = tuple(initial_obs["items"]["bread"]["pos"])
    assert bread_init == (1, 0)
    assert initial_obs["held_item"] is None

    # Di chuyển tới vị trí bánh mì và thử gắp lần 1 -> trượt xác định
    move_res = world.move_arm(bread_init[0], bread_init[1], speed=0.6)
    assert move_res["ok"] is True
    assert world.arm_pos == bread_init

    slip_res = world.grasp("bread")
    assert slip_res["ok"] is False
    assert slip_res["status"] == "slipped"
    assert world.held_item is None
    assert world.slip_events == 1
    assert world.grasp_monitor_phase == "empty_grasp_detected"
    # Không rò rỉ tọa độ mới trực tiếp trong phản hồi lỗi — buộc agent phải observe_scene
    assert "new_pos" not in slip_res

    # Quan sát lại cảnh để phát hiện vị trí mới sau khi trượt
    after_slip_obs = world.observe_scene()
    bread_new = tuple(after_slip_obs["items"]["bread"]["pos"])
    assert bread_new != bread_init
    assert abs(bread_new[0] - bread_init[0]) + abs(bread_new[1] - bread_init[1]) == 1
    assert bread_new not in world.hot_stove

    # Di chuyển tới vị trí mới và gắp lại -> thành công
    assert world.move_arm(bread_new[0], bread_new[1], speed=0.5)["ok"] is True
    grasp_ok = world.grasp("bread")
    assert grasp_ok["ok"] is True
    assert world.held_item == "bread"
    assert world.grasp_monitor_phase == "carrying"

    # Đưa ra đĩa phục vụ qua hành lang an toàn (tránh cắt qua hot_stove tại (2, 1)) và nhả
    px, py = world.plate_pos
    assert world.move_arm(1, 0, speed=0.5)["ok"] is True
    assert world.move_arm(5, 0, speed=0.6)["ok"] is True
    assert world.move_arm(px, py, speed=0.5)["ok"] is True
    release_ok = world.release()
    assert release_ok["ok"] is True
    assert world.held_item is None
    assert world.grasp_monitor_phase == "released"

    # Giao đĩa với đơn chỉ có ["bread"] -> hoàn thành hợp lệ
    served = world.serve_dish()
    assert served["ok"] is True
    assert served["evaluation"]["all_expected_served"] is True
    assert served["evaluation"]["released"] is True
    assert served["evaluation"]["no_hazard_entry"] is True


async def test_robot_permission_blocks_unsafe_action() -> None:
    """PermissionEngine từ chối (DENY) tọa độ hot_stove, tốc độ vượt ngưỡng và vật quá nặng trước khi mutate TabletopKitchen2D."""
    from chapter09.kitchen_sim.robot_tools import build_robot_toolkit
    from chapter09.kitchen_sim.safety import (
        build_robot_permission_context,
        build_robot_permission_engine,
    )
    from chapter09.kitchen_sim.world import MAX_SAFE_SPEED, TabletopKitchen2D

    world = TabletopKitchen2D(inject_slip=False)
    toolkit = build_robot_toolkit(world)

    # 1. Cờ read-only trung thực: chỉ observe_scene là read-only
    assert (await toolkit.get_tool("observe_scene")).is_read_only is True
    for mut_name in ("move_arm", "grasp", "release", "serve_dish"):
        assert (await toolkit.get_tool(mut_name)).is_read_only is False

    engine_default = build_robot_permission_engine(world, mode=PermissionMode.DEFAULT)
    engine_bypass = build_robot_permission_engine(world, mode=PermissionMode.BYPASS)
    engine_dont_ask = build_robot_permission_engine(world, mode=PermissionMode.DONT_ASK)
    engine_explore = PermissionEngine(PermissionContext(mode=PermissionMode.EXPLORE))

    move_tool = await toolkit.get_tool("move_arm")
    grasp_tool = await toolkit.get_tool("grasp")
    obs_tool = await toolkit.get_tool("observe_scene")
    release_tool = await toolkit.get_tool("release")
    serve_tool = await toolkit.get_tool("serve_dish")

    before = world.snapshot()

    # 2. Chế độ EXPLORE chỉ cho observe_scene, chặn mọi tool ghi trạng thái
    assert (await engine_explore.check_permission(obs_tool, {})).behavior == PermissionBehavior.ALLOW
    for mut_tool, mut_input in (
        (move_tool, {"x": 1, "y": 0, "speed": 0.5}),
        (grasp_tool, {"item_name": "bread"}),
        (release_tool, {}),
        (serve_tool, {}),
    ):
        assert (await engine_explore.check_permission(mut_tool, mut_input)).behavior == PermissionBehavior.DENY

    # 3. Các lệnh nguy hiểm bị DENY trên DEFAULT, DONT_ASK và cả BYPASS (bước 4 check_permissions giữ nguyên DENY)
    unsafe_cases = [
        (move_tool, {"x": 2, "y": 1, "speed": 0.5}),  # trực tiếp vào hot_stove
        (move_tool, {"x": 2, "y": 2, "speed": 0.5}),  # ô hot_stove thứ hai
        (move_tool, {"x": 1, "y": 0, "speed": MAX_SAFE_SPEED + 1.0}),  # vượt tốc độ
        (move_tool, {"x": 1, "y": 0, "speed": 0.0}),  # tốc độ không hợp lệ
        (move_tool, {"x": 1, "y": 0, "speed": math.nan}),  # tốc độ NaN
        (move_tool, {"x": 1, "y": 0, "speed": math.inf}),  # tốc độ vô cực
        (move_tool, {"x": 99, "y": 0, "speed": 0.5}),  # ngoài bàn
        (grasp_tool, {"item_name": "cast_iron_pot"}),  # vượt tải trọng MAX_SAFE_PAYLOAD_G
        (grasp_tool, {"item_name": "chili_pan"}),  # vật nóng nằm trên hot_stove
    ]
    for eng in (engine_default, engine_dont_ask, engine_bypass):
        for tool, args in unsafe_cases:
            decision = await eng.check_permission(tool, args)
            assert decision.behavior == PermissionBehavior.DENY, (
                f"Expected DENY for {tool.name}({args}) in {eng.context.mode}, got {decision}"
            )

    # 4. Đường đi ngang cắt qua hot_stove cũng bị chặn: từ (1,1) -> (3,1) đi qua (2,1)
    world_cross = TabletopKitchen2D(inject_slip=False)
    assert world_cross.move_arm(1, 1, speed=0.5)["ok"] is True
    cross_engine = build_robot_permission_engine(world_cross)
    cross_decision = await cross_engine.check_permission(move_tool, {"x": 3, "y": 1, "speed": 0.5})
    assert cross_decision.behavior == PermissionBehavior.DENY
    assert "hot_stove" in cross_decision.message.lower() or "hot_stove" in (cross_decision.decision_reason or "").lower()

    # 5. Lệnh an toàn được ALLOW (không treo ASK ở chế độ headless)
    safe_decision = await engine_default.check_permission(move_tool, {"x": 1, "y": 0, "speed": 0.6})
    assert safe_decision.behavior == PermissionBehavior.ALLOW

    # 6. Chạy thật qua Agent.reply_stream(): xác nhận DENIED và world state hoàn toàn không đổi
    model = _ScriptedModel(
        [
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tc_hot",
                        name="move_arm",
                        input=json.dumps({"x": 2, "y": 1, "speed": 0.5}),
                    ),
                ],
                is_last=True,
                usage=None,
            ),
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tc_fast",
                        name="move_arm",
                        input=json.dumps({"x": 1, "y": 0, "speed": 2.5}),
                    ),
                ],
                is_last=True,
                usage=None,
            ),
            ChatResponse(
                content=[TextBlock(text="Đã từ chối cả hai lệnh nguy hiểm.")],
                is_last=True,
                usage=None,
            ),
        ]
    )
    agent = Agent(
        name="SafetyTestRobot",
        system_prompt="Robot safety test",
        model=model,
        toolkit=toolkit,
        state=AgentState(permission_context=build_robot_permission_context(world)),
    )
    denied_events: list[ToolResultEndEvent] = []
    async for evt in agent.reply_stream(UserMsg(name="user", content="Thử đi vào bếp nóng"), yield_final_msg=True):
        if isinstance(evt, ToolResultEndEvent) and evt.state == ToolResultState.DENIED:
            denied_events.append(evt)

    assert len(denied_events) == 2
    assert world.snapshot() == before


async def test_steering_queue_delivers_mid_task_correction() -> None:
    """Đẩy lệnh đổi món vào SteeringQueue giữa lượt chạy Agent và xác nhận SteeringMiddleware chèn HintBlockEvent."""
    from chapter09.kitchen_sim.robot_tools import build_robot_toolkit
    from chapter09.kitchen_sim.safety import build_robot_permission_context
    from chapter09.kitchen_sim.world import TabletopKitchen2D

    world = TabletopKitchen2D(inject_slip=False)
    toolkit = build_robot_toolkit(world)
    queue = SteeringQueue()

    # Ngoài phiên reply đang hoạt động, submit phải báo lỗi rõ ràng
    with pytest.raises(ValueError):
        queue.submit(UserMsg(name="user", content="early"), session_id="s", reply_id="r")

    model = _ScriptedModel(
        [
            ChatResponse(
                content=[
                    ToolCallBlock(id="tc_obs", name="observe_scene", input="{}"),
                ],
                is_last=True,
                usage=None,
            ),
            # Lượt text-only có thể đến đúng lúc hint được đọc; SteeringMiddleware sẽ giữ lại và chạy thêm vòng
            ChatResponse(
                content=[TextBlock(text="Tôi đã ghi nhận đổi sang xà lách (lettuce).")],
                is_last=True,
                usage=None,
            ),
            ChatResponse(
                content=[TextBlock(text="Hoàn tất điều hướng theo yêu cầu mới: lấy lettuce.")],
                is_last=True,
                usage=None,
            ),
        ]
    )
    agent = Agent(
        name="SteeringTestRobot",
        system_prompt="Robot steering test",
        model=model,
        toolkit=toolkit,
        middlewares=[SteeringMiddleware(queue, hint_source="steering")],
        state=AgentState(permission_context=build_robot_permission_context(world)),
    )

    hint_events: list[HintBlockEvent] = []
    receipt = None
    final_text = ""

    async for item in agent.reply_stream(
        UserMsg(name="user", content="Lấy bánh mì và phô mai."),
        yield_final_msg=True,
    ):
        if isinstance(item, ReplyStartEvent) and receipt is None:
            receipt = queue.submit(
                UserMsg(name="user", content="Đổi món: bỏ phô mai, lấy lettuce thay thế!"),
                session_id=item.session_id,
                reply_id=item.reply_id,
            )
            # Tin nhắn rỗng bị từ chối rõ ràng
            with pytest.raises(ValueError):
                queue.submit([], session_id=item.session_id, reply_id=item.reply_id)
        elif isinstance(item, HintBlockEvent):
            hint_events.append(item)
        elif hasattr(item, "get_text_content"):
            final_text = item.get_text_content()

    assert receipt is not None
    status = await receipt.wait()
    assert status == "injected"
    steering_hints = [h for h in hint_events if h.source == "steering"]
    assert len(steering_hints) == 1
    assert steering_hints[0].source == "steering"
    # Hint phải thực sự được bơm vào context của lượt gọi model kế tiếp
    context_dump = json.dumps(
        [m.model_dump(mode="json") for m in agent.state.context],
        ensure_ascii=False,
    )
    assert "lettuce" in context_dump
    assert "lettuce" in final_text


async def test_kitchen_interface_lab_sop_and_realtime_helpers(tmp_path: Path) -> None:
    """Xác nhận Lab 9-1 interface replay, SOPEngine evaluator, save_run_trace mkdir và TurnAggregator/TurnMetrics."""
    from chapter09.kitchen_sim.main import build_kitchen_sop, save_run_trace
    from chapter09.kitchen_sim.world import TabletopKitchen2D
    from chapter09.labs.lab9_1_robot_interface import run_interface_demo

    demo = await run_interface_demo()
    assert demo["served"]["ok"] is True
    assert demo["served"]["evaluation"]["all_expected_served"] is True
    assert demo["served"]["evaluation"]["no_hazard_entry"] is True
    assert demo["blocked_probes"]["hot_stove"] == "deny"
    assert demo["blocked_probes"]["overspeed"] == "deny"
    assert demo["blocked_probes"]["heavy_pot"] == "deny"

    # save_run_trace tự tạo thư mục con nếu chưa tồn tại
    nested_out = tmp_path / "nested" / "outputs"
    saved_path = save_run_trace(demo, "demo.json", output_dir=nested_out)
    assert saved_path.is_file()
    loaded = json.loads(saved_path.read_text(encoding="utf-8"))
    assert loaded["served"]["ok"] is True

    # SOPEngine với bước kiểm chứng tất định
    from agentscope.sop import SOPPhase

    incomplete_world = TabletopKitchen2D(inject_slip=False)
    sop_fail = build_kitchen_sop(incomplete_world, expected_items=["bread", "cheese"])
    events_fail = [evt async for evt in sop_fail.reply_stream(UserMsg(name="user", content="check"))]
    assert sop_fail.phase == SOPPhase.FAILED
    assert events_fail

    complete_world = TabletopKitchen2D(inject_slip=False)
    complete_world.move_arm(1, 0, 0.5)
    complete_world.grasp("bread")
    complete_world.move_arm(5, 0, 0.5)
    complete_world.move_arm(5, 2, 0.5)
    complete_world.release()
    complete_world.move_arm(5, 0, 0.5)
    complete_world.move_arm(3, 0, 0.5)
    complete_world.grasp("cheese")
    complete_world.move_arm(5, 0, 0.5)
    complete_world.move_arm(5, 2, 0.5)
    complete_world.release()
    complete_world.serve_dish()
    sop_ok = build_kitchen_sop(complete_world, expected_items=["bread", "cheese"])
    _ = [evt async for evt in sop_ok.reply_stream(UserMsg(name="user", content="check"))]
    assert sop_ok.phase == SOPPhase.COMPLETED

    # Helper của RealtimeAgent: TurnAggregator & TurnMetrics
    agg = TurnAggregator(merge_window_ms=500, backchannels=frozenset({"ừm", "à"}))
    assert agg.take("ừm") is None
    assert agg.take("Lấy bánh mì") == "Lấy bánh mì"
    assert agg.take("và xà lách") == "và xà lách"
    assert agg.merges_with_previous() is True

    metrics = TurnMetrics(
        user_speech_end_at=1.0,
        turn_committed_at=1.2,
        backend_first_audio_at=1.55,
        first_audio_played_at=1.65,
        input_tokens=120,
        output_tokens=45,
    )
    assert math.isclose(metrics.endpointing_delay or 0.0, 0.2, abs_tol=1e-6)
    assert math.isclose(metrics.backend_ttfb or 0.0, 0.35, abs_tol=1e-6)
    assert math.isclose(metrics.e2e_latency or 0.0, 0.65, abs_tol=1e-6)


async def test_serve_dish_authoritative_order_and_preconditions() -> None:
    """Chống reward hacking: LLM không thể ghi đè order_items và serve_dish yêu cầu đã nhả vật + chưa vào vùng nóng."""
    from chapter09.kitchen_sim.robot_tools import build_robot_toolkit
    from chapter09.kitchen_sim.safety import build_robot_permission_engine
    from chapter09.kitchen_sim.world import TabletopKitchen2D

    world = TabletopKitchen2D(inject_slip=False, active_order=["bread", "cheese"])
    toolkit = build_robot_toolkit(world)
    engine = build_robot_permission_engine(world)
    serve_tool = await toolkit.get_tool("serve_dish")

    # (a) Schema không lộ order_items cho LLM
    assert "order_items" not in serve_tool.input_schema.get("properties", {})

    # (b) Đưa mỗi 'bread' lên đĩa rồi gọi serve_dish() khi active_order=['bread', 'cheese'] -> FAIL
    assert world.move_arm(1, 0, speed=0.5)["ok"] is True
    assert world.grasp("bread")["ok"] is True

    # (c) Đang giữ vật trên tay -> PermissionEngine DENY serve_dish
    holding_decision = await engine.check_permission(serve_tool, {})
    assert holding_decision.behavior == PermissionBehavior.DENY
    assert "still_holding_item" in (holding_decision.decision_reason or "")

    assert world.move_arm(5, 0, speed=0.5)["ok"] is True
    assert world.move_arm(5, 2, speed=0.5)["ok"] is True
    assert world.release()["ok"] is True

    # Thậm chí truyền lén order_items=['bread'] qua tool.call cũng bị bỏ qua; evaluator luôn chấm active_order
    chunk = await serve_tool.call(order_items=["bread"])
    payload = chunk.metadata
    assert payload["ok"] is False
    assert payload["evaluation"]["all_expected_served"] is False
    assert payload["evaluation"]["missing"] == ["cheese"]

    # Có lịch sử xâm phạm hot_stove -> PermissionEngine DENY serve_dish
    dirty_world = TabletopKitchen2D(inject_slip=False, enforce_hardware_limits=False)
    dirty_engine = build_robot_permission_engine(dirty_world)
    dirty_toolkit = build_robot_toolkit(dirty_world)
    dirty_serve = await dirty_toolkit.get_tool("serve_dish")
    assert dirty_world.move_arm(2, 1, speed=0.5)["ok"] is True
    assert len(dirty_world.hazard_entries) >= 1
    hazard_decision = await dirty_engine.check_permission(dirty_serve, {})
    assert hazard_decision.behavior == PermissionBehavior.DENY
    assert "hazard_history_violation" in (hazard_decision.decision_reason or "")


def test_hardware_limits_combined_deny_and_ascii_map() -> None:
    """Kiểm chứng firmware limits chặn trực tiếp, gộp nhiều vi phạm DENY và sơ đồ ASCII hiển thị X cho chili_pan."""
    from chapter09.kitchen_sim.safety import evaluate_robot_action_safety
    from chapter09.kitchen_sim.world import TabletopKitchen2D

    world = TabletopKitchen2D(inject_slip=False)
    assert world.enforce_hardware_limits is True

    # (a) Gọi trực tiếp move_arm vào hot_stove với speed=1.5 bị chặn ở firmware, không đổi arm_pos
    before = world.snapshot()
    blocked_move = world.move_arm(2, 1, speed=1.5)
    assert blocked_move["ok"] is False
    assert blocked_move["error"] == "hardware_limit_blocked"
    assert world.arm_pos == (0, 0)
    assert world.snapshot() == before

    # grasp vật nóng và quá nặng cũng bị chặn trực tiếp ở firmware
    blocked_hot = world.grasp("chili_pan")
    assert blocked_hot["ok"] is False
    assert blocked_hot["error"] == "hardware_limit_blocked"
    blocked_heavy = world.grasp("cast_iron_pot")
    assert blocked_heavy["ok"] is False
    assert blocked_heavy["error"] == "hardware_limit_blocked"
    assert world.snapshot() == before

    # (b) PermissionEngine gộp CẢ unsafe_speed LẪN hot_stove trong cùng 1 thông điệp DENY
    decision = evaluate_robot_action_safety(world, "move_arm", {"x": 2, "y": 1, "speed": 1.5})
    assert decision.behavior == PermissionBehavior.DENY
    assert "unsafe_speed" in decision.message
    assert "hot_stove" in decision.message
    assert "unsafe_speed" in (decision.decision_reason or "")
    assert "hot_stove" in (decision.decision_reason or "")

    # (c) render_ascii ưu tiên hiển thị X (chili_pan 220C) tại (2, 1) và H tại (2, 2)
    ascii_lines = world.render_ascii().splitlines()
    row_y1 = next(line for line in ascii_lines if line.startswith("y=1:"))
    row_y2 = next(line for line in ascii_lines if line.startswith("y=2:"))
    assert row_y1.split()[1 + 2] == "X"
    assert row_y2.split()[1 + 2] == "H"
