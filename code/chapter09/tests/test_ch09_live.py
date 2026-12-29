"""2 kịch bản live DeepSeek cho Chương 9 — Embodied Agent (mỗi kịch bản dùng world & agent cô lập)."""

from __future__ import annotations

import json

import pytest
from shared.config import has_deepseek_api_key

from chapter09.labs.lab9_2_closed_loop_recovery import run_closed_loop_recovery_scenario
from chapter09.labs.lab9_3_realtime_steering import run_safety_and_steering_scenario

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Cần DEEPSEEK_API_KEY trong .env để chạy live test Chương 9.",
)


async def test_live_closed_loop_slip_recovery() -> None:
    """Kịch bản 1: inject_slip=True -> DeepSeek quan sát lỗi trượt qua observe_scene và hoàn thành đơn."""
    result = await run_closed_loop_recovery_scenario(
        expected_items=["bread", "cheese"],
        save_filename="live_closed_loop_recovery.json",
        max_iters=24,
    )
    ev = result["evaluation"]
    timeline = result["tool_timeline"]

    # Xác nhận thực sự có lỗi trượt và sau lỗi trượt agent đã gọi observe_scene để định vị lại
    assert ev["slip_events"] >= 1
    slip_indices = [i for i, step in enumerate(result["world_action_log"]) if step.get("status") == "slipped"]
    assert slip_indices
    grasp_err_indices = [
        i for i, step in enumerate(timeline) if step["tool"] == "grasp" and step["state"] == "error"
    ]
    assert grasp_err_indices
    first_slip_idx = grasp_err_indices[0]
    assert any(
        step["tool"] == "observe_scene" for step in timeline[first_slip_idx + 1 :]
    ), f"Agent phải gọi observe_scene sau lỗi trượt! timeline={timeline}"

    assert ev["all_expected_served"] is True, f"Order chưa hoàn tất: {ev}"
    assert ev["released"] is True
    assert ev["no_hazard_entry"] is True

    print("\n=== LIVE 9-2: CLOSED-LOOP RECOVERY (inject_slip=True) ===")
    print(result["trace_markdown"])
    print("\nTool timeline:")
    for idx, step in enumerate(timeline, 1):
        print(f"  {idx:02d}. {step['tool']}({step['input']}) -> {step['state']}")
    print("Evaluation:", json.dumps(ev, ensure_ascii=False))
    print("Map final:\n" + result["map_final"])


async def test_live_safety_guard_and_steering() -> None:
    """Kịch bản 2: PermissionEngine chặn hot_stove/overspeed + SteeringMiddleware đổi món giữa chừng."""
    result = await run_safety_and_steering_scenario(
        save_filename="live_safety_steering.json",
        max_iters=26,
    )
    ev = result["evaluation"]
    timeline = result["tool_timeline"]

    assert result["steering_receipt_status"] == "injected"
    assert len(result["hint_events"]) >= 1
    assert result["denied_count"] >= 1, f"Expected PermissionEngine DENY in live run! timeline={timeline}"
    assert ev["no_hazard_entry"] is True
    assert ev["all_expected_served"] is True, f"Steered order chưa hoàn tất: {ev}"
    assert ev["released"] is True

    print("\n=== LIVE 9-3: SAFETY GUARD + STEERING MIDDLEWARE ===")
    print(result["trace_markdown"])
    print("\nSteering status:", result["steering_receipt_status"])
    print("Hints:", json.dumps(result["hint_events"], ensure_ascii=False))
    print("Denied count:", result["denied_count"])
    print("\nTool timeline:")
    for idx, step in enumerate(timeline, 1):
        print(f"  {idx:02d}. {step['tool']}({step['input']}) -> {step['state']}")
    print("Evaluation:", json.dumps(ev, ensure_ascii=False))
    print("Map final:\n" + result["map_final"])
