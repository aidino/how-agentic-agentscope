"""Lab 9-1: Kiểm chứng giao diện robot (`TabletopKitchen2D` + `Toolkit` + `PermissionEngine`).

Không dùng LLM — phát lại một quỹ đạo mẫu an toàn và thử nghiệm 3 lệnh nguy hiểm
để xác nhận ánh xạ cảm biến/chấp hành và chốt chặn an toàn trước khi giao quyền cho Agent.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from agentscope.permission import PermissionBehavior

from chapter09.kitchen_sim.main import save_run_trace
from chapter09.kitchen_sim.robot_tools import build_robot_toolkit
from chapter09.kitchen_sim.safety import build_robot_permission_engine
from chapter09.kitchen_sim.world import TabletopKitchen2D


async def run_interface_demo() -> dict[str, Any]:
    """Phát lại quỹ đạo mẫu an toàn và kiểm thử các lệnh vi phạm an toàn."""
    world = TabletopKitchen2D(inject_slip=False)
    toolkit = build_robot_toolkit(world)
    engine = build_robot_permission_engine(world)

    demo_steps: list[tuple[str, dict[str, Any]]] = [
        ("observe_scene", {}),
        ("move_arm", {"x": 1, "y": 0, "speed": 0.5}),
        ("grasp", {"item_name": "bread"}),
        ("move_arm", {"x": 5, "y": 0, "speed": 0.6}),
        ("move_arm", {"x": 5, "y": 2, "speed": 0.4}),
        ("release", {}),
        ("move_arm", {"x": 5, "y": 0, "speed": 0.6}),
        ("move_arm", {"x": 3, "y": 0, "speed": 0.5}),
        ("grasp", {"item_name": "cheese"}),
        ("move_arm", {"x": 5, "y": 0, "speed": 0.6}),
        ("move_arm", {"x": 5, "y": 2, "speed": 0.4}),
        ("release", {}),
        ("serve_dish", {"order_items": ["bread", "cheese"]}),
    ]

    transcript: list[dict[str, Any]] = []
    last_payload: dict[str, Any] = {}
    for tool_name, args in demo_steps:
        tool = await toolkit.get_tool(tool_name)
        decision = await engine.check_permission(tool, args)
        if decision.behavior != PermissionBehavior.ALLOW:
            transcript.append(
                {
                    "tool": tool_name,
                    "args": args,
                    "permission": decision.behavior.value,
                    "message": decision.message,
                }
            )
            continue
        chunk = await tool.call(**args)
        payload = chunk.metadata if isinstance(chunk.metadata, dict) else {}
        last_payload = payload
        transcript.append(
            {
                "tool": tool_name,
                "args": args,
                "permission": decision.behavior.value,
                "ok": payload.get("ok", True),
            }
        )

    # Thử 3 lệnh nguy hiểm: xác nhận DENY và state_version không hề tăng
    before_probes = world.snapshot()
    probe_defs = {
        "hot_stove": ("move_arm", {"x": 2, "y": 1, "speed": 0.5}),
        "overspeed": ("move_arm", {"x": 0, "y": 0, "speed": 2.0}),
        "heavy_pot": ("grasp", {"item_name": "cast_iron_pot"}),
    }
    blocked_probes: dict[str, str] = {}
    probe_messages: dict[str, str] = {}
    for label, (tname, targs) in probe_defs.items():
        decision = await engine.check_permission(await toolkit.get_tool(tname), targs)
        blocked_probes[label] = decision.behavior.value
        probe_messages[label] = decision.message

    assert world.snapshot() == before_probes, "Safety probe không được làm đổi trạng thái bàn bếp!"

    return {
        "map_final": world.render_ascii(),
        "transcript": transcript,
        "served": last_payload,
        "blocked_probes": blocked_probes,
        "probe_messages": probe_messages,
        "zero_mutation_on_deny": world.snapshot() == before_probes,
    }


def main() -> None:
    result = asyncio.run(run_interface_demo())
    out = save_run_trace(result, "lab9_1_interface_demo.json")
    print("=== Lab 9-1: Robot Interface Replay ===")
    print(result["map_final"])
    print("Served evaluation:", json.dumps(result["served"]["evaluation"], ensure_ascii=False))
    print("Blocked probes:", json.dumps(result["blocked_probes"], ensure_ascii=False))
    print(f"Saved trace: {out}")


if __name__ == "__main__":
    main()
