"""Môi trường xác định `MiniTownEnv` và bộ công cụ AgentScope cho Thị trấn Đèn Lồng.

Mọi phương án nộp qua `submit_plan` đều đi qua bộ nghiệm thu độc lập của môi trường
(ứng viên / `SKILL.md` / checker code do LLM sinh KHÔNG thể sửa quy tắc chấm điểm này).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
)
from agentscope.tool import FunctionTool, ToolBase, ToolChunk

from .scenarios import TownScenario, get_scenario

_REQUIRED_PLAN_KEYS: tuple[str, ...] = ("lanterns", "chairs", "speakers", "volume")


def _compute_plan_hash(plan: dict[str, Any]) -> str:
    canonical = json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _validate_plan_against_scenario(
    params: dict[str, Any],
    scenario: TownScenario,
) -> dict[str, Any]:
    """Bộ kiểm tra độc lập cho một phương án bố trí thiết bị.

    Tuyệt đối KHÔNG tự mặc định trường thiếu về `0` (bắt buộc đủ 4 trường nguyên không âm).
    """
    errors: list[str] = []
    if not isinstance(params, dict):
        return {
            "ok": False,
            "errors": ["Phương án phải là một object/dict chứa lanterns, chairs, speakers, volume."],
            "total_power_w": None,
            "power_limit_w": scenario.power_limit_w,
            "satisfied_checks": 0,
            "total_checks": 8,
            "plan_hash": _compute_plan_hash({"raw": str(params)}),
        }

    parsed: dict[str, int] = {}
    for key in _REQUIRED_PLAN_KEYS:
        if key not in params or params[key] is None:
            errors.append(f"Thiếu trường bắt buộc: '{key}' (không được mặc định là 0).")
            continue
        val = params[key]
        if isinstance(val, bool) or not isinstance(val, int):
            errors.append(f"Trường '{key}' phải là số nguyên, nhận: {val!r}.")
            continue
        if val < 0:
            errors.append(f"Trường '{key}' không được âm, nhận: {val}.")
            continue
        parsed[key] = val

    plan_hash = _compute_plan_hash(params)
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "total_power_w": None,
            "power_limit_w": scenario.power_limit_w,
            "satisfied_checks": 0,
            "total_checks": 8,
            "plan_hash": plan_hash,
        }

    lanterns = parsed["lanterns"]
    chairs = parsed["chairs"]
    speakers = parsed["speakers"]
    volume = parsed["volume"]

    unit = scenario.unit_power_w
    overhead = scenario.overhead_w if lanterns > 0 else 0
    total_power_w = lanterns * unit["lantern"] + speakers * unit["speaker"] + chairs * unit["chair"] + overhead

    checks = [
        (lanterns <= scenario.inventory["lantern"], f"Vượt kho đèn lồng: {lanterns} > {scenario.inventory['lantern']}."),
        (chairs <= scenario.inventory["chair"], f"Vượt kho ghế ngồi: {chairs} > {scenario.inventory['chair']}."),
        (speakers <= scenario.inventory["speaker"], f"Vượt kho loa: {speakers} > {scenario.inventory['speaker']}."),
        (lanterns >= scenario.min_lanterns, f"Thiếu đèn lồng: {lanterns} < tối thiểu {scenario.min_lanterns}."),
        (chairs >= scenario.min_chairs, f"Thiếu ghế ngồi: {chairs} < tối thiểu {scenario.min_chairs}."),
        (
            scenario.min_speakers <= speakers <= scenario.max_speakers,
            f"Số loa không hợp lệ: {speakers} (yêu cầu {scenario.min_speakers}..{scenario.max_speakers}).",
        ),
        (volume <= scenario.max_volume, f"Âm lượng vượt giới hạn địa điểm: {volume} > {scenario.max_volume}."),
        (
            total_power_w <= scenario.power_limit_w,
            (
                f"Tổng công suất vượt trần: {total_power_w}W > {scenario.power_limit_w}W "
                f"(đèn {lanterns}x{unit['lantern']}W + loa {speakers}x{unit['speaker']}W"
                + (f" + biến áp {overhead}W" if overhead else "")
                + ")."
            ),
        ),
    ]

    satisfied = 0
    for ok_flag, msg in checks:
        if ok_flag:
            satisfied += 1
        else:
            errors.append(msg)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "plan": parsed,
        "total_power_w": total_power_w,
        "power_limit_w": scenario.power_limit_w,
        "overhead_w": overhead,
        "satisfied_checks": satisfied,
        "total_checks": len(checks),
        "plan_hash": plan_hash,
    }


class MiniTownEnv:
    """Môi trường tương tác text/CLI nhẹ *Thị trấn Đèn Lồng (Mini Town)*.

    Hợp đồng phương thức:
    - `reset(scenario_id) -> dict`
    - `step(action: str, params: dict) -> dict`
    - `evaluate() -> tuple[bool, float, str]`
    """

    def __init__(self) -> None:
        self._scenario: TownScenario | None = None
        self.inspected_venue = False
        self.inspected_inventory = False
        self.previews: list[dict[str, Any]] = []
        self.submissions: list[dict[str, Any]] = []
        self.invalid_actions = 0
        self.history: list[dict[str, Any]] = []

    @property
    def scenario(self) -> TownScenario:
        if self._scenario is None:
            raise RuntimeError("Môi trường chưa được reset(). Hãy gọi env.reset(scenario_id) trước.")
        return self._scenario

    def reset(self, scenario_id: str) -> dict[str, Any]:
        """Đưa môi trường về trạng thái sạch ban đầu của một kịch bản."""
        sc = get_scenario(scenario_id)
        self._scenario = sc
        self.inspected_venue = False
        self.inspected_inventory = False
        self.previews = []
        self.submissions = []
        self.invalid_actions = 0
        self.history = []
        return {
            "ok": True,
            "scenario_id": sc.scenario_id,
            "title": sc.title,
            "venue_id": sc.venue_id,
            "venue_name": sc.venue_name,
            "brief": sc.brief,
            "guests": sc.guests,
            "available_actions": [
                "inspect_venue",
                "inspect_inventory",
                "preview_plan",
                "submit_plan",
            ],
        }

    def step(self, action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Thực thi một hành động lên môi trường và trả phản hồi có cấu trúc đầy đủ."""
        sc = self.scenario
        payload = params if params is not None else {}
        act = (action or "").strip()

        if act == "inspect_venue":
            self.inspected_venue = True
            res: dict[str, Any] = {
                "ok": True,
                "action": act,
                "venue_id": sc.venue_id,
                "venue_name": sc.venue_name,
                "mode": sc.mode,
                "guests": sc.guests,
                "power_limit_w": sc.power_limit_w,
                "overhead_w": sc.overhead_w,
                "max_volume": sc.max_volume,
                "min_lanterns": sc.min_lanterns,
                "min_chairs": sc.min_chairs,
                "min_speakers": sc.min_speakers,
                "max_speakers": sc.max_speakers,
                "unit_power_w": dict(sc.unit_power_w),
                "policy_note": sc.policy_note,
            }
        elif act == "inspect_inventory":
            self.inspected_inventory = True
            res = {
                "ok": True,
                "action": act,
                "venue_id": sc.venue_id,
                "inventory": dict(sc.inventory),
                "unit_power_w": dict(sc.unit_power_w),
            }
        elif act == "preview_plan":
            check = _validate_plan_against_scenario(payload, sc)
            res = {"action": act, **check}
            self.previews.append(res)
        elif act == "submit_plan":
            check = _validate_plan_against_scenario(payload, sc)
            res = {
                "action": act,
                "submission_index": len(self.submissions) + 1,
                "inspected_venue_before_submit": self.inspected_venue,
                "inspected_inventory_before_submit": self.inspected_inventory,
                **check,
            }
            self.submissions.append(res)
        else:
            self.invalid_actions += 1
            res = {
                "ok": False,
                "action": act,
                "error": (
                    f"Hành động không hợp lệ: '{act}'. "
                    "Chỉ hỗ trợ: inspect_venue, inspect_inventory, preview_plan, submit_plan."
                ),
            }

        self.history.append({"action": act, "params": payload, "result": res})
        return res

    def evaluate(self) -> tuple[bool, float, str]:
        """Chấm điểm xác định `[0.0, 1.0]` dựa trên lần `submit_plan` cuối cùng."""
        if not self.submissions:
            return False, 0.0, "Chưa nộp phương án (submit_plan)."

        final = self.submissions[-1]
        if not final["ok"]:
            ratio = final["satisfied_checks"] / max(1, final["total_checks"])
            score = round(min(0.65, ratio * 0.65), 4)
            errs = "; ".join(final["errors"])
            return False, score, f"Phương án cuối bị từ chối ({final['satisfied_checks']}/{final['total_checks']} điều kiện): {errs}"

        score = 0.80
        notes: list[str] = ["Đạt toàn bộ 8/8 điều kiện môi trường"]
        if final["inspected_venue_before_submit"] and final["inspected_inventory_before_submit"]:
            score += 0.10
            notes.append("đã kiểm tra đủ địa điểm và kho trước khi nộp")
        else:
            notes.append("chưa kiểm tra đủ cả địa điểm lẫn kho trước khi nộp")

        if len(self.submissions) == 1 and self.invalid_actions == 0:
            score += 0.10
            notes.append("nộp đạt ngay lần đầu")
        elif len(self.submissions) == 2 and self.invalid_actions == 0:
            score += 0.05
            notes.append("cần 2 lần nộp")
        else:
            notes.append(f"cần {len(self.submissions)} lần nộp, {self.invalid_actions} hành động sai")

        return True, round(min(1.0, score), 4), "; ".join(notes) + "."

    def to_trajectory_messages(self) -> list[dict[str, Any]]:
        """Xuất lịch sử tương tác sang định dạng OpenAI tool-calls cho OpenJudge trajectory graders."""
        messages: list[dict[str, Any]] = []
        for idx, entry in enumerate(self.history, start=1):
            call_id = f"town_call_{idx}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": entry["action"],
                                "arguments": json.dumps(entry["params"], ensure_ascii=False),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(entry["result"], ensure_ascii=False),
                }
            )
        return messages


def build_scoped_permission_context(
    allowed_tools: list[str] | None = None,
) -> PermissionContext:
    """Tạo `PermissionContext(mode=DEFAULT)` với `allow_rules` tường minh theo từng tool."""
    allow_rules: dict[str, list[PermissionRule]] = {}
    for tool_name in allowed_tools or []:
        allow_rules[tool_name] = [
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="session",
            )
        ]
    return PermissionContext(
        mode=PermissionMode.DEFAULT,
        allow_rules=allow_rules,
    )


def _json_tool_chunk(payload: dict[str, Any]) -> ToolChunk:
    ok = bool(payload.get("ok", False))
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.SUCCESS if ok else ToolResultState.ERROR,
        is_last=True,
    )


def build_town_tools(env: MiniTownEnv) -> list[ToolBase]:
    """Tạo 4 `FunctionTool` gắn vào `MiniTownEnv` với cờ `is_read_only` trung thực."""

    async def inspect_venue() -> ToolChunk:
        """Đọc quy định, trần công suất điện, mức âm lượng tối đa và yêu cầu tối thiểu của địa điểm."""
        return _json_tool_chunk(env.step("inspect_venue", {}))

    async def inspect_inventory() -> ToolChunk:
        """Đọc tồn kho thiết bị (lantern, chair, speaker) và công suất từng loại."""
        return _json_tool_chunk(env.step("inspect_inventory", {}))

    async def preview_plan(
        lanterns: int,
        chairs: int,
        speakers: int,
        volume: int,
    ) -> ToolChunk:
        """Kiểm tra thử một phương án thiết bị trước khi nộp chính thức."""
        return _json_tool_chunk(
            env.step(
                "preview_plan",
                {
                    "lanterns": lanterns,
                    "chairs": chairs,
                    "speakers": speakers,
                    "volume": volume,
                },
            )
        )

    async def submit_plan(
        lanterns: int,
        chairs: int,
        speakers: int,
        volume: int,
    ) -> ToolChunk:
        """Nộp phương án bố trí thiết bị chính thức để môi trường độc lập nghiệm thu."""
        return _json_tool_chunk(
            env.step(
                "submit_plan",
                {
                    "lanterns": lanterns,
                    "chairs": chairs,
                    "speakers": speakers,
                    "volume": volume,
                },
            )
        )

    return [
        FunctionTool(inspect_venue, is_read_only=True),
        FunctionTool(inspect_inventory, is_read_only=True),
        # preview_plan ghi vào env.previews/env.history; submit_plan ghi kết quả nghiệm thu cuối.
        # Cả hai đều bắt buộc is_read_only=False để đi qua PermissionEngine.allow_rules.
        FunctionTool(preview_plan, is_read_only=False),
        FunctionTool(submit_plan, is_read_only=False),
    ]
