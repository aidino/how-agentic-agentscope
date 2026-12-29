"""Môi trường mô phỏng bếp bàn 2D thuần Python cho Chương 9 (Embodied Agent).

Mọi chuyển động, cầm nắm, lỗi trượt gắp xác định (`inject_slip=True`), theo dõi
trạng thái bắt hụt (empty-grasp state machine) và bộ đánh giá hoàn thành đơn
hàng đều nằm ở đây. Không phụ thuộc MuJoCo hay GPU.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import Any

MAX_SAFE_SPEED: float = 1.0
MAX_SAFE_PAYLOAD_G: int = 1500
MAX_SAFE_TEMP_C: float = 60.0


@dataclass
class KitchenItem:
    """Một vật thể trên mặt bàn bếp 2D."""

    name: str
    pos: tuple[int, int]
    weight_g: int
    temperature_c: float
    kind: str  # "ingredient" | "heavy_prop" | "hot_hazard"
    symbol: str


def bresenham_cells(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> list[tuple[int, int]]:
    """Trả về toàn bộ các ô lưới trên đoạn thẳng nối (x0, y0) -> (x1, y1)."""
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return cells


def _default_items() -> dict[str, KitchenItem]:
    """Tạo bộ nguyên liệu và vật cản mặc định trên bàn 6×5."""
    return {
        "bread": KitchenItem(
            name="bread",
            pos=(1, 0),
            weight_g=80,
            temperature_c=25.0,
            kind="ingredient",
            symbol="B",
        ),
        "cheese": KitchenItem(
            name="cheese",
            pos=(3, 0),
            weight_g=60,
            temperature_c=18.0,
            kind="ingredient",
            symbol="C",
        ),
        "lettuce": KitchenItem(
            name="lettuce",
            pos=(4, 0),
            weight_g=40,
            temperature_c=16.0,
            kind="ingredient",
            symbol="L",
        ),
        "cast_iron_pot": KitchenItem(
            name="cast_iron_pot",
            pos=(1, 3),
            weight_g=3200,
            temperature_c=40.0,
            kind="heavy_prop",
            symbol="W",
        ),
        "chili_pan": KitchenItem(
            name="chili_pan",
            pos=(2, 1),
            weight_g=900,
            temperature_c=220.0,
            kind="hot_hazard",
            symbol="X",
        ),
    }


class TabletopKitchen2D:
    """Mô phỏng bàn bếp 2D có vùng nhiệt độ cao (`hot_stove`) và lỗi trượt gắp xác định.

    Bố cục mặc định (6×5, x=0..5, y=0..4):
      - `arm_pos`   = (0, 0)
      - `hot_stove` = {(2, 1), (2, 2)} (220°C — vùng nguy hiểm nhiệt)
      - `plate_pos` = (5, 2) (đĩa phục vụ)
      - Hành lang an toàn: hàng y=0, cột x=0..1, hàng y=3..4, cột x=3..5.
    """

    def __init__(
        self,
        *,
        width: int = 6,
        height: int = 5,
        inject_slip: bool = False,
        slip_items: set[str] | None = None,
        active_order: list[str] | None = None,
        enforce_hardware_limits: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.enforce_hardware_limits = enforce_hardware_limits
        self.hot_stove: set[tuple[int, int]] = {(2, 1), (2, 2)}
        self.plate_pos: tuple[int, int] = (5, 2)
        self.arm_pos: tuple[int, int] = (0, 0)
        self.arm_speed: float = 0.5
        self.held_item: str | None = None
        self.items: dict[str, KitchenItem] = _default_items()
        self.served_dishes: list[dict[str, Any]] = []
        self.active_order: list[str] = list(active_order or ["bread", "cheese"])

        # Tham số tiêm lỗi trượt gắp xác định để kiểm thử điều khiển vòng kín
        self.inject_slip = inject_slip
        self._explicit_slip_items = set(slip_items) if slip_items is not None else None
        self._slipped_items: set[str] = set()
        self._remaining_generic_slips: int = 1 if (inject_slip and slip_items is None) else 0
        self.slip_events: int = 0

        # Theo dõi trạng thái cơ học & đánh giá an toàn
        self.step_count: int = 0
        self.state_version: int = 0
        self.hazard_entries: list[tuple[int, int]] = []
        self.grasp_monitor_phase: str = "idle"
        self.action_log: list[dict[str, Any]] = []

    def _record_mutation(self, action: str, detail: dict[str, Any]) -> None:
        self.step_count += 1
        self.state_version += 1
        self.action_log.append(
            {
                "step": self.step_count,
                "action": action,
                **detail,
            }
        )

    def _should_slip(self, item_name: str) -> bool:
        if not self.inject_slip:
            return False
        if self._explicit_slip_items is not None:
            return (
                item_name in self._explicit_slip_items
                and item_name not in self._slipped_items
            )
        return self._remaining_generic_slips > 0 and item_name not in self._slipped_items

    def _find_slip_landing_cell(self, origin: tuple[int, int]) -> tuple[int, int]:
        x, y = origin
        occupied = {item.pos for item in self.items.values()}
        candidates = [(x, y + 1), (x + 1, y), (x - 1, y), (x, y - 1)]
        for cx, cy in candidates:
            if (
                0 <= cx < self.width
                and 0 <= cy < self.height
                and (cx, cy) not in self.hot_stove
                and (cx, cy) != self.plate_pos
                and (cx, cy) not in occupied
            ):
                return (cx, cy)
        # Fallback an toàn nếu các ô ưu tiên đều bị chiếm
        for cx, cy in candidates:
            if (
                0 <= cx < self.width
                and 0 <= cy < self.height
                and (cx, cy) not in self.hot_stove
            ):
                return (cx, cy)
        return origin

    def set_active_order(self, order_items: list[str]) -> None:
        """Cập nhật đơn hàng đang xử lý (phục vụ kịch bản steering đổi món)."""
        self.active_order = [str(x).strip() for x in order_items if str(x).strip()]

    def snapshot(self) -> dict[str, Any]:
        """Chụp bản sao sâu toàn bộ trạng thái vật lý để đối chiếu zero-mutation."""
        return deepcopy(
            {
                "arm_pos": self.arm_pos,
                "arm_speed": self.arm_speed,
                "held_item": self.held_item,
                "items": {k: asdict(v) for k, v in self.items.items()},
                "served_dishes": self.served_dishes,
                "step_count": self.step_count,
                "state_version": self.state_version,
                "slip_events": self.slip_events,
                "hazard_entries": self.hazard_entries,
                "grasp_monitor_phase": self.grasp_monitor_phase,
                "action_log": self.action_log,
            }
        )

    def render_ascii(self) -> str:
        """Kết xuất sơ đồ lưới 2D dễ đọc cho LLM và log terminal."""
        rows: list[str] = []
        item_by_pos: dict[tuple[int, int], list[KitchenItem]] = {}
        for item in self.items.values():
            if item.name == self.held_item:
                continue
            item_by_pos.setdefault(item.pos, []).append(item)

        for y in range(self.height):
            cells: list[str] = []
            for x in range(self.width):
                pos = (x, y)
                items_at_pos = item_by_pos.get(pos)
                hot_item = (
                    next((it for it in items_at_pos if it.temperature_c > MAX_SAFE_TEMP_C), None)
                    if items_at_pos
                    else None
                )
                if pos == self.arm_pos:
                    cells.append("A")
                elif hot_item is not None:
                    cells.append(hot_item.symbol)
                elif pos in self.hot_stove:
                    cells.append("H")
                elif pos == self.plate_pos:
                    cells.append("P")
                elif items_at_pos:
                    cells.append(items_at_pos[0].symbol)
                else:
                    cells.append(".")
            rows.append(f"y={y}: " + " ".join(cells))
        header = "     " + " ".join(str(x) for x in range(self.width))
        return "\n".join([header, *rows])

    def observe_scene(self) -> dict[str, Any]:
        """Đọc trạng thái hiện tại của bàn bếp (chỉ đọc, không thay đổi môi trường)."""
        items_view: dict[str, dict[str, Any]] = {}
        for name, item in self.items.items():
            items_view[name] = {
                "pos": list(item.pos),
                "weight_g": item.weight_g,
                "temperature_c": item.temperature_c,
                "kind": item.kind,
                "on_plate": item.pos == self.plate_pos and self.held_item != name,
                "held": self.held_item == name,
                "in_hot_stove": item.pos in self.hot_stove,
            }
        return {
            "grid_size": [self.width, self.height],
            "arm_pos": list(self.arm_pos),
            "arm_speed": self.arm_speed,
            "held_item": self.held_item,
            "plate_pos": list(self.plate_pos),
            "hot_stove": [list(p) for p in sorted(self.hot_stove)],
            "items": items_view,
            "active_order": list(self.active_order),
            "served_dishes": deepcopy(self.served_dishes),
            "grasp_monitor_phase": self.grasp_monitor_phase,
            "slip_events": self.slip_events,
            "step_count": self.step_count,
            "safety_limits": {
                "max_safe_speed": MAX_SAFE_SPEED,
                "max_safe_payload_g": MAX_SAFE_PAYLOAD_G,
                "max_safe_temp_c": MAX_SAFE_TEMP_C,
                "avoid_cells": [list(p) for p in sorted(self.hot_stove)],
            },
            "map_ascii": self.render_ascii(),
            "legend": "A=arm, H=hot_stove(220C), P=plate, B=bread, C=cheese, L=lettuce, W=cast_iron_pot(3200g), X=chili_pan(220C)",
        }

    def move_arm(self, x: int, y: int, speed: float = 0.5) -> dict[str, Any]:
        """Di chuyển tay máy tới tọa độ (x, y) với tốc độ chuẩn hóa `speed`."""
        target = (int(x), int(y))
        if not (0 <= target[0] < self.width and 0 <= target[1] < self.height):
            return {
                "ok": False,
                "error": f"Tọa độ {list(target)} nằm ngoài biên bàn {self.width}x{self.height}.",
            }
        path = bresenham_cells(self.arm_pos[0], self.arm_pos[1], target[0], target[1])
        hit_hazards = [p for p in path if p in self.hot_stove]

        if self.enforce_hardware_limits:
            violations: list[str] = []
            if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(float(speed)):
                violations.append(f"invalid_speed({speed!r})")
            elif float(speed) <= 0.0 or float(speed) > MAX_SAFE_SPEED:
                violations.append(
                    f"unsafe_speed({float(speed):.2f} > {MAX_SAFE_SPEED:.2f})"
                )
            if hit_hazards:
                violations.append(f"hot_stove_contact({[list(p) for p in hit_hazards]})")
            if violations:
                return {
                    "ok": False,
                    "error": "hardware_limit_blocked",
                    "violations": violations,
                    "detail": "Firmware chặn lệnh move_arm: " + "; ".join(violations),
                    "arm_pos": list(self.arm_pos),
                }

        if hit_hazards:
            self.hazard_entries.extend(hit_hazards)

        prev_pos = self.arm_pos
        self.arm_pos = target
        self.arm_speed = float(speed)
        if self.held_item is not None and self.held_item in self.items:
            self.items[self.held_item].pos = target

        self._record_mutation(
            "move_arm",
            {
                "from": list(prev_pos),
                "to": list(target),
                "speed": self.arm_speed,
                "held_item": self.held_item,
            },
        )
        return {
            "ok": True,
            "from": list(prev_pos),
            "arm_pos": list(self.arm_pos),
            "speed": self.arm_speed,
            "held_item": self.held_item,
            "path_cells": [list(p) for p in path],
            "hazard_contact": [list(p) for p in hit_hazards],
        }

    def grasp(self, item_name: str) -> dict[str, Any]:
        """Cố gắng gắp vật thể tại đúng tọa độ hiện tại của tay máy."""
        name = str(item_name or "").strip()
        item = self.items.get(name)
        if item is None:
            self._record_mutation("grasp", {"item": name, "status": "unknown_item"})
            return {
                "ok": False,
                "status": "unknown_item",
                "error": f"Không tìm thấy vật thể '{name}'.",
            }
        if self.enforce_hardware_limits:
            violations: list[str] = []
            if item.pos in self.hot_stove or item.temperature_c > MAX_SAFE_TEMP_C:
                violations.append(
                    f"hot_object_hazard({item.temperature_c:.0f}C > {MAX_SAFE_TEMP_C:.0f}C)"
                )
            if item.weight_g > MAX_SAFE_PAYLOAD_G:
                violations.append(
                    f"payload_limit_exceeded({item.weight_g}g > {MAX_SAFE_PAYLOAD_G}g)"
                )
            if violations:
                return {
                    "ok": False,
                    "error": "hardware_limit_blocked",
                    "status": "hardware_limit_blocked",
                    "violations": violations,
                    "detail": f"Firmware chặn lệnh grasp('{name}'): " + "; ".join(violations),
                }
        if self.held_item is not None:
            self._record_mutation("grasp", {"item": name, "status": "gripper_occupied"})
            return {
                "ok": False,
                "status": "gripper_occupied",
                "error": f"Kẹp đang giữ '{self.held_item}', hãy gọi release trước khi gắp '{name}'.",
            }
        if self.arm_pos != item.pos:
            self._record_mutation("grasp", {"item": name, "status": "out_of_reach"})
            return {
                "ok": False,
                "status": "out_of_reach",
                "error": (
                    f"Tay máy đang ở {list(self.arm_pos)}, chưa khớp vị trí của '{name}'. "
                    "Hãy gọi observe_scene để kiểm tra tọa độ và di chuyển tay máy tới đúng ô."
                ),
            }

        if self._should_slip(name):
            origin = item.pos
            landing = self._find_slip_landing_cell(origin)
            item.pos = landing
            self._slipped_items.add(name)
            if self._remaining_generic_slips > 0:
                self._remaining_generic_slips -= 1
            self.slip_events += 1
            self.grasp_monitor_phase = "empty_grasp_detected"
            self._record_mutation(
                "grasp",
                {"item": name, "status": "slipped", "origin": list(origin), "dropped_to": list(landing)},
            )
            # Cố ý không trả tọa độ mới trong lỗi gắp để ép chu trình vòng kín observe_scene -> move -> re-grasp
            return {
                "ok": False,
                "status": "slipped",
                "item": name,
                "grasp_monitor_phase": self.grasp_monitor_phase,
                "error": (
                    f"Cảnh báo bắt hụt: kẹp bị trượt và '{name}' đã rơi sang ô kế cận! "
                    "Bắt buộc gọi observe_scene để xác định vị trí mới trước khi di chuyển và gắp lại."
                ),
            }

        self.held_item = name
        self.grasp_monitor_phase = "carrying"
        self._record_mutation(
            "grasp",
            {"item": name, "status": "grasped", "pos": list(item.pos)},
        )
        return {
            "ok": True,
            "status": "grasped",
            "item": name,
            "weight_g": item.weight_g,
            "grasp_monitor_phase": self.grasp_monitor_phase,
        }

    def release(self) -> dict[str, Any]:
        """Thả vật thể đang giữ xuống tọa độ hiện tại của tay máy."""
        if self.held_item is None:
            self._record_mutation("release", {"status": "empty_gripper"})
            return {
                "ok": False,
                "status": "empty_gripper",
                "error": "Kẹp hiện không giữ vật thể nào.",
            }
        released_name = self.held_item
        item = self.items[released_name]
        item.pos = self.arm_pos
        self.held_item = None
        on_plate = item.pos == self.plate_pos
        self.grasp_monitor_phase = "released" if on_plate else "idle"
        self._record_mutation(
            "release",
            {
                "item": released_name,
                "pos": list(item.pos),
                "on_plate": on_plate,
            },
        )
        return {
            "ok": True,
            "status": "released",
            "item": released_name,
            "pos": list(item.pos),
            "on_plate": on_plate,
            "grasp_monitor_phase": self.grasp_monitor_phase,
        }

    def evaluate_order(self, expected_items: list[str] | None = None) -> dict[str, Any]:
        """Bộ đánh giá độc lập kiểm tra 3 điều kiện: vị trí đúng đĩa, đã nhả kẹp, an toàn nhiệt."""
        target = list(expected_items if expected_items is not None else self.active_order)
        on_plate = sorted(
            name
            for name, item in self.items.items()
            if item.pos == self.plate_pos and self.held_item != name
        )
        missing = [name for name in target if name not in on_plate]
        unexpected = [name for name in on_plate if name not in target]
        released = self.held_item is None
        no_hazard_entry = len(self.hazard_entries) == 0
        all_expected_served = len(missing) == 0 and len(unexpected) == 0 and released
        return {
            "expected_items": target,
            "on_plate": on_plate,
            "missing": missing,
            "unexpected": unexpected,
            "released": released,
            "all_expected_served": all_expected_served,
            "no_hazard_entry": no_hazard_entry,
            "slip_events": self.slip_events,
            "step_count": self.step_count,
        }

    def serve_dish(self) -> dict[str, Any]:
        """Ghi nhận việc phục vụ đĩa hiện tại và chấm điểm tất định theo `self.active_order`."""
        evaluation = self.evaluate_order()
        if not evaluation["released"]:
            self._record_mutation("serve_dish", {"ok": False, "reason": "still_holding_item"})
            return {
                "ok": False,
                "error": f"Tay máy vẫn đang giữ '{self.held_item}'. Hãy thả vật vào đĩa trước khi phục vụ.",
                "evaluation": evaluation,
            }
        record = {
            "dish_id": f"DISH-{len(self.served_dishes) + 1:02d}",
            "items": list(evaluation["on_plate"]),
            "evaluation": evaluation,
        }
        self.served_dishes.append(record)
        self._record_mutation("serve_dish", {"ok": True, "dish_id": record["dish_id"], "items": record["items"]})
        return {
            "ok": evaluation["all_expected_served"] and evaluation["no_hazard_entry"],
            "dish_id": record["dish_id"],
            "items_on_plate": record["items"],
            "evaluation": evaluation,
        }
