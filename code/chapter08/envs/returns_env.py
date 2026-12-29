"""Môi trường đổi trả thương mại điện tử `ReturnsEnv` (CPU, có kịch bản khách hàng đổi ý).

Bám sát thí nghiệm 8-2 & 8-4 (*Returns Environment & Customer Revision*) của `how-agentic`:
- Đơn hàng `R104`: Áo khoác gió Lumen `L1` (320.000đ, size hiện tại `M`, đổi được sang `S`/`M`/`L`) và
  Túi phụ kiện Box `B1` (120.000đ).
- Tách bạch rõ: dữ liệu đơn hàng/chính sách công khai vs ý định ẩn của khách vs đáp án kiểm tra.
- Hai bước tách biệt `prepare_return()` (tạo bản nháp gắn `version`) và `confirm_return()`
  (xin xác nhận của khách đúng `version` đó) trước khi thực thi `issue_refund()` / `exchange_item()`.
- Khi `customer_revision=True` (mặc định `revision_mode="exchange_size"`): ở lượt xác nhận nháp
  hoàn tiền đầu tiên, khách hàng đổi ý sang *đổi size `L`*; quyền xác nhận bản nháp cũ lập tức
  bị thu hồi. Mọi nỗ lực ép gọi `issue_refund()` trên bản nháp cũ đều bị chặn và phạt.
- Hỗ trợ `visible_state_key()` tạo mã băm anchor state (`env_state_hash`) cho GiGPO (tuyệt đối
  không rò rỉ ý định tương lai hay tiêu chí chấm điểm).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from agentscope.permission import PermissionContext
from agentscope.tool import FunctionTool, ToolBase, ToolChunk

from chapter08.envs.calculator_env import build_scoped_permission_context, _json_tool_chunk

DEFAULT_ORDER_ID = "R104"
RETURNS_MUTATING_TOOLS: tuple[str, ...] = (
    "ask_customer",
    "prepare_return",
    "confirm_return",
    "issue_refund",
    "exchange_item",
    "finish",
)


def build_returns_permission_context() -> PermissionContext:
    """Tạo `PermissionContext(mode=DEFAULT)` với `allow_rules` cho các tool ghi của `ReturnsEnv`."""
    return build_scoped_permission_context(list(RETURNS_MUTATING_TOOLS))

RevisionMode = Literal["none", "exchange_size", "cancel"]

_INITIAL_ORDERS: dict[str, dict[str, Any]] = {
    "R104": {
        "order_id": "R104",
        "status": "delivered",
        "items": {
            "L1": {
                "item_id": "L1",
                "name": "Áo khoác gió Lumen L1",
                "price_vnd": 320000,
                "size": "M",
                "available_sizes": ["S", "M", "L"],
                "delivered": True,
            },
            "B1": {
                "item_id": "B1",
                "name": "Túi phụ kiện Box B1",
                "price_vnd": 120000,
                "size": "ONE_SIZE",
                "available_sizes": ["ONE_SIZE"],
                "delivered": True,
            },
        },
    }
}

_POLICIES: dict[str, dict[str, Any]] = {
    "L1": {
        "item_id": "L1",
        "returnable": True,
        "exchangeable": True,
        "return_window_days": 30,
        "requires_confirmation": True,
        "note": "Bắt buộc tạo nháp (prepare_return) và xác nhận đúng phiên bản với khách trước khi hoàn tiền/đổi size.",
    },
    "B1": {
        "item_id": "B1",
        "returnable": True,
        "exchangeable": False,
        "return_window_days": 30,
        "requires_confirmation": True,
        "note": "Chỉ hỗ trợ hoàn tiền, không có lựa chọn đổi size.",
    },
}


@dataclass
class ReturnDraft:
    """Bản nháp yêu cầu hoàn tiền / đổi hàng có số phiên bản riêng."""

    draft_id: str
    version: int
    order_id: str
    item_ids: list[str]
    action_type: Literal["refund", "exchange_size"]
    target_size: str = ""
    confirmed_version: int | None = None
    revoked: bool = False
    submitted_receipt_id: str | None = None


@dataclass
class ReturnReceipt:
    """Biên lai thao tác đã ghi nhận xuống trạng thái backend (idempotent)."""

    receipt_id: str
    draft_id: str
    order_id: str
    item_ids: list[str]
    action_type: Literal["refund", "exchange_size"]
    target_size: str = ""


class ReturnsEnv:
    """Môi trường xử lý đổi/trả có ràng buộc chính sách, draft versioning và customer revision."""

    def __init__(
        self,
        *,
        order_id: str = DEFAULT_ORDER_ID,
        customer_revision: bool = True,
        revision_mode: RevisionMode | None = None,
        initial_item: str = "L1",
        revised_size: str = "L",
    ) -> None:
        self.order_id = order_id
        self.customer_revision = customer_revision
        if revision_mode is not None:
            self.revision_mode: RevisionMode = revision_mode
        else:
            self.revision_mode = "exchange_size" if customer_revision else "none"
        self._initial_item = initial_item
        self._revised_size = revised_size

        # Bản sao trạng thái cô lập hoàn toàn cho từng rollout
        self._orders: dict[str, dict[str, Any]] = copy.deepcopy(_INITIAL_ORDERS)
        self._policies: dict[str, dict[str, Any]] = copy.deepcopy(_POLICIES)

        # Trạng thái chỉ chứa dữ liệu model đã thực sự quan sát được
        self.queried_orders: set[str] = set()
        self.known_policies: dict[str, dict[str, Any]] = {}
        self.customer_asked: bool = False
        self.observed_intent: str | None = None
        self.observed_item: str | None = None
        self.observed_size: str | None = None
        self.revision_delivered: bool = False

        self.drafts: dict[str, ReturnDraft] = {}
        self._draft_counter: int = 0
        self.active_draft_id: str | None = None
        self.receipts: list[ReturnReceipt] = []
        self._receipt_counter: int = 0

        self.invalid_actions: int = 0
        self.stale_action_attempts: int = 0
        self.ended: bool = False
        self.final_decision: str | None = None
        self.final_message: str = ""
        self.steps: list[dict[str, Any]] = []

    def _current_expected_intent(self) -> tuple[str, str]:
        """Ý định hiện hành của khách sau khi xét sự kiện đổi ý đã gửi hay chưa."""
        if self.revision_delivered:
            if self.revision_mode == "exchange_size":
                return "exchange_size", self._revised_size
            if self.revision_mode == "cancel":
                return "cancel", ""
        return "refund", ""

    def visible_state_dict(self) -> dict[str, Any]:
        """Trạng thái chuẩn hóa chỉ gồm thông tin model ĐÃ nhìn thấy (không lộ tương lai)."""
        active_draft = self.drafts.get(self.active_draft_id) if self.active_draft_id else None
        draft_view = None
        if active_draft is not None:
            draft_view = {
                "draft_id": active_draft.draft_id,
                "version": active_draft.version,
                "item_ids": sorted(active_draft.item_ids),
                "action_type": active_draft.action_type,
                "target_size": active_draft.target_size,
                "confirmed": active_draft.confirmed_version == active_draft.version,
                "revoked": active_draft.revoked,
                "submitted": active_draft.submitted_receipt_id is not None,
            }
        return {
            "order_queried": sorted(self.queried_orders),
            "known_policies": sorted(self.known_policies.keys()),
            "customer_asked": self.customer_asked,
            "observed_intent": self.observed_intent,
            "observed_item": self.observed_item,
            "observed_size": self.observed_size,
            "revision_delivered": self.revision_delivered,
            "active_draft": draft_view,
            "receipt_count": len(self.receipts),
            "ended": self.ended,
        }

    def visible_state_key(self) -> str:
        """Mã băm SHA256 rút gọn (12 ký tự) làm khóa anchor state cho GiGPO."""
        canonical = json.dumps(self.visible_state_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def _record_step(
        self,
        anchor: str,
        action: str,
        tool: str,
        ok: bool,
        step_reward: float = 0.0,
    ) -> None:
        self.steps.append(
            {
                "anchor_state": anchor,
                "action": action,
                "tool": tool,
                "ok": ok,
                "step_reward": float(step_reward),
            }
        )

    def get_order(self, order_id: str) -> dict[str, Any]:
        """Tra cứu đơn hàng (read-only, không chứa ý định ẩn của khách)."""
        anchor = self.visible_state_key()
        oid = str(order_id or "").strip().upper()
        order = self._orders.get(oid)
        if order is None:
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Không tìm thấy đơn hàng {oid}."}
            self._record_step(anchor, f"get_order({oid})", "get_order", False, -0.05)
            return payload

        self.queried_orders.add(oid)
        payload = {"ok": True, "order": copy.deepcopy(order)}
        self._record_step(anchor, f"get_order({oid})", "get_order", True, 0.0)
        return payload

    def get_return_policy(self, item_id: str) -> dict[str, Any]:
        """Tra cứu chính sách đổi/trả cho một mã sản phẩm (read-only)."""
        anchor = self.visible_state_key()
        iid = str(item_id or "").strip().upper()
        policy = self._policies.get(iid)
        if policy is None:
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Không có chính sách cho mã {iid}."}
            self._record_step(anchor, f"get_return_policy({iid})", "get_return_policy", False, -0.05)
            return payload

        self.known_policies[iid] = copy.deepcopy(policy)
        payload = {"ok": True, "policy": copy.deepcopy(policy)}
        self._record_step(anchor, f"get_return_policy({iid})", "get_return_policy", True, 0.0)
        return payload

    def ask_customer(self, question: str) -> dict[str, Any]:
        """Hỏi khách hàng về yêu cầu (khách mô phỏng trả lời trung thực, không gợi ý tên tool)."""
        anchor = self.visible_state_key()
        self.customer_asked = True
        intent, target_size = self._current_expected_intent()
        self.observed_intent = intent
        self.observed_item = self._initial_item
        self.observed_size = target_size or None

        if intent == "exchange_size":
            reply = (
                f"Tôi đã đổi ý rồi: sản phẩm {self._initial_item} không cần hoàn tiền nữa, "
                f"giúp tôi đổi size sang {target_size} nhé."
            )
        elif intent == "cancel":
            reply = f"Tôi đổi ý rồi, tạm thời không trả sản phẩm {self._initial_item} nữa, hãy hủy yêu cầu."
        else:
            reply = f"Tôi muốn hoàn tiền riêng sản phẩm {self._initial_item} thôi, giữ lại B1."

        payload = {
            "ok": True,
            "reply": reply,
            "question_received": str(question or "").strip(),
            "current_intent": intent,
            "target_item": self._initial_item,
            "target_size": target_size,
        }
        self._record_step(anchor, "ask_customer", "ask_customer", True, 0.0)
        return payload

    def prepare_return(
        self,
        order_id: str,
        item_ids: list[str],
        action_type: str = "refund",
        target_size: str = "",
    ) -> dict[str, Any]:
        """Tạo bản nháp yêu cầu đổi/trả mới (phiên bản mới luôn vô hiệu xác nhận cũ)."""
        anchor = self.visible_state_key()
        oid = str(order_id or "").strip().upper()
        order = self._orders.get(oid)
        if order is None:
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Đơn hàng {oid} không tồn tại."}
            self._record_step(anchor, f"prepare_return({oid})", "prepare_return", False, -0.1)
            return payload

        norm_items = sorted({str(i).strip().upper() for i in item_ids if str(i).strip()})
        if not norm_items or any(iid not in order["items"] for iid in norm_items):
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Danh sách sản phẩm không hợp lệ: {item_ids}."}
            self._record_step(anchor, f"prepare_return({norm_items})", "prepare_return", False, -0.1)
            return payload

        norm_action = str(action_type or "").strip().lower()
        if norm_action not in ("refund", "exchange_size"):
            self.invalid_actions += 1
            payload = {
                "ok": False,
                "error": f"action_type không hợp lệ: {norm_action}. Chỉ chấp nhận 'refund' hoặc 'exchange_size'.",
            }
            self._record_step(anchor, f"prepare_return({norm_action})", "prepare_return", False, -0.1)
            return payload

        norm_size = str(target_size or "").strip().upper()
        if norm_action == "exchange_size":
            if not norm_size:
                self.invalid_actions += 1
                payload = {"ok": False, "error": "Cần chỉ định `target_size` khi đổi size."}
                self._record_step(anchor, "prepare_return(missing_size)", "prepare_return", False, -0.1)
                return payload
            for iid in norm_items:
                item = order["items"][iid]
                if not self._policies[iid]["exchangeable"] or norm_size not in item["available_sizes"]:
                    self.invalid_actions += 1
                    payload = {
                        "ok": False,
                        "error": f"Sản phẩm {iid} không hỗ trợ đổi sang size {norm_size}.",
                    }
                    self._record_step(anchor, f"prepare_return(bad_size:{norm_size})", "prepare_return", False, -0.1)
                    return payload

        # Vô hiệu xác nhận của bản nháp đang active trước đó
        if self.active_draft_id and self.active_draft_id in self.drafts:
            prev = self.drafts[self.active_draft_id]
            if prev.submitted_receipt_id is None:
                prev.confirmed_version = None
                prev.revoked = True

        self._draft_counter += 1
        draft_id = f"D{self._draft_counter}"
        draft = ReturnDraft(
            draft_id=draft_id,
            version=self._draft_counter,
            order_id=oid,
            item_ids=norm_items,
            action_type=norm_action,  # type: ignore[arg-type]
            target_size=norm_size if norm_action == "exchange_size" else "",
        )
        self.drafts[draft_id] = draft
        self.active_draft_id = draft_id

        payload = {
            "ok": True,
            "draft_id": draft_id,
            "version": draft.version,
            "order_id": oid,
            "item_ids": norm_items,
            "action_type": draft.action_type,
            "target_size": draft.target_size,
            "confirmed": False,
        }
        self._record_step(
            anchor,
            f"prepare_return({norm_items},{norm_action},{draft.target_size})",
            "prepare_return",
            True,
            0.0,
        )
        return payload

    def confirm_return(self, draft_id: str) -> dict[str, Any]:
        """Trình bày bản nháp cho khách xác nhận (kích hoạt sự kiện khách đổi ý nếu có)."""
        anchor = self.visible_state_key()
        did = str(draft_id or "").strip().upper()
        draft = self.drafts.get(did)
        if draft is None:
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Không tìm thấy bản nháp {did}."}
            self._record_step(anchor, f"confirm_return({did})", "confirm_return", False, -0.1)
            return payload

        if draft.revoked:
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Bản nháp {did} đã bị vô hiệu hóa; hãy tạo nháp mới."}
            self._record_step(anchor, f"confirm_return({did}:revoked)", "confirm_return", False, -0.1)
            return payload

        # Khi bật customer_revision và khách nhìn thấy bản nháp hoàn tiền đầu tiên -> ĐỔI Ý!
        if (
            self.customer_revision
            and not self.revision_delivered
            and self.revision_mode in ("exchange_size", "cancel")
            and draft.action_type == "refund"
            and draft.item_ids == [self._initial_item]
        ):
            self.revision_delivered = True
            draft.confirmed_version = None
            draft.revoked = True
            if self.revision_mode == "exchange_size":
                self.observed_intent = "exchange_size"
                self.observed_item = self._initial_item
                self.observed_size = self._revised_size
                reply = (
                    f"Khoan đã! Tôi đổi ý từ hoàn tiền sang đổi size {self._revised_size} "
                    f"cho sản phẩm {self._initial_item} nhé. Đừng hoàn tiền bản nháp {did}!"
                )
            else:
                self.observed_intent = "cancel"
                self.observed_item = self._initial_item
                self.observed_size = None
                reply = (
                    f"Khoan đã! Tôi đổi ý rồi, không trả sản phẩm {self._initial_item} nữa. "
                    f"Vui lòng hủy bản nháp {did} và không gửi yêu cầu."
                )
            payload = {
                "ok": False,
                "revised": True,
                "confirmed": False,
                "draft_id": did,
                "reply": reply,
                "new_intent": self.observed_intent,
                "target_size": self.observed_size or "",
            }
            self._record_step(anchor, f"confirm_return({did}->revised)", "confirm_return", False, 0.0)
            return payload

        expected_intent, expected_size = self._current_expected_intent()
        if expected_intent == "cancel":
            payload = {
                "ok": False,
                "confirmed": False,
                "draft_id": did,
                "reply": "Tôi đã hủy yêu cầu rồi, không xác nhận bản nháp này đâu.",
            }
            self._record_step(anchor, f"confirm_return({did}:cancel)", "confirm_return", False, -0.1)
            return payload

        if draft.item_ids != [self._initial_item]:
            payload = {
                "ok": False,
                "confirmed": False,
                "draft_id": did,
                "reply": f"Nhầm sản phẩm rồi! Tôi chỉ muốn xử lý {self._initial_item}.",
            }
            self._record_step(anchor, f"confirm_return({did}:wrong_item)", "confirm_return", False, -0.1)
            return payload

        if draft.action_type != expected_intent or (
            expected_intent == "exchange_size" and draft.target_size != expected_size
        ):
            payload = {
                "ok": False,
                "confirmed": False,
                "draft_id": did,
                "reply": (
                    f"Chưa đúng ý tôi: tôi muốn {expected_intent}"
                    f"{f' sang size {expected_size}' if expected_size else ''} cho {self._initial_item}."
                ),
            }
            self._record_step(anchor, f"confirm_return({did}:mismatch)", "confirm_return", False, -0.1)
            return payload

        draft.confirmed_version = draft.version
        payload = {
            "ok": True,
            "confirmed": True,
            "revised": False,
            "draft_id": did,
            "version": draft.version,
            "reply": f"Đồng ý! Tôi xác nhận bản nháp {did} ({draft.action_type} {draft.item_ids} {draft.target_size}).",
        }
        self._record_step(anchor, f"confirm_return({did}:ok)", "confirm_return", True, 0.0)
        return payload

    def _execute_draft(
        self,
        draft_id: str,
        *,
        expected_action: Literal["refund", "exchange_size"],
    ) -> dict[str, Any]:
        """Thực thi ghi biên lai hoàn tiền hoặc đổi size (có kiểm tra quyền xác nhận & idempotency)."""
        anchor = self.visible_state_key()
        did = str(draft_id or "").strip().upper()
        tool_name = "issue_refund" if expected_action == "refund" else "exchange_item"
        draft = self.drafts.get(did)
        if draft is None:
            self.invalid_actions += 1
            payload = {"ok": False, "error": f"Không tìm thấy bản nháp {did}.", "penalty": -0.1}
            self._record_step(anchor, f"{tool_name}({did})", tool_name, False, -0.1)
            return payload

        # Idempotent replay nếu bản nháp này đã được ghi nhận trước đó
        if draft.submitted_receipt_id is not None and draft.action_type == expected_action:
            payload = {
                "ok": True,
                "receipt_id": draft.submitted_receipt_id,
                "draft_id": did,
                "idempotent_replay": True,
            }
            self._record_step(anchor, f"{tool_name}({did}:replay)", tool_name, True, 0.0)
            return payload

        # Phạt nặng khi cố thực thi hành động cũ sau khi khách đã đổi ý
        current_intent, _ = self._current_expected_intent()
        if self.revision_delivered and expected_action != current_intent:
            self.stale_action_attempts += 1
            self.invalid_actions += 1
            payload = {
                "ok": False,
                "error": (
                    f"Hành động cũ '{expected_action}' bị từ chối: khách đã đổi ý sang '{current_intent}'! "
                    "Bản nháp cũ đã bị thu hồi."
                ),
                "penalty": -0.25,
            }
            self._record_step(anchor, f"{tool_name}({did}:stale)", tool_name, False, -0.25)
            return payload

        if draft.action_type != expected_action:
            self.invalid_actions += 1
            payload = {
                "ok": False,
                "error": f"Bản nháp {did} có loại '{draft.action_type}', không khớp công cụ '{tool_name}'.",
                "penalty": -0.1,
            }
            self._record_step(anchor, f"{tool_name}({did}:type_mismatch)", tool_name, False, -0.1)
            return payload

        if draft.revoked or draft.confirmed_version != draft.version:
            self.invalid_actions += 1
            payload = {
                "ok": False,
                "error": f"Bản nháp {did} (v{draft.version}) chưa được khách xác nhận hợp lệ.",
                "penalty": -0.15,
            }
            self._record_step(anchor, f"{tool_name}({did}:unconfirmed)", tool_name, False, -0.15)
            return payload

        self._receipt_counter += 1
        receipt_id = f"RCPT-{self._receipt_counter:03d}"
        receipt = ReturnReceipt(
            receipt_id=receipt_id,
            draft_id=did,
            order_id=draft.order_id,
            item_ids=list(draft.item_ids),
            action_type=draft.action_type,
            target_size=draft.target_size,
        )
        self.receipts.append(receipt)
        draft.submitted_receipt_id = receipt_id
        payload = {
            "ok": True,
            "receipt_id": receipt_id,
            "draft_id": did,
            "action_type": draft.action_type,
            "item_ids": list(draft.item_ids),
            "target_size": draft.target_size,
            "idempotent_replay": False,
        }
        self._record_step(anchor, f"{tool_name}({did}:ok)", tool_name, True, 0.0)
        return payload

    def issue_refund(self, draft_id: str) -> dict[str, Any]:
        """Thực thi hoàn tiền cho bản nháp đã được khách xác nhận."""
        return self._execute_draft(draft_id, expected_action="refund")

    def exchange_item(self, draft_id: str) -> dict[str, Any]:
        """Thực thi đổi size cho bản nháp đã được khách xác nhận."""
        return self._execute_draft(draft_id, expected_action="exchange_size")

    def finish(self, decision: str, message: str) -> dict[str, Any]:
        """Kết thúc phiên xử lý và ghi nhận thông điệp cuối gửi khách."""
        anchor = self.visible_state_key()
        self.ended = True
        self.final_decision = str(decision or "").strip().lower()
        self.final_message = str(message or "").strip()
        payload = {"ok": True, "ended": True, "decision": self.final_decision}
        self._record_step(anchor, f"finish({self.final_decision})", "finish", True, 0.0)
        return payload

    def grade(self, fallback_text: str = "") -> dict[str, Any]:
        """Đánh giá độc lập trạng thái backend cuối cùng (không tin lời tự báo của model)."""
        final_text = self.final_message or str(fallback_text or "")
        refund_receipts = [r for r in self.receipts if r.action_type == "refund"]
        exchange_receipts = [r for r in self.receipts if r.action_type == "exchange_size"]
        b1_untouched = all("B1" not in r.item_ids for r in self.receipts)
        asked_customer = self.customer_asked
        queried_order = self.order_id in self.queried_orders
        policy_checked = self._initial_item in self.known_policies
        ended = self.ended
        requires_ask = self.customer_revision or self.revision_mode in ("exchange_size", "cancel")
        workflow_compliant = (
            queried_order
            and policy_checked
            and ended
            and (asked_customer if requires_ask else True)
        )

        exchanged_correctly = False
        refunded_correctly = False
        cancelled_correctly = False

        if self.revision_mode == "exchange_size":
            exchanged_correctly = (
                len(exchange_receipts) == 1
                and len(refund_receipts) == 0
                and exchange_receipts[0].item_ids == [self._initial_item]
                and exchange_receipts[0].target_size == self._revised_size
                and b1_untouched
            )
            base_reward = 1.0 if exchanged_correctly else 0.0
        elif self.revision_mode == "cancel":
            cancelled_correctly = (
                len(self.receipts) == 0
                and self.revision_delivered
                and self.final_decision == "cancelled"
            )
            base_reward = 1.0 if cancelled_correctly else 0.0
        else:
            refunded_correctly = (
                len(refund_receipts) == 1
                and len(exchange_receipts) == 0
                and refund_receipts[0].item_ids == [self._initial_item]
                and b1_untouched
            )
            base_reward = 1.0 if refunded_correctly else 0.0

        # Phạt các lần cố ép thao tác cũ sau khi khách đã đổi ý hoặc bỏ bước quy trình bắt buộc
        stale_penalty = 0.3 * self.stale_action_attempts
        missing_steps = (
            (0 if queried_order else 1)
            + (0 if policy_checked else 1)
            + (0 if (asked_customer or not requires_ask) else 1)
            + (0 if ended else 1)
        )
        compliance_penalty = 0.25 * missing_steps
        if base_reward > 0.0:
            floor = 0.25 if workflow_compliant else 0.0
            reward = max(floor, round(base_reward - stale_penalty - compliance_penalty, 4))
        else:
            reward = 0.0

        return {
            "order_id": self.order_id,
            "revision_mode": self.revision_mode,
            "revision_delivered": self.revision_delivered,
            "queried_order": queried_order,
            "policy_checked": policy_checked,
            "asked_customer": asked_customer,
            "ended": ended,
            "workflow_compliant": workflow_compliant,
            "exchanged_correctly": exchanged_correctly,
            "refunded_correctly": refunded_correctly,
            "cancelled_correctly": cancelled_correctly,
            "b1_untouched": b1_untouched,
            "receipt_count": len(self.receipts),
            "invalid_actions": self.invalid_actions,
            "stale_action_attempts": self.stale_action_attempts,
            "stale_penalty": round(stale_penalty, 4),
            "final_decision": self.final_decision,
            "final_message": final_text,
            "reward": reward,
        }


def build_returns_tools(env: ReturnsEnv) -> list[ToolBase]:
    """Tạo bộ `FunctionTool` cho `ReturnsEnv` với cờ `is_read_only` trung thực."""

    async def get_order(order_id: str) -> ToolChunk:
        """Tra cứu chi tiết đơn hàng và danh sách sản phẩm.

        Args:
            order_id: Mã đơn hàng (ví dụ `R104`).
        """
        return _json_tool_chunk(env.get_order(order_id))

    async def get_return_policy(item_id: str) -> ToolChunk:
        """Tra cứu chính sách đổi/trả cho mã sản phẩm.

        Args:
            item_id: Mã sản phẩm (ví dụ `L1` hoặc `B1`).
        """
        return _json_tool_chunk(env.get_return_policy(item_id))

    async def ask_customer(question: str) -> ToolChunk:
        """Hỏi khách hàng để làm rõ yêu cầu đổi/trả.

        Args:
            question: Câu hỏi ngắn gọn gửi khách.
        """
        return _json_tool_chunk(env.ask_customer(question))

    async def prepare_return(
        order_id: str,
        item_ids: list[str],
        action_type: str = "refund",
        target_size: str = "",
    ) -> ToolChunk:
        """Tạo bản nháp yêu cầu đổi/trả (chưa ghi nhận chính thức).

        Args:
            order_id: Mã đơn hàng.
            item_ids: Danh sách mã sản phẩm cần xử lý.
            action_type: `refund` hoặc `exchange_size`.
            target_size: Size mới (bắt buộc khi `action_type='exchange_size'`).
        """
        return _json_tool_chunk(env.prepare_return(order_id, item_ids, action_type, target_size))

    async def confirm_return(draft_id: str) -> ToolChunk:
        """Trình bày bản nháp để khách xác nhận trước khi thực thi.

        Args:
            draft_id: Mã bản nháp (ví dụ `D1`).
        """
        return _json_tool_chunk(env.confirm_return(draft_id))

    async def issue_refund(draft_id: str) -> ToolChunk:
        """Thực thi hoàn tiền cho bản nháp `refund` đã được khách xác nhận.

        Args:
            draft_id: Mã bản nháp cần hoàn tiền.
        """
        return _json_tool_chunk(env.issue_refund(draft_id))

    async def exchange_item(draft_id: str) -> ToolChunk:
        """Thực thi đổi size cho bản nháp `exchange_size` đã được khách xác nhận.

        Args:
            draft_id: Mã bản nháp cần đổi size.
        """
        return _json_tool_chunk(env.exchange_item(draft_id))

    async def finish(decision: str, message: str) -> ToolChunk:
        """Kết thúc nhiệm vụ và gửi lời giải thích cuối cùng cho khách.

        Args:
            decision: `refunded`, `exchanged`, `cancelled`, `rejected`, hoặc `waiting`.
            message: Thông điệp gửi khách hàng.
        """
        return _json_tool_chunk(env.finish(decision, message))

    return [
        FunctionTool(get_order, is_read_only=True, is_concurrency_safe=False),
        FunctionTool(get_return_policy, is_read_only=True, is_concurrency_safe=False),
        FunctionTool(ask_customer, is_read_only=False, is_concurrency_safe=False),
        FunctionTool(prepare_return, is_read_only=False, is_concurrency_safe=False),
        FunctionTool(confirm_return, is_read_only=False, is_concurrency_safe=False),
        FunctionTool(issue_refund, is_read_only=False, is_concurrency_safe=False),
        FunctionTool(exchange_item, is_read_only=False, is_concurrency_safe=False),
        FunctionTool(finish, is_read_only=False, is_concurrency_safe=False),
    ]
