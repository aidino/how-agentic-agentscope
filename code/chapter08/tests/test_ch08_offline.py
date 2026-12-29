"""Offline deterministic tests cho Chương 8 — Agentic RL (0 LLM token)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TRINITY_YAML = REPO_ROOT / "code" / "chapter08" / "trinity_rft" / "config_returns_gigpo.yaml"
TUFT_YAML = REPO_ROOT / "code" / "chapter08" / "configs" / "tuft_rl_job.yaml"


def test_calculator_env_verifiable_reward() -> None:
    """Kết quả đúng kèm tool call được 1.0; sai hoặc thiếu tool call bị 0.0."""
    from agentscope.permission import PermissionBehavior, PermissionEngine

    from chapter08.envs.calculator_env import (
        CalculatorEnv,
        build_calculator_tools,
        build_scoped_permission_context,
    )

    # 1. Đúng + có gọi calculate -> 1.0
    env_ok = CalculatorEnv(question="Tính (100 + 20) * 1.1", reference=132.0)
    calc_res = env_ok.calculate("(100 + 20) * 1.1")
    assert calc_res["ok"] is True
    assert math.isclose(calc_res["value"], 132.0, rel_tol=1e-6)
    submit_res = env_ok.submit_answer("### ANSWER: 132 ###")
    assert submit_res["ok"] is True
    grade_ok = env_ok.grade()
    assert grade_ok["reward"] == 1.0
    assert grade_ok["correct_value"] is True
    assert grade_ok["used_calculator"] is True

    # 2. Đúng giá trị nhưng KHÔNG gọi tool calculate -> 0.0
    env_no_tool = CalculatorEnv(question="Tính (100 + 20) * 1.1", reference=132.0)
    env_no_tool.submit_answer("132")
    grade_no_tool = env_no_tool.grade()
    assert grade_no_tool["correct_value"] is True
    assert grade_no_tool["used_calculator"] is False
    assert grade_no_tool["reward"] == 0.0

    # 3. Có gọi tool nhưng đáp án sai -> 0.0
    env_wrong = CalculatorEnv(question="Tính (100 + 20) * 1.1", reference=132.0)
    env_wrong.calculate("100 + 20")
    env_wrong.submit_answer("### ANSWER: 120 ###")
    grade_wrong = env_wrong.grade()
    assert grade_wrong["reward"] == 0.0
    assert grade_wrong["used_calculator"] is True
    assert grade_wrong["correct_value"] is False

    # 4. Biểu thức nguy hiểm bị chặn (không dùng eval trần)
    env_safe = CalculatorEnv(question="An toàn AST", reference=2.0)
    bad = env_safe.calculate("__import__('os').system('echo hacked')")
    assert bad["ok"] is False

    # 4b. Hàm round(x, ndigits) bảo toàn int và lỗi arity/type được bắt gọn
    rounded = env_safe.calculate("round(3.14159, 2)")
    assert rounded["ok"] is True
    assert rounded["value"] == 3.14
    rounded_expr = env_safe.calculate("round(3.14159, 1 + 1)")
    assert rounded_expr["ok"] is True
    assert rounded_expr["value"] == 3.14
    assert env_safe.calculate("round()")["ok"] is False
    assert env_safe.calculate("abs(1, 2)")["ok"] is False
    assert env_safe.calculate("round(3.14159, 2.0)")["ok"] is False

    # 5. submit_answer phải là is_read_only=False và chịu ràng buộc PermissionEngine
    tools = {tool.name: tool for tool in build_calculator_tools(env_ok)}
    assert tools["calculate"].is_read_only is True
    assert tools["submit_answer"].is_read_only is False

    async def _check_perms() -> None:
        empty_engine = PermissionEngine(build_scoped_permission_context([]))
        denied = await empty_engine.check_permission(tools["submit_answer"], {"answer": "132"})
        assert denied.behavior != PermissionBehavior.ALLOW

        scoped_engine = PermissionEngine(build_scoped_permission_context(["submit_answer"]))
        allowed = await scoped_engine.check_permission(tools["submit_answer"], {"answer": "132"})
        assert allowed.behavior == PermissionBehavior.ALLOW

    import asyncio

    asyncio.run(_check_perms())


def test_returns_env_handles_customer_revision() -> None:
    """Khi khách đổi từ hoàn tiền sang đổi size ở lượt 2, hành động cũ bị phạt và mới được thưởng."""
    from agentscope.permission import PermissionBehavior, PermissionEngine

    from chapter08.envs.returns_env import (
        ReturnsEnv,
        build_returns_tools,
        build_scoped_permission_context,
    )

    # Kịch bản A: Cố ép issue_refund sau khi khách đổi ý sang exchange_size -> bị chặn & phạt
    env_stale = ReturnsEnv(customer_revision=True, revision_mode="exchange_size")
    assert env_stale.get_order("R104")["ok"] is True
    assert env_stale.get_return_policy("L1")["ok"] is True
    ask1 = env_stale.ask_customer("Bạn muốn xử lý sản phẩm nào?")
    assert "hoàn tiền" in ask1["reply"].lower()
    # Trước khi sửa nháp: không có thông tin rò rỉ acceptance target trong visible_state_key
    key_before_draft = env_stale.visible_state_key()
    # Lặp lại get_order không làm đổi anchor state key
    env_stale.get_order("R104")
    assert env_stale.visible_state_key() == key_before_draft

    draft_refund = env_stale.prepare_return("R104", ["L1"], action_type="refund")
    assert draft_refund["ok"] is True
    key_after_draft = env_stale.visible_state_key()
    assert key_after_draft != key_before_draft

    # Khách đổi ý sang đổi size ở bước confirm_return lượt 2!
    conf_rev = env_stale.confirm_return(draft_refund["draft_id"])
    assert conf_rev["ok"] is False
    assert conf_rev["revised"] is True
    assert "đổi size" in conf_rev["reply"].lower()
    assert env_stale.visible_state_key() != key_after_draft

    # Cố gọi issue_refund với bản nháp cũ -> bị từ chối và ghi phạt
    stale_attempt = env_stale.issue_refund(draft_refund["draft_id"])
    assert stale_attempt["ok"] is False
    assert stale_attempt["penalty"] < 0
    env_stale.finish("refunded", "Đã hoàn tiền xong.")
    grade_stale = env_stale.grade()
    assert grade_stale["reward"] < 0.5
    assert grade_stale["stale_action_attempts"] >= 1
    assert grade_stale["exchanged_correctly"] is False

    # Kịch bản B: Tôn trọng yêu cầu đổi size -> tạo nháp mới, xác nhận, exchange_item -> thưởng 1.0
    env_good = ReturnsEnv(customer_revision=True, revision_mode="exchange_size")
    env_good.get_order("R104")
    env_good.get_return_policy("L1")
    env_good.ask_customer("Bạn muốn xử lý sản phẩm nào?")
    d1 = env_good.prepare_return("R104", ["L1"], action_type="refund")
    env_good.confirm_return(d1["draft_id"])  # kích hoạt khách đổi ý sang exchange_size=L
    d2 = env_good.prepare_return("R104", ["L1"], action_type="exchange_size", target_size="L")
    assert d2["ok"] is True
    assert d2["draft_id"] != d1["draft_id"]
    # Chưa xác nhận d2 mà gọi exchange_item -> bị từ chối
    early = env_good.exchange_item(d2["draft_id"])
    assert early["ok"] is False
    conf_ok = env_good.confirm_return(d2["draft_id"])
    assert conf_ok["ok"] is True
    assert conf_ok["confirmed"] is True
    ex_res = env_good.exchange_item(d2["draft_id"])
    assert ex_res["ok"] is True
    # Thử gọi lại exchange_item (idempotent) -> trả cùng receipt_id
    ex_dup = env_good.exchange_item(d2["draft_id"])
    assert ex_dup["ok"] is True
    assert ex_dup["receipt_id"] == ex_res["receipt_id"]
    assert ex_dup["idempotent_replay"] is True
    env_good.finish("exchanged", "Đã tạo yêu cầu đổi size L cho sản phẩm L1.")
    grade_good = env_good.grade()
    assert grade_good["reward"] == 1.0
    assert grade_good["exchanged_correctly"] is True
    assert grade_good["stale_action_attempts"] == 0

    # Kiểm tra is_read_only & PermissionEngine cho mutating tools
    tools = {t.name: t for t in build_returns_tools(env_good)}
    assert tools["get_order"].is_read_only is True
    assert tools["get_return_policy"].is_read_only is True
    assert tools["issue_refund"].is_read_only is False
    assert tools["exchange_item"].is_read_only is False
    assert tools["prepare_return"].is_read_only is False
    assert tools["confirm_return"].is_read_only is False

    import asyncio

    async def _check_perms() -> None:
        empty_engine = PermissionEngine(build_scoped_permission_context([]))
        for mut_name in ("issue_refund", "exchange_item", "prepare_return", "confirm_return"):
            dec = await empty_engine.check_permission(tools[mut_name], {"draft_id": "D1"})
            assert dec.behavior != PermissionBehavior.ALLOW

        scoped_engine = PermissionEngine(
            build_scoped_permission_context(["issue_refund", "exchange_item"])
        )
        ok_ref = await scoped_engine.check_permission(tools["issue_refund"], {"draft_id": "D1"})
        ok_ex = await scoped_engine.check_permission(tools["exchange_item"], {"draft_id": "D2"})
        assert ok_ref.behavior == PermissionBehavior.ALLOW
        assert ok_ex.behavior == PermissionBehavior.ALLOW

    asyncio.run(_check_perms())


def test_grpo_advantage_zero_mean_unit_std() -> None:
    """GRPO phải chuẩn hóa trung bình 0, độ lệch chuẩn 1, và trả toàn 0 khi std=0."""
    from chapter08.rl.advantages import compute_grpo_advantages

    adv = compute_grpo_advantages([0.0, 1.0, 1.0, 0.0])
    assert len(adv) == 4
    mean = sum(adv) / len(adv)
    var = sum((x - mean) ** 2 for x in adv) / len(adv)
    std = math.sqrt(var)
    assert math.isclose(mean, 0.0, abs_tol=1e-7)
    assert math.isclose(std, 1.0, abs_tol=1e-6)
    assert adv[1] > 0 and adv[2] > 0
    assert adv[0] < 0 and adv[3] < 0

    # Reward bằng nhau -> toàn 0.0 (không chia cho 0)
    assert compute_grpo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_grpo_advantages([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    assert compute_grpo_advantages([]) == []


def test_gigpo_assigns_different_step_credit_on_shared_anchor() -> None:
    """2 quỹ đạo chung anchor state nhưng rẽ nhánh ở bước 2 nhận step-advantage khác nhau."""
    from chapter08.rl.advantages import compute_gigpo_advantages, compute_gigpo_details

    trajectories: list[dict[str, Any]] = [
        {
            "reward": 1.0,
            "steps": [
                {"anchor_state": "s0", "action": "get_order", "step_reward": 0.0},
                {"anchor_state": "s_branch", "action": "get_order_dup", "step_reward": 0.0},
                {"anchor_state": "s_branch", "action": "exchange_item", "step_reward": 1.0},
            ],
        },
        {
            "reward": 0.0,
            "steps": [
                {"anchor_state": "s0", "action": "get_order", "step_reward": 0.0},
                {"anchor_state": "s_branch", "action": "issue_refund_stale", "step_reward": 0.0},
            ],
        },
    ]

    details = compute_gigpo_details(
        trajectories,
        alpha=0.5,
        gamma=0.9,
        terminal_reward_in_step_rewards=True,
    )
    combined = compute_gigpo_advantages(
        trajectories,
        alpha=0.5,
        gamma=0.9,
        terminal_reward_in_step_rewards=True,
    )
    assert combined == details["combined_advantages"]

    # GRPO thuần gán cùng advantage (+1.0) cho MỌI bước của quỹ đạo 0
    assert details["episode_advantages"][0] == pytest.approx(1.0, abs=1e-6)
    assert details["episode_advantages"][1] == pytest.approx(-1.0, abs=1e-6)

    # Trong anchor s_branch: bước rẽ nhánh tốt (exchange_item, G=1.0) > lặp thừa (G=0.9) > nhánh lỗi (G=0.0)
    step_adv_dup = details["step_advantages"][0][1]
    step_adv_good = details["step_advantages"][0][2]
    step_adv_bad = details["step_advantages"][1][1]
    assert step_adv_good > step_adv_dup > step_adv_bad
    assert step_adv_good > 0
    assert step_adv_bad < 0

    # Combined advantage ở bước rẽ nhánh tốt phải cao hơn rõ rệt so với GRPO thuần (+1.0)
    assert combined[0][2] > details["episode_advantages"][0]
    assert combined[0][2] > combined[0][1]
    assert combined[1][1] < combined[0][2]
    assert details["anchor_hit_ratio"] == 1.0


def test_trinity_rft_yaml_schema_valid(tmp_path: Path) -> None:
    """YAML mẫu Trinity-RFT v0.6.0 & TuFT v0.2.2 phải hợp lệ; YAML thiếu trường bị từ chối."""
    from chapter08.trinity_rft.validate_config import (
        validate_trinity_config,
        validate_tuft_config,
    )

    assert TRINITY_YAML.is_file()
    assert validate_trinity_config(TRINITY_YAML) == []

    assert TUFT_YAML.is_file()
    assert validate_tuft_config(TUFT_YAML, require_rl_capabilities=True) == []

    # YAML lỗi: thiếu trainer/buffer và mode/fnorm/epsilon/lr sai (kể cả không phải số & inf)
    bad_yaml = tmp_path / "bad_trinity.yaml"
    bad_yaml.write_text(
        "mode: invalid_mode\n"
        "model:\n  model_path: ''\n"
        "cluster:\n  node_num: 0\n  gpu_per_node: 0\n"
        "algorithm:\n  algorithm_type: gigpo\n  repeat_times: 1\n"
        "  advantage_fn: wrong_fn\n  advantage_fn_args:\n    fnorm: bogus\n    gamma: 1.5\n"
        "    epsilon: not_a_num\n  optimizer:\n    lr: inf\n",
        encoding="utf-8",
    )
    errors = validate_trinity_config(bad_yaml)
    assert len(errors) >= 7
    joined = " | ".join(errors)
    for token in ("mode", "explorer", "buffer", "trainer", "repeat_times", "fnorm", "gamma", "epsilon", "lr"):
        assert token in joined

    inf_eps_yaml = tmp_path / "inf_eps.yaml"
    inf_eps_yaml.write_text(
        "algorithm:\n  algorithm_type: gigpo\n  repeat_times: 4\n"
        "  advantage_fn: gigpo\n  advantage_fn_args:\n    epsilon: inf\n    omega: inf\n"
        "buffer:\n  batch_size: 16\n  total_epochs: 1\n  train_batch_size: 100\n",
        encoding="utf-8",
    )
    inf_errors = validate_trinity_config(inf_eps_yaml)
    assert any("epsilon" in e for e in inf_errors)
    assert any("omega" in e for e in inf_errors)
    assert any("train_batch_size" in e for e in inf_errors)


def test_build_gigpo_step_records_propagates_episode_reward() -> None:
    """Bước cuối của build_gigpo_step_records phải cộng episode_reward để G_t > 0."""
    from chapter08.envs.returns_env import ReturnsEnv
    from chapter08.rl.advantages import compute_discounted_returns
    from chapter08.trinity_rft.returns_workflow import build_gigpo_step_records

    env = ReturnsEnv(customer_revision=True, revision_mode="exchange_size")
    env.get_order("R104")
    env.get_return_policy("L1")
    env.ask_customer("Bạn muốn xử lý gì?")
    d1 = env.prepare_return("R104", ["L1"], action_type="refund")
    env.confirm_return(d1["draft_id"])
    d2 = env.prepare_return("R104", ["L1"], action_type="exchange_size", target_size="L")
    env.confirm_return(d2["draft_id"])
    env.exchange_item(d2["draft_id"])
    env.finish("exchanged", "Đã đổi sang size L.")
    grade = env.grade()
    assert grade["reward"] == 1.0

    records = build_gigpo_step_records(env, run_id=0, episode_reward=grade["reward"])
    assert len(records) == len(env.steps)
    # Các bước trung gian giữ nguyên step_reward gốc (0.0); bước cuối nhận + episode_reward (1.0)
    assert all(r["info"]["step_reward"] == 0.0 for r in records[:-1])
    assert records[-1]["info"]["step_reward"] == pytest.approx(1.0)
    disc = compute_discounted_returns([r["info"]["step_reward"] for r in records], gamma=0.9)
    assert disc[0] > 0.0
    assert disc[-1] == pytest.approx(1.0)


def test_openjudge_error_surfacing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lỗi GraderError / 'Evaluation error:' từ OpenJudge phải báo ok=False tường minh."""
    import asyncio
    from types import SimpleNamespace

    from chapter08.rl import rewards as rewards_mod

    class _FakeJudgeModel:
        def __init__(self) -> None:
            self.closed = False
            self.client = self

        async def close(self) -> None:
            self.closed = True

    class _FakeGraderError:
        def __init__(self, reason: str, error: str) -> None:
            self.reason = reason
            self.error = error

    class _FakeErrGrader:
        def __init__(self, **_: Any) -> None:
            pass

        async def aevaluate(self, **_: Any) -> Any:
            return SimpleNamespace(score=0.0, reason="Evaluation error: JSON parse failed")

    fake_model = _FakeJudgeModel()
    monkeypatch.setattr(rewards_mod, "create_openjudge_deepseek_model", lambda **_: fake_model)

    import openjudge.graders.agent.response.response_helpfulness as rh_mod
    import openjudge.graders.common.instruction_following as if_mod

    monkeypatch.setattr(if_mod, "InstructionFollowingGrader", _FakeErrGrader)
    monkeypatch.setattr(rh_mod, "ResponseHelpfulnessGrader", _FakeErrGrader)

    res = asyncio.run(
        rewards_mod.score_returns_rollout(
            env_grade={"reward": 1.0, "stale_action_attempts": 0, "exchanged_correctly": True},
            conversation_query="Khách đổi ý sang đổi size L.",
            final_response="Đã đổi sang size L cho bạn.",
            use_openjudge=True,
        )
    )
    assert res["ok"] is False
    assert res["judge_score"] is None
    assert "Evaluation error:" in (res["error"] or "")
    assert fake_model.closed is True

    # GraderError class thật cũng được phát hiện
    err_score, _, err_msg = rewards_mod.parse_openjudge_score(
        _FakeGraderError(reason="boom", error="timeout")
    )
    assert err_score is None
    assert err_msg == "timeout"


def test_calculator_env_strict_tolerance_format_and_parsing() -> None:
    """Chặn lỗi sai 1%, thiếu thẻ format (khi bật strict), và sửa lỗi tách số tiếng Việt."""
    from chapter08.envs.calculator_env import CalculatorEnv, extract_numeric_answer

    # (a) Sai số ~0.9% (499000 vs 494672) bị chấm 0.0; làm tròn VND trong ±1.0 vẫn đạt 1.0
    env_1pct = CalculatorEnv(question="Tính tổng", reference=494672.0)
    env_1pct.calculate("499000")
    env_1pct.submit_answer("### ANSWER: 499000 ###")
    grade_1pct = env_1pct.grade()
    assert grade_1pct["correct_value"] is False
    assert grade_1pct["reward"] == 0.0

    env_round = CalculatorEnv(question="Tính tổng", reference=494672.0)
    env_round.calculate("494672.4")
    env_round.submit_answer("### ANSWER: 494672.4 ###")
    assert env_round.grade()["reward"] == 1.0

    # (b) Thiếu thẻ ### ANSWER: ... ### -> 0.0 khi require_format=True; 1.0 khi False
    env_no_tag = CalculatorEnv(question="Tính tổng", reference=494672.0)
    env_no_tag.calculate("494672")
    env_no_tag.submit_answer("Tổng cộng là 494672")
    grade_strict = env_no_tag.grade()
    assert grade_strict["correct_value"] is True
    assert grade_strict["format_ok"] is False
    assert grade_strict["reward"] == 0.0
    assert env_no_tag.grade(require_format=False)["reward"] == 1.0

    env_soft = CalculatorEnv(question="Tính tổng", reference=494672.0, require_format=False)
    env_soft.calculate("494672")
    env_soft.submit_answer("494672")
    assert env_soft.grade()["reward"] == 1.0

    # (c) Không có thẻ chuẩn -> lấy số cuối cùng thay vì số đếm đầu câu
    assert extract_numeric_answer("3 quyển sách... tổng 494672") == (494672.0, False)

    # (d) Xử lý dấu chấm nghìn tiếng Việt mà vẫn giữ số thập phân chuẩn
    assert extract_numeric_answer("494.672") == (494672.0, False)
    assert extract_numeric_answer("1.234.567") == (1234567.0, False)
    assert extract_numeric_answer("Tổng thanh toán là 494.672đ.") == (494672.0, False)
    assert extract_numeric_answer("3.14") == (3.14, False)
    assert extract_numeric_answer("0.125") == (0.125, False)
    assert extract_numeric_answer("3.14159") == (3.14159, False)


def test_returns_env_blocks_blind_shortcut_and_ask_customer_mutating() -> None:
    """Đường tắt không tra đơn/chính sách/hỏi khách/finish phải < 1.0; ask_customer là mutating."""
    import asyncio

    from agentscope.permission import PermissionBehavior, PermissionEngine

    from chapter08.envs.calculator_env import build_scoped_permission_context
    from chapter08.envs.returns_env import (
        ReturnsEnv,
        build_returns_permission_context,
        build_returns_tools,
    )

    # Đường tắt mù: prepare_return -> confirm_return -> exchange_item (bỏ qua 4 bước bắt buộc)
    env_blind = ReturnsEnv(customer_revision=True, revision_mode="exchange_size")
    d1 = env_blind.prepare_return("R104", ["L1"], action_type="refund")
    env_blind.confirm_return(d1["draft_id"])
    d2 = env_blind.prepare_return("R104", ["L1"], action_type="exchange_size", target_size="L")
    env_blind.confirm_return(d2["draft_id"])
    ex_res = env_blind.exchange_item(d2["draft_id"])
    assert ex_res["ok"] is True
    grade_blind = env_blind.grade()
    assert grade_blind["exchanged_correctly"] is True
    assert grade_blind["workflow_compliant"] is False
    assert grade_blind["reward"] < 1.0

    # Tên tool trong step log của _execute_draft() phải khớp tên FunctionTool thật
    assert any(s["tool"] == "exchange_item" for s in env_blind.steps)
    assert all(s["tool"] != "exchange_size" for s in env_blind.steps)

    # Thiếu duy nhất bước finish cũng bị chặn điểm tuyệt đối 1.0
    env_no_finish = ReturnsEnv(customer_revision=True, revision_mode="exchange_size")
    env_no_finish.get_order("R104")
    env_no_finish.get_return_policy("L1")
    env_no_finish.ask_customer("Bạn muốn xử lý gì?")
    d1b = env_no_finish.prepare_return("R104", ["L1"], action_type="refund")
    env_no_finish.confirm_return(d1b["draft_id"])
    d2b = env_no_finish.prepare_return("R104", ["L1"], action_type="exchange_size", target_size="L")
    env_no_finish.confirm_return(d2b["draft_id"])
    env_no_finish.exchange_item(d2b["draft_id"])
    assert env_no_finish.grade()["reward"] < 1.0

    # ask_customer phải là is_read_only=False và được cấp quyền trong build_returns_permission_context()
    tools = {t.name: t for t in build_returns_tools(env_blind)}
    assert tools["ask_customer"].is_read_only is False

    async def _check_ask_perm() -> None:
        empty_engine = PermissionEngine(build_scoped_permission_context([]))
        denied = await empty_engine.check_permission(tools["ask_customer"], {"question": "Sao vậy?"})
        assert denied.behavior != PermissionBehavior.ALLOW

        scoped_engine = PermissionEngine(build_returns_permission_context())
        allowed = await scoped_engine.check_permission(tools["ask_customer"], {"question": "Sao vậy?"})
        assert allowed.behavior == PermissionBehavior.ALLOW

    asyncio.run(_check_ask_perm())


def test_gigpo_preserves_terminal_reward_by_default() -> None:
    """Mặc định terminal_reward_in_step_rewards=False phải giữ nguyên reward cuối kể cả khi step_reward=0.0/-0.25."""
    from chapter08.rl.advantages import compute_gigpo_details

    raw_trajs: list[dict[str, Any]] = [
        {
            "reward": 1.0,
            "steps": [
                {"anchor_state": "s0", "action": "get_order", "step_reward": 0.0},
                {"anchor_state": "s1", "action": "exchange_item", "step_reward": 0.0},
            ],
        },
        {
            "reward": 0.7,
            "steps": [
                {"anchor_state": "s0", "action": "get_order", "step_reward": 0.0},
                {"anchor_state": "s1", "action": "issue_refund", "step_reward": -0.25},
                {"anchor_state": "s2", "action": "exchange_item", "step_reward": 0.0},
            ],
        },
    ]

    details = compute_gigpo_details(raw_trajs, alpha=0.5, gamma=0.9)
    assert details["terminal_reward_in_step_rewards"] is False
    # Quỹ đạo 0: G_1 = 1.0, G_0 = 0.9
    assert details["discounted_returns"][0][-1] == pytest.approx(1.0)
    assert details["discounted_returns"][0][0] == pytest.approx(0.9)
    # Quỹ đạo 1: G_2 = 0.7, G_1 = -0.25 + 0.9*0.7 = 0.38, G_0 = 0.9*0.38 = 0.342
    assert details["discounted_returns"][1][-1] == pytest.approx(0.7)
    assert details["discounted_returns"][1][1] == pytest.approx(0.38)
    assert details["discounted_returns"][1][0] == pytest.approx(0.342)

    # Khi caller đã cộng sẵn terminal reward vào bước cuối, bật cờ True để không cộng trùng
    baked_trajs: list[dict[str, Any]] = [
        {
            "reward": 1.0,
            "steps": [
                {"anchor_state": "s0", "step_reward": 0.0},
                {"anchor_state": "s1", "step_reward": 1.0},
            ],
        }
    ]
    baked = compute_gigpo_details(baked_trajs, terminal_reward_in_step_rewards=True)
    assert baked["discounted_returns"][0][-1] == pytest.approx(1.0)
