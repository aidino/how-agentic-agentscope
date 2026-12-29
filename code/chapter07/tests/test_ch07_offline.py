"""Offline deterministic tests cho Chương 7 — Agent Tự tiến hóa (Mini Town)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatResponse
from agentscope.permission import PermissionBehavior, PermissionContext, PermissionEngine, PermissionMode
from agentscope.skill import LocalSkillLoader
from agentscope.state import AgentState
from agentscope.tool import ToolResponse, Toolkit

from shared.trace_view import TraceSummary

CHAPTER07_DIR = Path(__file__).resolve().parents[1]


def _make_sample_trace(*, final_text: str = "Bị từ chối vì tổng công suất 42W > 40W.") -> TraceSummary:
    return TraceSummary(
        turns=2,
        tool_calls=["submit_plan"],
        input_tokens=320,
        output_tokens=110,
        cache_hit_tokens=0,
        cache_miss_tokens=320,
        elapsed_ms=250.0,
        final_text=final_text,
        events=["reply_start", "model_call_end", "tool_call_start", "reply_end"],
    )


def test_mini_town_env_deterministic_rules_and_scoring() -> None:
    """Kiểm tra bước đi hợp lệ/không hợp lệ, quy tắc ẩn và hàm evaluate() xác định."""
    from chapter07.town.env import MiniTownEnv

    env = MiniTownEnv()
    obs = env.reset("riverbank_relay")
    assert obs["scenario_id"] == "riverbank_relay"
    assert obs["venue_name"]

    # Chưa nộp phương án -> evaluate() phải trả False, 0.0
    passed0, score0, reason0 = env.evaluate()
    assert passed0 is False
    assert score0 == 0.0
    assert "submit_plan" in reason0

    # Hành động không hợp lệ bị từ chối rõ ràng
    bad = env.step("teleport_to_moon", {})
    assert bad["ok"] is False
    assert "không hợp lệ" in bad["error"].lower()

    # Thiếu trường bắt buộc KHÔNG được tự mặc định về 0
    missing = env.step("preview_plan", {"chairs": 4, "speakers": 1, "volume": 2})
    assert missing["ok"] is False
    assert any("lanterns" in err for err in missing["errors"])

    # Vượt công suất (6*2 + 1*30 = 42W > 40W ở Bờ sông) -> thất bại
    over_obs = env.step(
        "submit_plan",
        {"lanterns": 6, "chairs": 4, "speakers": 1, "volume": 2},
    )
    assert over_obs["ok"] is False
    assert over_obs["total_power_w"] == 42
    passed_fail, score_fail, _ = env.evaluate()
    assert passed_fail is False
    assert 0.0 <= score_fail < 0.8

    # Đọc thông tin địa điểm + kho, rồi nộp đúng biên 40W (5*2 + 1*30 = 40W == 40W) -> PASS
    env2 = MiniTownEnv()
    env2.reset("riverbank_relay")
    venue = env2.step("inspect_venue", {})
    inv = env2.step("inspect_inventory", {})
    assert venue["ok"] is True and venue["power_limit_w"] == 40
    assert inv["ok"] is True and inv["inventory"]["lantern"] == 6

    ok_obs = env2.step(
        "submit_plan",
        {"lanterns": 5, "chairs": 4, "speakers": 1, "volume": 2},
    )
    assert ok_obs["ok"] is True
    assert ok_obs["total_power_w"] == 40
    passed_ok, score_ok, _ = env2.evaluate()
    assert passed_ok is True
    assert score_ok == 1.0

    # Kịch bản thư viện yên tĩnh cấm loa (max_speakers=0, max_volume=0)
    lib = MiniTownEnv()
    lib.reset("library_quiet")
    noisy = lib.step("submit_plan", {"lanterns": 4, "chairs": 6, "speakers": 1, "volume": 0})
    assert noisy["ok"] is False
    quiet = lib.step("submit_plan", {"lanterns": 4, "chairs": 6, "speakers": 0, "volume": 0})
    assert quiet["ok"] is True
    assert lib.evaluate()[0] is True


def test_candidate_archive_prevents_regression(tmp_path: Path) -> None:
    """Ghi 3 phiên bản điểm [0.4, 0.9, 0.6] -> select_best() luôn giữ 0.9 và hỗ trợ rollback."""
    from chapter07.evolution.candidate_archive import CandidateArchive

    archive = CandidateArchive(tmp_path / "archive")
    r1 = archive.record_candidate("v1", "skill v1", 0.4, "Baseline ban đầu")
    r2 = archive.record_candidate("v2", "skill v2", 0.9, "Bản tiến hóa tốt nhất", parent_id="v1")
    r3 = archive.record_candidate("v3", "skill v3", 0.6, "Bản thử bị suy thoái", parent_id="v2")

    assert r1.score == 0.4 and r2.score == 0.9 and r3.score == 0.6
    # Anti-regression: bản active tự động giữ v2 (0.9), không hạ xuống v3 (0.6)
    best = archive.select_best()
    assert best.version_id == "v2"
    assert best.score == 0.9
    assert archive.get_active().version_id == "v2"

    # Rollback tường minh về v1, dữ liệu ứng viên v2 & v3 vẫn được giữ nguyên
    rolled = archive.rollback("v1")
    assert rolled.version_id == "v1"
    assert archive.get_active().version_id == "v1"
    assert archive.select_best().version_id == "v2"
    assert len(archive.list_candidates()) == 3

    # Nạp lại từ đĩa vẫn bảo toàn trạng thái
    reloaded = CandidateArchive(tmp_path / "archive")
    assert reloaded.get_active().version_id == "v1"
    assert reloaded.select_best().version_id == "v2"

    # Chặn trùng version_id và path traversal
    with pytest.raises(ValueError):
        archive.record_candidate("v2", "overwrite", 1.0, "không được phép")
    with pytest.raises(ValueError):
        archive.record_candidate("../escape", "bad", 0.5, "traversal")
    with pytest.raises(KeyError):
        archive.rollback("does-not-exist")


@pytest.mark.asyncio
async def test_hot_reload_skill_loader_picks_up_evolved_skill(tmp_path: Path) -> None:
    """Ghi SKILL.md mới vào thư mục tạm -> LocalSkillLoader nạp ngay không cần sửa code lõi."""
    skills_dir = tmp_path / "skills"
    skill_md = skills_dir / "mini-town-planner" / "SKILL.md"
    skill_md.parent.mkdir(parents=True, exist_ok=True)
    skill_md.write_text(
        "---\n"
        "name: mini-town-planner\n"
        "description: Phiên bản v1 sơ khai cho Thị trấn Đèn Lồng.\n"
        "---\n\n"
        "# Mini Town v1\n\n"
        "Chỉ nhắc kiểm tra loa.\n",
        encoding="utf-8",
    )

    loader = LocalSkillLoader(str(skills_dir), scan_subdir=True)
    toolkit = Toolkit(skills_or_loaders=[loader])

    v1_prompt = await toolkit.get_skill_instructions([])
    assert v1_prompt is not None and "mini-town-planner" in v1_prompt

    async def _read_skill() -> str:
        state = AgentState(session_id="hot-reload-test")
        call = ToolCallBlock(
            id="call_skill",
            name="Skill",
            input=json.dumps({"skill": "mini-town-planner"}),
        )
        last: ToolResponse | None = None
        async for item in toolkit.call_tool(call, state):
            if isinstance(item, ToolResponse):
                last = item
        assert last is not None
        return last.content[0].text

    body_v1 = await _read_skill()
    assert "Chỉ nhắc kiểm tra loa." in body_v1

    # Tiến hóa SKILL.md bằng evolve_skill_from_failure với fake ChatModel
    from chapter07.evolution.skill_evolver import evolve_skill_from_failure

    class _FakeModel:
        async def __call__(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            return ChatResponse(
                content=[
                    TextBlock(
                        text=(
                            "---\n"
                            "name: mini-town-planner\n"
                            "description: Phiên bản v2 đã bổ sung kiểm tra tổng công suất đèn và loa.\n"
                            "---\n\n"
                            "# Mini Town v2\n\n"
                            "1. Bắt buộc gọi `inspect_venue` và `inspect_inventory` trước.\n"
                            "2. Tính đủ `lanterns * 2 + speakers * 30 + overhead_w <= power_limit_w`.\n"
                        )
                    )
                ],
                is_last=True,
            )

    out_path = await evolve_skill_from_failure(
        _make_sample_trace(),
        skill_md,
        model=_FakeModel(),  # type: ignore[arg-type]
    )
    assert out_path == skill_md

    # Cùng LocalSkillLoader + cùng Toolkit phải tự nạp lại phiên bản v2 mà không dựng lại agent!
    v2_prompt = await toolkit.get_skill_instructions([])
    assert v2_prompt is not None and "v2" in v2_prompt
    body_v2 = await _read_skill()
    assert "inspect_venue" in body_v2
    assert "overhead_w" in body_v2
    assert "Chỉ nhắc kiểm tra loa." not in body_v2


def test_program_evolver_rejects_buggy_and_unsafe_code_accepts_fixed_code() -> None:
    """Verifier chương trình phải bắt lỗi code cũ, chặn AST nguy hiểm và pass bản vá đúng."""
    from chapter07.evolution.program_evolver import (
        BUGGY_CHECKER_CODE,
        REFERENCE_FIXED_CHECKER_CODE,
        run_checker_verification,
        validate_candidate_ast,
    )

    buggy = run_checker_verification(BUGGY_CHECKER_CODE)
    assert buggy["passed"] is False
    assert buggy["passed_count"] < buggy["total_count"]
    assert any(
        name in buggy["failed_tests"]
        for name in ("exact_boundary_40w", "over_boundary_39w", "missing_lanterns_field", "overhead_power_trap")
    )

    unsafe_ok, unsafe_errs = validate_candidate_ast("import os\ndef check_town_plan(plan, venue, inventory):\n    return {'ok': True, 'errors': [], 'total_power_w': 0}\n")
    assert unsafe_ok is False
    assert unsafe_errs

    unsafe_res = run_checker_verification("import subprocess\ndef check_town_plan(plan, venue, inventory):\n    return {'ok': True, 'errors': [], 'total_power_w': 0}\n")
    assert unsafe_res["passed"] is False
    assert unsafe_res["ast_errors"]

    fixed = run_checker_verification(REFERENCE_FIXED_CHECKER_CODE)
    assert fixed["passed"] is True
    assert fixed["passed_count"] == fixed["total_count"]
    assert fixed["score"] == 1.0


@pytest.mark.asyncio
async def test_openjudge_error_surfacing_and_client_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lỗi GraderError / 'Evaluation error:' phải nổi rõ ok=False, error!=None và đóng AsyncOpenAI."""
    from openjudge.graders.common import correctness, instruction_following

    from chapter07.evolution import program_evolver

    closed = {"count": 0}

    class _FakeClient:
        async def close(self) -> None:
            closed["count"] += 1

    class _FakeJudgeModel:
        def __init__(self) -> None:
            self.client = _FakeClient()

    class _FakeInstGrader:
        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

        async def aevaluate(self, **kwargs):  # type: ignore[no-untyped-def]
            return SimpleNamespace(score=0.0, reason="Evaluation error: simulated API failure", error=None)

    class _FakeGraderError:
        def __init__(self, reason: str) -> None:
            self.score = 0.0
            self.reason = reason
            self.error = "rate limit"

    class _FakeCorrectGrader:
        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

        async def aevaluate(self, **kwargs):  # type: ignore[no-untyped-def]
            return _FakeGraderError("OpenJudge error")

    monkeypatch.setattr(program_evolver, "create_openjudge_deepseek_model", lambda **kwargs: _FakeJudgeModel())
    monkeypatch.setattr(instruction_following, "InstructionFollowingGrader", _FakeInstGrader)
    monkeypatch.setattr(correctness, "CorrectnessGrader", _FakeCorrectGrader)

    report = await program_evolver.evaluate_candidate_with_openjudge(
        task_prompt="Sắp xếp đèn lồng Bờ sông",
        candidate_text="# Mini Town\n\nKiểm tra công suất.",
        env_score=0.9,
        use_llm_judge=True,
    )
    assert report["ok"] is False
    assert report["error"] is not None and "simulated API failure" in report["error"]
    assert report["combined_score"] is None
    assert closed["count"] == 1
    assert "openjudge.graders.text.similarity" not in sys.modules


@pytest.mark.asyncio
async def test_scoped_permission_context_and_default_outputs_path(tmp_path: Path) -> None:
    """Mọi tool ghi/chạy subprocess phải is_read_only=False và mặc định lưu dưới outputs/."""
    from agentscope.message import ToolResultState
    from agentscope.tool import FunctionTool

    from chapter07.evolution.candidate_archive import DEFAULT_ARCHIVE_DIR
    from chapter07.evolution.program_evolver import (
        DEFAULT_PROGRAM_OUTPUT_DIR,
        build_program_repair_tools,
    )
    from chapter07.evolution.skill_evolver import DEFAULT_REME_WORKSPACE_DIR, DEFAULT_SKILLS_DIR
    from chapter07.town.env import MiniTownEnv, build_scoped_permission_context, build_town_tools

    outputs_root = (CHAPTER07_DIR / "outputs").resolve()
    data_root = (CHAPTER07_DIR / "data").resolve()
    for p in (DEFAULT_ARCHIVE_DIR, DEFAULT_PROGRAM_OUTPUT_DIR, DEFAULT_SKILLS_DIR, DEFAULT_REME_WORKSPACE_DIR):
        resolved = p.resolve()
        assert resolved.is_relative_to(outputs_root), f"{resolved} phải nằm trong {outputs_root}"
        assert not resolved.is_relative_to(data_root), f"{resolved} không được nằm trong {data_root}"

    env = MiniTownEnv()
    env.reset("plaza_trial")
    town_tools = {t.name: t for t in build_town_tools(env)}
    assert town_tools["inspect_venue"].is_read_only is True
    assert town_tools["inspect_inventory"].is_read_only is True
    assert town_tools["preview_plan"].is_read_only is False
    assert town_tools["submit_plan"].is_read_only is False

    target_py = tmp_path / "checker.py"
    target_py.write_text("# init\n", encoding="utf-8")
    prog_tools = {t.name: t for t in build_program_repair_tools(target_py)}
    assert prog_tools["read_checker_code"].is_read_only is True
    assert prog_tools["write_checker_code"].is_read_only is False
    assert prog_tools["run_checker_tests"].is_read_only is False

    async def delete_everything() -> None:
        return None

    other_tool = FunctionTool(delete_everything, is_read_only=False)
    empty_engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
    assert (await empty_engine.check_permission(town_tools["submit_plan"], {})).behavior == PermissionBehavior.ASK
    assert (await empty_engine.check_permission(prog_tools["run_checker_tests"], {})).behavior == PermissionBehavior.ASK

    scoped_engine = PermissionEngine(
        build_scoped_permission_context(["preview_plan", "submit_plan", "write_checker_code", "run_checker_tests"])
    )
    assert (await scoped_engine.check_permission(town_tools["submit_plan"], {})).behavior == PermissionBehavior.ALLOW
    assert (await scoped_engine.check_permission(prog_tools["run_checker_tests"], {})).behavior == PermissionBehavior.ALLOW
    assert (await scoped_engine.check_permission(other_tool, {})).behavior == PermissionBehavior.ASK
    assert ToolResultState.SUCCESS is not None


def test_prepare_buggy_checker_creates_missing_output_dir(tmp_path: Path) -> None:
    """`prepare_buggy_checker()` phải tự tạo thư mục đầu ra chưa tồn tại trên bản checkout sạch."""
    from chapter07.evolution.main import prepare_buggy_checker
    from chapter07.evolution.program_evolver import BUGGY_CHECKER_CODE

    fresh_dir = tmp_path / "clean_checkout" / "outputs" / "program_evolution"
    assert not fresh_dir.exists()
    target = prepare_buggy_checker(fresh_dir)
    assert target.is_file()
    assert target.parent == fresh_dir
    assert target.read_text(encoding="utf-8") == BUGGY_CHECKER_CODE


@pytest.mark.asyncio
async def test_reme_helpers_always_close_middleware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`record_lesson_to_reme` và `recall_lessons_from_reme` luôn gọi `await mw.close()`, kể cả khi lỗi."""
    from chapter07.evolution import skill_evolver

    events: list[str] = []

    class _SpyMiddleware:
        async def close(self) -> None:
            events.append("close")

    def _make_mw(**kwargs):  # type: ignore[no-untyped-def]
        events.append("create")
        return _SpyMiddleware()

    async def _ok_write(mw, **kwargs):  # type: ignore[no-untyped-def]
        events.append("write")
        return {"ok": True}

    async def _fail_search(mw, query, **kwargs):  # type: ignore[no-untyped-def]
        events.append("search")
        raise RuntimeError("boom")

    monkeypatch.setattr(skill_evolver, "create_reme_middleware", _make_mw)
    monkeypatch.setattr(skill_evolver, "write_reme_daily_card", _ok_write)
    monkeypatch.setattr(skill_evolver, "search_reme_memories", _fail_search)

    res = await skill_evolver.record_lesson_to_reme(
        tmp_path / "reme",
        name="lesson-1",
        description="desc",
        session_id="s1",
        content="body",
        date="2026-12-29",
        use_local_embedding=False,
    )
    assert res == {"ok": True}
    assert events == ["create", "write", "close"]

    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        await skill_evolver.recall_lessons_from_reme(
            "query",
            workspace_dir=tmp_path / "reme",
            use_local_embedding=False,
        )
    assert events == ["create", "search", "close"]


@pytest.mark.asyncio
async def test_openjudge_model_env_path_and_reflector_prompt_hygiene(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`create_openjudge_deepseek_model` phải tôn trọng `DEEPSEEK_MODEL` từ `env_path`; reflector không lộ luật ẩn."""
    from openjudge.models import openai_chat_model

    from chapter07.evolution.program_evolver import create_openjudge_deepseek_model
    from chapter07.evolution.skill_evolver import evolve_skill_from_failure

    env_file = tmp_path / "custom.env"
    env_file.write_text(
        "DEEPSEEK_API_KEY=sk-test-local-only\n"
        "DEEPSEEK_MODEL=deepseek-custom-env\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-os-env")

    captured: dict[str, object] = {}

    class _DummyOpenAIModel:
        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            captured.update(kwargs)

    monkeypatch.setattr(openai_chat_model, "OpenAIChatModel", _DummyOpenAIModel)

    create_openjudge_deepseek_model(env_path=env_file)
    assert captured["model"] == "deepseek-custom-env"

    # Reflector prompt phải dựa trên nguyên lý + bằng chứng từ trace, KHÔNG hard-code luật ẩn.
    seen_prompts: list[str] = []

    class _CaptureModel:
        async def __call__(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            seen_prompts.append(messages[0].get_text_content())
            return ChatResponse(
                content=[
                    TextBlock(
                        text=(
                            "---\n"
                            "name: mini-town-planner\n"
                            "description: Chỉ rút ra từ trace.\n"
                            "---\n\n"
                            "# Quy trình\n\n"
                            "Đọc lỗi thực tế trước khi gửi lại.\n"
                        )
                    )
                ],
                is_last=True,
            )

    out_md = tmp_path / "skills" / "mini-town-planner" / "SKILL.md"
    await evolve_skill_from_failure(
        _make_sample_trace(final_text="Thiếu trường xác nhận."),
        out_md,
        model=_CaptureModel(),  # type: ignore[arg-type]
    )
    prompt_text = seen_prompts[0]
    for spoiler in ("overhead_w", "scope: library", "== power_limit_w", "unit_power_w.lantern", "max_speakers"):
        assert spoiler not in prompt_text, f"Reflector prompt không được hard-code '{spoiler}'"


def test_program_evolver_subprocess_sanitizes_env_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subprocess checker phải lọc secret khỏi env, áp rlimit CPU/RAM và bắt JSON hỏng."""
    from chapter07.evolution import program_evolver

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-must-not-leak-to-checker")

    probe_runner = (
        "import json, os\n"
        "leaked = 'DEEPSEEK_API_KEY' in os.environ\n"
        "try:\n"
        "    import resource\n"
        "    as_soft, _ = resource.getrlimit(resource.RLIMIT_AS)\n"
        "    cpu_soft, _ = resource.getrlimit(resource.RLIMIT_CPU)\n"
        "    limits_ok = (0 < as_soft <= 512 * 1024 * 1024) and (0 < cpu_soft <= 5)\n"
        "except ImportError:\n"
        "    limits_ok = True\n"
        "ok = (not leaked) and limits_ok\n"
        "print(json.dumps({\n"
        "    'passed_count': 1 if ok else 0,\n"
        "    'total_count': 1,\n"
        "    'failed_tests': [] if ok else [f'leaked={leaked},limits_ok={limits_ok}'],\n"
        "    'failures': [] if ok else [f'leaked={leaked},limits_ok={limits_ok}'],\n"
        "}))\n"
    )
    monkeypatch.setattr(program_evolver, "_SUBPROCESS_RUNNER", probe_runner)
    res = program_evolver.run_checker_verification(
        "def check_town_plan(plan, venue, inventory):\n"
        "    return {'ok': True, 'errors': [], 'total_power_w': 0}\n"
    )
    assert res["passed"] is True, res["failures"]

    # Subprocess in stdout không phải JSON hợp lệ phải được bắt gọn thay vì ném JSONDecodeError.
    monkeypatch.setattr(program_evolver, "_SUBPROCESS_RUNNER", "print('not valid json')")
    bad_json = program_evolver.run_checker_verification(
        "def check_town_plan(plan, venue, inventory):\n"
        "    return {'ok': True, 'errors': [], 'total_power_w': 0}\n"
    )
    assert bad_json["passed"] is False
    assert bad_json["score"] == 0.0
    assert any("JSON" in msg for msg in bad_json["failures"])


def test_validate_candidate_ast_rejects_nested_check_town_plan() -> None:
    """`def check_town_plan` lồng trong hàm khác phải bị từ chối ở bước AST top-level."""
    from chapter07.evolution.program_evolver import (
        run_checker_verification,
        validate_candidate_ast,
    )

    nested_src = (
        "def outer():\n"
        "    def check_town_plan(plan, venue, inventory):\n"
        "        return {'ok': True, 'errors': [], 'total_power_w': 0}\n"
        "    return check_town_plan\n"
    )
    ok, errs = validate_candidate_ast(nested_src)
    assert ok is False
    assert any("top-level" in e for e in errs)

    res = run_checker_verification(nested_src)
    assert res["passed"] is False
    assert res["ast_errors"]


@pytest.mark.asyncio
async def test_create_town_agent_registers_reme_tools() -> None:
    """Khi truyền `reme_middleware`, `create_town_agent()` phải đăng ký `list_tools()` vào `Toolkit`."""
    from agentscope.middleware import MiddlewareBase
    from agentscope.tool import FunctionTool

    from chapter07.evolution.skill_evolver import create_town_agent
    from chapter07.town.env import MiniTownEnv

    async def memory_search(query: str) -> str:
        """Tìm kiếm ký ức giả lập cho test offline."""
        return f"hit:{query}"

    class _DummyReMeMiddleware(MiddlewareBase):
        async def list_tools(self) -> list[FunctionTool]:
            return [FunctionTool(memory_search, is_read_only=True)]

    env = MiniTownEnv()
    env.reset("plaza_trial")
    agent, _ = await create_town_agent(
        env,
        model=object(),  # type: ignore[arg-type]
        reme_middleware=_DummyReMeMiddleware(),  # type: ignore[arg-type]
    )
    registered = await agent.toolkit.get_tool("memory_search")
    assert registered is not None
    assert registered.name == "memory_search"


def test_candidate_archive_post_rollback_gate_and_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sau `rollback('v1')` khi `v2=0.9` tồn tại, `v4=0.5` KHÔNG được auto-promote; lỗi I/O không làm bẩn state."""
    from chapter07.evolution import candidate_archive
    from chapter07.evolution.candidate_archive import CandidateArchive

    archive = CandidateArchive(tmp_path / "archive")
    archive.record_candidate("v1", "skill v1", 0.4, "Baseline")
    archive.record_candidate("v2", "skill v2", 0.9, "Đỉnh lịch sử", parent_id="v1")
    archive.rollback("v1")
    assert archive.get_active().version_id == "v1"
    assert archive.pinned_by_rollback is True

    # v4 (0.5) cao hơn v1 (0.4) nhưng yếu hơn đỉnh v2 (0.9) -> KHÔNG tự promote!
    archive.record_candidate("v4", "skill v4", 0.5, "Ứng viên yếu hơn đỉnh", parent_id="v1")
    assert archive.get_active().version_id == "v1"
    assert archive.pinned_by_rollback is True

    reloaded = CandidateArchive(tmp_path / "archive")
    assert reloaded.get_active().version_id == "v1"
    assert reloaded.pinned_by_rollback is True

    # v5 (0.95) vượt ngặt đỉnh lịch sử 0.9 -> gỡ ghim rollback và tự promote.
    reloaded.record_candidate("v5", "skill v5", 0.95, "Vượt đỉnh lịch sử", parent_id="v2")
    assert reloaded.get_active().version_id == "v5"
    assert reloaded.pinned_by_rollback is False

    # Giả lập lỗi ghi artifact -> từ chối trước khi đột biến _records/_order.
    orig_write = candidate_archive._atomic_write_text

    def _fail_artifact(path: Path, text: str) -> None:
        if path.name == "v6_fail.txt":
            raise OSError("disk full")
        orig_write(path, text)

    monkeypatch.setattr(candidate_archive, "_atomic_write_text", _fail_artifact)
    with pytest.raises(OSError, match="disk full"):
        reloaded.record_candidate("v6_fail", "bad write", 0.99, "Lỗi I/O")
    assert len(reloaded.list_candidates()) == 4
    with pytest.raises(KeyError):
        reloaded.get("v6_fail")
    assert reloaded.get_active().version_id == "v5"
