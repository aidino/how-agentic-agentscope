"""Kiểm thử offline (0 LLM token) cho Chương 6 — Cộng tác Đa Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncGenerator

import pytest

from agentscope.event import ReplyEndEvent
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import Msg, TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.model._model_response import FinishedReason
from agentscope.permission import PermissionBehavior, PermissionContext, PermissionMode
from agentscope.sop import SOP, SOPPhase, SOPEngine

CHAPTER06_DIR = Path(__file__).resolve().parents[1]
BRIEF_PATH = CHAPTER06_DIR / "data" / "briefs" / "async_rate_limiter.md"


class _ScriptedModel(ChatModelBase):
    """Model giả lập tất định để kiểm thử TeamPipeline / SOPEngine không tốn token."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.model = "scripted-offline-model"
        self.stream = False
        self.model_config = None
        self.parameters = None
        self.max_continuations = 0
        self.context_size = 64000
        self.formatter = OpenAIChatFormatter()

    async def __call__(
        self,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        structured_model: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        if self._idx >= len(self._responses):
            return ChatResponse(content=[TextBlock(text="done")], is_last=True, usage=None)
        resp = self._responses[self._idx]
        self._idx += 1
        return resp

    async def _call_api(
        self,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        return await self(messages, tools=tools, tool_choice=tool_choice, **kwargs)

    async def generate_structured_output(
        self,
        messages: list[Msg],
        structured_model: Any,
        **kwargs: Any,
    ) -> ChatResponse:
        resp = await self(messages, structured_model=structured_model, **kwargs)
        return resp


def test_team_pipeline_registers_isolated_members(tmp_path: Path) -> None:
    """Xác nhận TeamPipeline đăng ký đủ TeamMember, reset_members=True và tool TeamAssign."""
    from chapter06.studio.team_workflow import build_editorial_team

    stub = _ScriptedModel([])
    team = build_editorial_team(tmp_path, model=stub)

    assert team.leader.name == "EditorInChief"
    assert set(team.members.keys()) == {"Researcher", "EngineerWriter", "Reviewer"}
    assert team.reset_members is True
    assert team._assign_tool.name == "TeamAssign"
    assert team._assign_tool.is_external_tool is True

    member_enum = team._assign_tool.input_schema["properties"]["member"]["enum"]
    assert set(member_enum) == {"Researcher", "EngineerWriter", "Reviewer"}

    # Mọi agent có write tool đều phải có explicit allow_rules dưới PermissionMode.DEFAULT
    writer = team.members["EngineerWriter"].agent
    pctx = writer.state.permission_context
    assert pctx.mode is PermissionMode.DEFAULT
    assert "write_workspace_file" in pctx.allow_rules
    assert any(
        r.behavior is PermissionBehavior.ALLOW
        for r in pctx.allow_rules["write_workspace_file"]
    )


@pytest.mark.asyncio
async def test_team_pipeline_resets_member_context_across_replies(tmp_path: Path) -> None:
    """Chạy 1 lượt TeamPipeline qua model giả lập để kiểm chứng đăng ký TeamAssign và reset member."""
    from chapter06.studio.team_workflow import build_editorial_team

    leader_model = _ScriptedModel(
        [
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="call_1",
                        name="TeamAssign",
                        input=json.dumps(
                            {"member": "Researcher", "prompt": "Tóm tắt nguyên lý token bucket."}
                        ),
                    ),
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
            ChatResponse(
                content=[TextBlock(text="Đã hoàn thành điều phối.")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        ]
    )
    researcher_model = _ScriptedModel(
        [
            ChatResponse(
                content=[TextBlock(text="Ghi chú nghiên cứu nội bộ.")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            )
        ]
    )
    team = build_editorial_team(
        tmp_path,
        model=leader_model,
        member_models={"Researcher": researcher_model},
    )

    events = [
        evt
        async for evt in team.reply_stream(
            UserMsg(name="user", content="Hãy nhờ Researcher tóm tắt token bucket.")
        )
    ]
    assert any(isinstance(e, ReplyEndEvent) for e in events)
    assert await team.leader.toolkit.get_tool("TeamAssign") is not None
    # Sau khi leader kết thúc lượt, reset_members=True phải xóa context của member
    assert team.members["Researcher"].agent.state.context == []
    assert team.members["Researcher"].agent.state.summary == ""


def test_reconciler_detects_doc_code_mismatch(tmp_path: Path) -> None:
    """Doc ghi `limit_calls` nhưng code định nghĩa `rate_limit` -> bắt đúng sai lệch."""
    from chapter06.studio.reconciler import reconcile_artifacts

    doc_bad = tmp_path / "article_bad.md"
    code_file = tmp_path / "rate_limiter.py"

    code_file.write_text(
        '''"""Module mẫu."""


def _refill() -> None:
    """Helper nội bộ."""


def rate_limit(max_calls: int) -> bool:
    _refill()
    return max_calls > 0


if __name__ == "__main__":
    assert rate_limit(1) is True
    print("OK")
''',
        encoding="utf-8",
    )
    doc_bad.write_text(
        """# Hướng dẫn

Để giới hạn lưu lượng, gọi hàm `limit_calls(5)` trước khi gửi request.

```python
from rate_limiter import limit_calls
print(limit_calls(5))
```
""",
        encoding="utf-8",
    )

    bad_report = reconcile_artifacts(doc_bad, code_file, run_code_check=True)
    assert bad_report["ok"] is False
    assert "limit_calls" in bad_report["missing_in_code"]
    assert bad_report["runtime_ok"] is True
    assert len(bad_report["code_sha256"]) == 64

    # Phiên bản khớp (kèm tham chiếu stdlib `asyncio.Lock()`, `time.time()` và helper `_refill()` không gây false positive)
    doc_good = tmp_path / "article_good.md"
    doc_good.write_text(
        """# Hướng dẫn

Để giới hạn lưu lượng, gọi hàm `rate_limit(5)` trước khi gửi request.
Bên trong hàm có gọi `_refill()`. Trong môi trường bất đồng bộ, dùng `asyncio.Lock()` và tránh `time.time()`.

```python
from rate_limiter import rate_limit
print(rate_limit(5))
```
""",
        encoding="utf-8",
    )
    good_report = reconcile_artifacts(doc_good, code_file, run_code_check=True)
    assert good_report["ok"] is True
    assert good_report["missing_in_code"] == []
    assert good_report["code_symbols"] == ["rate_limit"]
    assert good_report["doc_sha256"] != bad_report["doc_sha256"]


@pytest.mark.asyncio
async def test_sop_milestone_gate_blocks_incomplete_step(tmp_path: Path) -> None:
    """Milestone chưa đạt điều kiện kiểm chứng không cho nhảy sang bước tiếp theo."""
    from chapter06.studio.sop_workflow import MilestoneGateStep

    executed_steps: list[str] = []

    def incomplete_work(inputs: Any, state: Any) -> str:
        executed_steps.append("draft")
        return "Bản nháp thiếu code thực thi"

    def always_fail_missing_code(submission_text: str) -> tuple[bool, str]:
        if "```python" not in submission_text:
            return False, "Thiếu đoạn mã Python thực thi (```python ... ```)."
        return True, "Đạt yêu cầu."

    def finalize_work(inputs: Any, state: Any) -> str:
        executed_steps.append("finalize")
        return "Đã xuất bản"

    step1 = MilestoneGateStep(
        subject="DraftAndCode",
        description="Phải nộp bản nháp có đoạn mã Python.",
        producer=incomplete_work,
        checker=always_fail_missing_code,
        max_attempts=2,
    )
    step2 = MilestoneGateStep(
        subject="Finalize",
        description="Xuất bản sản phẩm cuối.",
        producer=finalize_work,
        checker=lambda text: (True, "OK"),
        max_attempts=1,
    )
    engine = SOPEngine(SOP(name="test-editorial", steps=[step1, step2]))
    events = [
        evt
        async for evt in engine.reply_stream(UserMsg(name="user", content="Bắt đầu"))
    ]

    assert engine.phase is SOPPhase.FAILED
    assert engine.state.steps[0].phase is SOPPhase.FAILED
    assert len(engine.state.steps[0].verifications) == 2
    assert engine.state.steps[0].submission is None
    # Bước 2 tuyệt đối KHÔNG được phép chạy khi bước 1 fail
    assert engine.state.steps[1].phase is SOPPhase.PENDING
    assert "finalize" not in executed_steps
    assert executed_steps == ["draft", "draft"]
    assert any(getattr(e, "name", None) == "SOP_STEP_ENDED" for e in events)


def test_critic_surfaces_grader_errors_instead_of_zero() -> None:
    """Không âm thầm biến GraderError hoặc 'Evaluation error:' thành điểm 0.0."""
    from openjudge.graders.base_grader import GraderError, GraderScore

    from chapter06.studio.critic import parse_openjudge_score

    err_obj = GraderError(name="completeness", error="HTTP 429 rate limit", reason="Evaluation error: HTTP 429")
    score, reason, err = parse_openjudge_score(err_obj)
    assert score is None
    assert err is not None
    assert "429" in err

    swallowed_obj = GraderScore(
        name="instruction_following",
        score=0.0,
        reason="Evaluation error: invalid JSON payload",
    )
    score2, reason2, err2 = parse_openjudge_score(swallowed_obj)
    assert score2 is None
    assert err2 is not None
    assert "invalid JSON" in err2

    ok_obj = GraderScore(name="completeness", score=4.0, reason="Đầy đủ ý chính.")
    score3, reason3, err3 = parse_openjudge_score(ok_obj)
    assert score3 == 4.0
    assert err3 is None
    assert "Đầy đủ" in reason3


@pytest.mark.asyncio
async def test_critic_offline_penalizes_missing_code_example() -> None:
    """Chấm offline bằng OpenJudge SyntaxCheckGrader/CodeStyleGrader phạt bản nháp thiếu ví dụ."""
    from chapter06.studio.critic import evaluate_editorial_draft

    brief = BRIEF_PATH.read_text(encoding="utf-8")
    weak_draft = "# Token Bucket\n\nToken bucket là thuật toán giới hạn tốc độ đơn giản.\n"
    strong_draft = """# Token Bucket Async Rate Limiter

## Bài toán thực tế
Khi gọi API bất đồng bộ, dùng `time.sleep` sẽ chặn event loop.

## Nguyên lý Token Bucket
Bucket có dung lượng `capacity` và tốc độ nạp `rate` token/giây dựa trên `time.monotonic()`.

## Ví dụ sử dụng
```python
import asyncio
import time


class AsyncTokenBucketRateLimiter:
    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.updated_at = time.monotonic()

    def try_acquire(self, tokens: float = 1.0) -> bool:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated_at) * self.rate)
        self.updated_at = now
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False


async def main() -> None:
    limiter = AsyncTokenBucketRateLimiter(rate=2.0, capacity=2.0)
    print(limiter.try_acquire())


if __name__ == "__main__":
    asyncio.run(main())
```

## Edge cases
Tránh `tokens > capacity` gây deadlock, luôn dùng `time.monotonic()` và `asyncio.Lock()`.
"""
    weak_eval = await evaluate_editorial_draft(brief, weak_draft, use_llm_judge=False)
    strong_eval = await evaluate_editorial_draft(brief, strong_draft, use_llm_judge=False)

    assert weak_eval["ok"] is True
    assert strong_eval["ok"] is True
    assert strong_eval["overall_score"] > weak_eval["overall_score"]
    assert weak_eval["checks"]["has_code_example"] is False
    assert strong_eval["checks"]["has_code_example"] is True


def test_default_workspace_uses_gitignored_outputs_dir() -> None:
    """Mọi workspace mặc định phải nằm dưới code/chapter06/outputs/ (không ghi vào data/)."""
    from chapter06.studio.agents import DEFAULT_STUDIO_OUTPUT_DIR, resolve_within_workspace

    assert "outputs" in DEFAULT_STUDIO_OUTPUT_DIR.parts
    assert "data" not in DEFAULT_STUDIO_OUTPUT_DIR.parts

    # Chặn path traversal thoát khỏi workspace
    ws = DEFAULT_STUDIO_OUTPUT_DIR / "test_jail"
    with pytest.raises(ValueError):
        resolve_within_workspace(ws, "../outside.txt")
    with pytest.raises(ValueError):
        resolve_within_workspace(ws, "/etc/passwd")
    assert resolve_within_workspace(ws, "article.md") == (ws / "article.md").resolve()


def test_collaboration_tax_and_handoff_session_offline() -> None:
    """Kiểm chứng offline cho công thức Collaboration Tax (lab 6-2) và HandoffSession (lab 6-1)."""
    from chapter06.labs.lab6_1_team_delegation import HandoffPackage, HandoffSession
    from chapter06.labs.lab6_2_subagent_isolation import compute_collaboration_tax

    tax = compute_collaboration_tax(s_full=1.0, s_split=0.8, s_team=0.5)
    assert tax["total_gap"] == pytest.approx(0.5)
    assert tax["split_cost"] == pytest.approx(0.2)
    assert tax["coordination_cost"] == pytest.approx(0.3)

    session = HandoffSession(active_member="EngineerWriter")
    pkg = HandoffPackage(
        from_member="EngineerWriter",
        to_member="Reviewer",
        artifact_paths=["article.md", "rate_limiter.py"],
        summary="Hoàn tất bản v1, nhờ kiểm tra đồng bộ API.",
        unresolved_items=["Kiểm tra edge-case tokens > capacity"],
    )
    session.transfer(pkg)
    assert session.active_member == "Reviewer"
    assert session.last_package == pkg
    assert len(session.history) == 1


@pytest.mark.asyncio
async def test_reconcile_tool_requires_explicit_allow_rule(tmp_path: Path) -> None:
    """`run_reconcile_check` chạy subprocess code do LLM sinh -> bắt buộc `is_read_only=False` và allow_rules."""
    from agentscope.permission import PermissionEngine

    from chapter06.studio.agents import create_editor_in_chief, create_reviewer

    stub = _ScriptedModel([])
    for factory in (create_editor_in_chief, create_reviewer):
        agent = factory(tmp_path, model=stub)
        tool = await agent.toolkit.get_tool("run_reconcile_check")
        assert tool is not None
        assert tool.is_read_only is False

        pctx = agent.state.permission_context
        assert pctx.mode is PermissionMode.DEFAULT
        assert "run_reconcile_check" in pctx.allow_rules
        assert any(
            r.behavior is PermissionBehavior.ALLOW
            for r in pctx.allow_rules["run_reconcile_check"]
        )

        # Kiểm chứng PermissionEngine không trả ALLOW khi bỏ allow_rules (chứng minh không lọt fast path read-only)
        empty_engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        decision_without_rule = await empty_engine.check_permission(
            tool=tool,
            tool_input={"doc_rel_path": "article.md", "code_rel_path": "rate_limiter.py"},
        )
        assert decision_without_rule.behavior is not PermissionBehavior.ALLOW

        allowed_engine = PermissionEngine(pctx)
        decision_with_rule = await allowed_engine.check_permission(
            tool=tool,
            tool_input={"doc_rel_path": "article.md", "code_rel_path": "rate_limiter.py"},
        )
        assert decision_with_rule.behavior is PermissionBehavior.ALLOW


def test_reconciler_word_boundary_and_no_global_snippet_masking(tmp_path: Path) -> None:
    """1) `try_acquire` không che lấp `acquire` trong `undocumented_symbols`.
    2) Local stub `def limit_calls(): pass` trong snippet KHÔNG che giấu import/claim `limit_calls`.
    """
    from chapter06.studio.reconciler import reconcile_artifacts

    code_file = tmp_path / "rate_limiter.py"
    code_file.write_text(
        '''"""Module kiểm thử."""


def try_acquire() -> bool:
    return True


def acquire() -> float:
    return 0.0
''',
        encoding="utf-8",
    )

    # Case 1: chỉ nhắc `try_acquire`, thiếu `acquire` -> phải báo `acquire` trong undocumented_symbols
    doc_partial = tmp_path / "partial.md"
    doc_partial.write_text(
        """# API

Dùng hàm `try_acquire()` để lấy token nhanh.
""",
        encoding="utf-8",
    )
    partial_report = reconcile_artifacts(doc_partial, code_file, run_code_check=False)
    assert partial_report["ok"] is True
    assert "acquire" in partial_report["undocumented_symbols"]
    assert "try_acquire" not in partial_report["undocumented_symbols"]

    # Case 2: doc vừa tự định nghĩa stub `def limit_calls(): pass` vừa import/gọi từ module -> vẫn phải FAIL
    doc_masked = tmp_path / "masked.md"
    doc_masked.write_text(
        """# API

Gọi hàm `limit_calls()` để giới hạn tốc độ.

```python
from rate_limiter import limit_calls
print(limit_calls())
```

```python
def limit_calls():
    pass
```
""",
        encoding="utf-8",
    )
    masked_report = reconcile_artifacts(doc_masked, code_file, run_code_check=False)
    assert masked_report["ok"] is False
    assert "limit_calls" in masked_report["missing_in_code"]


@pytest.mark.asyncio
async def test_run_editorial_team_handles_interleaved_text_blocks() -> None:
    """Stream text block xen kẽ giữa member và leader không làm hỏng `final_text`."""
    from agentscope.event import TextBlockDeltaEvent, TextBlockStartEvent
    from agentscope.message import AssistantMsg
    from agentscope.state import AgentState

    from chapter06.studio.team_workflow import run_editorial_team

    class _FakeLeader:
        def __init__(self, context: list[Msg]) -> None:
            self.state = AgentState(context=context)

    class _InterleavedPipeline:
        def __init__(self, context: list[Msg]) -> None:
            self.leader = _FakeLeader(context)

        async def reply_stream(self, inputs: Msg) -> AsyncGenerator[Any, None]:
            yield TextBlockStartEvent(reply_id="member-1", block_id="b-m")
            yield TextBlockDeltaEvent(reply_id="member-1", block_id="b-m", delta="Member ")
            yield TextBlockStartEvent(reply_id="leader-1", block_id="b-l")
            yield TextBlockDeltaEvent(reply_id="leader-1", block_id="b-l", delta="Leader ")
            yield TextBlockDeltaEvent(reply_id="member-1", block_id="b-m", delta="noise")
            yield TextBlockDeltaEvent(reply_id="leader-1", block_id="b-l", delta="summary")

    # Fallback keyed by (reply_id, block_id) khi leader context trống
    res_fallback = await run_editorial_team(_InterleavedPipeline([]), "brief")
    assert res_fallback["final_text"] == "Leader summary"

    # Ưu tiên tin nhắn assistant cuối trong leader.state.context dù stream cuối là member noise
    res_ctx = await run_editorial_team(
        _InterleavedPipeline([AssistantMsg(name="EditorInChief", content="Chốt từ context Leader.")]),
        "brief",
    )
    assert res_ctx["final_text"] == "Chốt từ context Leader."


def test_reconciler_sanitizes_subprocess_env_and_isolates_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subprocess chạy code chưa tin cậy tuyệt đối KHÔNG được kế thừa `DEEPSEEK_API_KEY` hay secret host."""
    from chapter06.studio.reconciler import reconcile_artifacts

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-must-not-leak")
    monkeypatch.setenv("HOST_INTERNAL_TOKEN", "host-token-must-not-leak")

    code_file = tmp_path / "rate_limiter.py"
    code_file.write_text(
        '''"""Kiểm tra cô lập env và cờ -I."""
import os
import sys


def check_env() -> bool:
    assert os.environ.get("DEEPSEEK_API_KEY") is None, "DEEPSEEK_API_KEY leaked!"
    assert os.environ.get("HOST_INTERNAL_TOKEN") is None, "HOST_INTERNAL_TOKEN leaked!"
    assert sys.flags.isolated == 1, f"expected isolated=1, got {sys.flags.isolated}"
    return True


if __name__ == "__main__":
    assert check_env() is True
    print("OK: sanitized-and-isolated")
''',
        encoding="utf-8",
    )
    doc_file = tmp_path / "article.md"
    doc_file.write_text("# Env Check\n\nGọi hàm `check_env()` để xác nhận cô lập.\n", encoding="utf-8")

    report = reconcile_artifacts(doc_file, code_file, run_code_check=True)
    assert report["ok"] is True, report["issues"]
    assert report["runtime_ok"] is True
    assert "sk-secret-must-not-leak" not in report["runtime_output"]
    assert "host-token-must-not-leak" not in report["runtime_output"]
    assert "OK: sanitized-and-isolated" in report["runtime_output"]


def test_reconciler_tracks_annassign_and_async_with_instances(tmp_path: Path) -> None:
    """Phát hiện phương thức sai trên biến gán `ast.AnnAssign`, `with` và `async with`; bỏ qua stdlib mở rộng."""
    from chapter06.studio.reconciler import reconcile_artifacts

    code_file = tmp_path / "rate_limiter.py"
    code_file.write_text(
        '''"""Module kiểm thử AnnAssign và AsyncWith."""


class AsyncTokenBucketRateLimiter:
    def acquire(self) -> float:
        return 0.0

    def __enter__(self) -> "AsyncTokenBucketRateLimiter":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    async def __aenter__(self) -> "AsyncTokenBucketRateLimiter":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None
''',
        encoding="utf-8",
    )
    doc_bad = tmp_path / "bad.md"
    doc_bad.write_text(
        """# Demo

```python
from rate_limiter import AsyncTokenBucketRateLimiter

async def demo():
    limiter: AsyncTokenBucketRateLimiter = AsyncTokenBucketRateLimiter()
    limiter.missing_from_ann()
    with AsyncTokenBucketRateLimiter() as sync_lim:
        sync_lim.missing_from_with()
    async with AsyncTokenBucketRateLimiter() as async_lim:
        async_lim.missing_from_async_with()
```
""",
        encoding="utf-8",
    )
    bad_report = reconcile_artifacts(doc_bad, code_file, run_code_check=False)
    assert bad_report["ok"] is False
    assert "missing_from_ann" in bad_report["missing_in_code"]
    assert "missing_from_with" in bad_report["missing_in_code"]
    assert "missing_from_async_with" in bad_report["missing_in_code"]

    doc_good = tmp_path / "good.md"
    doc_good.write_text(
        """# Demo

Có thể kết hợp `datetime.now()`, `decimal.Decimal()`, `hashlib.sha256()`, `threading.Lock()`, `contextlib.suppress()`.

```python
from rate_limiter import AsyncTokenBucketRateLimiter

async def demo():
    limiter: AsyncTokenBucketRateLimiter = AsyncTokenBucketRateLimiter()
    limiter.acquire()
    async with AsyncTokenBucketRateLimiter() as async_lim:
        async_lim.acquire()
```
""",
        encoding="utf-8",
    )
    good_report = reconcile_artifacts(doc_good, code_file, run_code_check=False)
    assert good_report["ok"] is True
    assert good_report["missing_in_code"] == []


@pytest.mark.asyncio
async def test_critic_separates_content_and_code_scores_without_triple_counting() -> None:
    """`content_score` và `code_score` được tách bạch; thiếu code không bị trừ 3 lần trong `offline_score`."""
    from chapter06.studio.critic import evaluate_editorial_draft, format_critic_report

    brief = BRIEF_PATH.read_text(encoding="utf-8")
    filler = " ".join(["token"] * 160)
    prose_only = f"# Token Bucket\n\nPhân tích edge-case tránh deadlock và race condition.\n\n{filler}\n"
    prose_with_code = (
        prose_only
        + """
```python
def try_acquire(tokens: float = 1.0) -> bool:
    return tokens > 0
```
"""
    )

    weak_eval = await evaluate_editorial_draft(brief, "# Token Bucket\n\nRất ngắn.\n", use_llm_judge=False)
    prose_eval = await evaluate_editorial_draft(brief, prose_only, use_llm_judge=False)
    full_eval = await evaluate_editorial_draft(brief, prose_with_code, use_llm_judge=False)

    assert weak_eval["content_score"] == 1.0
    assert weak_eval["code_score"] is None
    assert weak_eval["offline_score"] == 1.0

    assert prose_eval["content_score"] == 5.0
    assert prose_eval["code_score"] is None
    assert prose_eval["offline_score"] == 3.0

    assert full_eval["content_score"] == 5.0
    assert full_eval["code_score"] == 5.0
    assert full_eval["offline_score"] == 5.0
    # Đúng +2.0 từ 2 code grader (syntax_check + code_style), không cộng trùng has_code_example
    assert full_eval["offline_score"] - prose_eval["offline_score"] == pytest.approx(2.0)

    rendered = format_critic_report(prose_eval)
    assert "content: `5.0/5`" in rendered
    assert "code: `N/A`" in rendered
