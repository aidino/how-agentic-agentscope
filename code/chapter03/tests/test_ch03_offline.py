"""Kiểm thử offline (0 token) cho Chương 3: Tokenization, Offload, Prefix Stability, Cache Metrics, Budget & Router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentscope.agent import Agent, ContextConfig, InjectionConfig
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.middleware import (
    ChatModelCandidate,
    ModelRouterMiddleware,
    ReplyBudgetControlMiddleware,
)
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, FinishedReason
from agentscope.tool import FunctionTool, ToolChunk

from chapter03.travel_assistant.context_middleware import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_OFFLOAD_DIR,
    CacheMetricsMiddleware,
    build_context_agent,
    build_prefix_stability_report,
    estimate_kv_cache_bytes,
    estimate_tokens,
)


class _DummyChatModel(ChatModelBase):
    """Mô hình giả lập deterministic (0 token) phục vụ kiểm thử cơ chế nội bộ AgentScope."""

    def __init__(
        self,
        model_name: str = "dummy-chat",
        *,
        responses: list[ChatResponse] | None = None,
        stream: bool = False,
        context_size: int = 8192,
    ) -> None:
        super().__init__(
            credential=None,
            model=model_name,
            parameters=self.Parameters(),
            stream=stream,
            max_retries=0,
            context_size=context_size,
        )
        self._responses = list(responses or [])
        self._idx = 0
        self.calls: list[dict[str, Any]] = []
        self.formatter = DeepSeekChatFormatter()

    async def _call_api(
        self,
        model_name: str,
        messages: list[Any],
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        **generate_kwargs: Any,
    ) -> Any:
        self.calls.append(
            {
                "model_name": model_name,
                "messages": messages,
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        resp = (
            self._responses[self._idx]
            if self._idx < len(self._responses)
            else ChatResponse(
                content=[TextBlock(text="ok")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=100, output_tokens=10, time=0.01),
            )
        )
        self._idx += 1

        if self.stream:
            async def _gen():
                # Mô phỏng DeepSeek streaming: text delta không có usage,
                # sau đó trailing usage-only chunk mang cache_input_tokens.
                yield ChatResponse(
                    content=resp.content,
                    is_last=False,
                    finished_reason=resp.finished_reason,
                    usage=None,
                )
                yield ChatResponse(
                    content=[],
                    is_last=False,
                    finished_reason=resp.finished_reason,
                    usage=resp.usage,
                )

            return _gen()
        return resp


def test_default_offload_dir_is_not_under_data() -> None:
    """Thư mục offload mặc định phải nằm trong outputs/ (đã gitignore), không nằm trong data/."""
    parts = DEFAULT_OFFLOAD_DIR.parts
    assert "outputs" in parts
    assert "data" not in parts


def test_tokenization_vietnamese_vs_english_ratio() -> None:
    """Tiếng Việt có dấu tốn nhiều token hơn tiếng Anh cùng ngữ nghĩa trên cl100k_base & o200k_base."""
    vi_text = (
        "Hãy lập lịch trình du lịch Đà Lạt 3 ngày 2 đêm cho một người, "
        "ưu tiên phòng yên tĩnh gần rừng thông, có thể tự nhận phòng linh hoạt, "
        "tránh quán cà phê đông đúc và kiểm tra dự báo mưa chiều trước khi sắp xếp điểm ngoài trời. "
        "Tổng ngân sách tối đa tại Đà Lạt là bốn triệu năm trăm nghìn đồng."
    )
    en_text = (
        "Plan a 3-day, 2-night Da Lat trip for one traveler, "
        "preferring a quiet room near the pine forest with flexible self check-in, "
        "avoiding crowded cafes, and checking the afternoon rain forecast before scheduling outdoor stops. "
        "The total on-ground budget in Da Lat is four million five hundred thousand dong."
    )

    vi_cl100k = estimate_tokens(vi_text, encoding_name="cl100k_base")
    en_cl100k = estimate_tokens(en_text, encoding_name="cl100k_base")
    vi_o200k = estimate_tokens(vi_text, encoding_name="o200k_base")
    en_o200k = estimate_tokens(en_text, encoding_name="o200k_base")

    assert vi_cl100k > en_cl100k
    assert vi_cl100k / en_cl100k >= 1.4
    assert vi_o200k > en_o200k
    # o200k_base cải thiện tokenization đa ngữ so với cl100k_base trên cùng câu tiếng Việt
    assert vi_o200k < vi_cl100k


async def test_oversized_tool_output_offload_and_readback(tmp_path: Path) -> None:
    """Tool output > 12 KB bị Agent tự động offload vào offload_dir và đọc lại được phần cuối."""
    catalog_bytes = DEFAULT_CATALOG_PATH.read_bytes()
    assert len(catalog_bytes) > 12_000, "Fixture long_hotel_catalog.txt phải lớn hơn 12 KB."

    offload_dir = tmp_path / "offload_ws"
    fake_model = _DummyChatModel(
        responses=[
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="call_load_catalog",
                        name="load_hotel_catalog",
                        input="{}",
                    )
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=200, output_tokens=20, time=0.01),
            ),
            ChatResponse(
                content=[TextBlock(text="Đã nhận bản rút gọn và đường dẫn offload.")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=900, output_tokens=20, time=0.01),
            ),
        ],
        context_size=16_000,
    )

    agent, cache_mw = build_context_agent(
        max_input_tokens=16_000,
        offload_dir=offload_dir,
        model=fake_model,
        tool_result_limit=600,
    )
    assert isinstance(cache_mw, CacheMetricsMiddleware)

    final_msg = await agent.reply(
        UserMsg(name="user", content="Hãy tải danh mục khách sạn Đà Lạt.")
    )
    assert final_msg is not None

    # Tìm tool_result của load_hotel_catalog trong agent.state.context
    tool_result_text = ""
    for msg in agent.state.context:
        for block in msg.content:
            if isinstance(block, ToolResultBlock) and block.name == "load_hotel_catalog":
                tool_result_text = "".join(
                    p.text for p in block.output if isinstance(p, TextBlock)
                )

    assert "<<<TRUNCATED>>>" in tool_result_text
    assert "DALAT-TAIL-VERIFIED-2026" not in tool_result_text
    assert len(tool_result_text.encode("utf-8")) < len(catalog_bytes)

    # Xác nhận file offload thật sự tồn tại bên trong offload_dir
    offloaded_files = list((offload_dir / "sessions").rglob("tool_result-*.txt"))
    assert len(offloaded_files) == 1
    offloaded_path = offloaded_files[0]
    assert str(offloaded_path) in tool_result_text

    # Đọc lại phần bị cắt bằng công cụ read_offloaded_file mà agent sở hữu (2 truy vấn mục tiêu)
    read_tool = await agent.toolkit.get_tool("read_offloaded_file")
    assert read_tool is not None
    res_promo = await read_tool(
        path=str(offloaded_path),
        query="DOC-SACH-3N2D",
        max_chars=1200,
    )
    readback_payload = json.loads(res_promo.content[0].text)
    assert readback_payload["ok"] is True
    assert "DOC-SACH-3N2D" in readback_payload["content"]
    assert "15:30" in readback_payload["content"]

    res_tail = await read_tool(
        path=str(offloaded_path),
        query="DALAT-TAIL-VERIFIED-2026",
        max_chars=800,
    )
    tail_payload = json.loads(res_tail.content[0].text)
    assert tail_payload["ok"] is True
    assert "DALAT-TAIL-VERIFIED-2026" in tail_payload["content"]

    # Chặn path traversal ra ngoài offload_dir
    res_bad = await read_tool(path=str(DEFAULT_CATALOG_PATH))
    bad_payload = json.loads(res_bad.content[0].text)
    assert bad_payload["ok"] is False
    assert bad_payload["error_type"] == "path_outside_offload_dir"


def test_prefix_stability_detector() -> None:
    """Giữ ổn định prefix -> overlap > 85%; chèn timestamp ở đầu -> overlap = 0%."""
    stable_prefix = (
        "Bạn là Trợ lý Du lịch Đà Lạt chuyên nghiệp. "
        "Luôn tuân thủ nguyên tắc: ưu tiên phòng yên tĩnh gần rừng thông, "
        "giữ quỹ dự phòng tối thiểu 10% ngân sách, không tự đặt phòng khi chưa hỏi người dùng, "
        "đẩy điểm ngoài trời lên buổi sáng khi dự báo có mưa chiều. "
    ) * 12

    prompt_tail_a = stable_prefix + "\nCâu hỏi lượt 1: Gợi ý quán cà phê yên tĩnh phường 4."
    prompt_tail_b = stable_prefix + "\nCâu hỏi lượt 2: Gợi ý khách sạn tự nhận phòng gần ga."
    stable_report = build_prefix_stability_report(prompt_tail_a, prompt_tail_b)
    assert stable_report["prefix_overlap_ratio"] > 0.85
    assert stable_report["common_prefix_tokens"] > 100

    prompt_head_a = "[2026-12-29T08:00:00Z] " + stable_prefix + "\nCâu hỏi: Gợi ý khách sạn."
    prompt_head_b = "[2026-12-29T08:00:05Z] " + stable_prefix + "\nCâu hỏi: Gợi ý khách sạn."
    broken_report = build_prefix_stability_report(prompt_head_a, prompt_head_b)
    # Với ISO timestamp, '2026' và '2025' vẫn trùng subword token đầu tiên '202';
    # RFC-2822 timestamp đổi ngay từ token 0 nên overlap tụt về đúng 0.0%.
    iso_a = "2026-12-29T08:00:00Z\n" + stable_prefix
    iso_b = "2025-11-18T14:22:31Z\n" + stable_prefix
    broken_iso = build_prefix_stability_report(iso_a, iso_b)
    assert broken_iso["prefix_overlap_ratio"] < 0.01

    rfc_a = "Mon, 29 Dec 2026 08:00:00 +0700\n" + stable_prefix
    rfc_b = "Tue, 30 Dec 2026 08:00:05 +0700\n" + stable_prefix
    broken_zero = build_prefix_stability_report(rfc_a, rfc_b)
    assert broken_zero["prefix_overlap_ratio"] == 0.0
    assert broken_zero["common_prefix_tokens"] == 0
    assert broken_report["prefix_overlap_ratio"] < 0.05


async def test_cache_metrics_middleware_streaming_and_nonstreaming() -> None:
    """CacheMetricsMiddleware ghi đúng hit/miss/ratio cho cả stream (usage-only chunk) và non-stream."""
    for is_stream in (False, True):
        mw = CacheMetricsMiddleware()
        model = _DummyChatModel(
            model_name="deepseek-chat",
            stream=is_stream,
            responses=[
                ChatResponse(
                    content=[TextBlock(text="Chào bạn!")],
                    is_last=True,
                    finished_reason=FinishedReason.COMPLETED,
                    usage=ChatUsage(
                        input_tokens=1600,
                        output_tokens=40,
                        cache_input_tokens=1280,
                        time=0.2,
                    ),
                )
            ],
        )
        agent = Agent(
            name="CacheTest",
            system_prompt="System cố định.",
            model=model,
            middlewares=[mw],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        await agent.reply(UserMsg(name="user", content="Xin chào"))
        assert len(mw.records) == 1
        rec = mw.records[0]
        assert rec.model == "deepseek-chat"
        assert rec.input_tokens == 1600
        assert rec.output_tokens == 40
        assert rec.prompt_cache_hit_tokens == 1280
        assert rec.prompt_cache_miss_tokens == 320
        assert abs(rec.cache_hit_ratio - 0.8) < 1e-6


async def test_reply_budget_and_compression_pair_integrity() -> None:
    """ReplyBudgetControlMiddleware khóa tool_choice='none' khi vượt budget và split bảo vệ cặp tool call/result."""
    model = _DummyChatModel(
        responses=[
            ChatResponse(
                content=[
                    ToolCallBlock(id="t1", name="echo_tool", input='{"x": "a"}')
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=120, output_tokens=30, time=0.01),
            ),
            ChatResponse(
                content=[TextBlock(text="Đã dừng theo ngân sách.")],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
                usage=ChatUsage(input_tokens=140, output_tokens=20, time=0.01),
            ),
        ]
    )

    def echo_tool(x: str) -> ToolChunk:
        """Trả lại x."""
        return ToolChunk(content=[TextBlock(text=x * 20)], is_last=True)

    from agentscope.tool import Toolkit

    agent = Agent(
        name="BudgetTest",
        system_prompt="Test budget.",
        model=model,
        toolkit=Toolkit(tools=[FunctionTool(echo_tool, name="echo_tool", is_read_only=True)]),
        middlewares=[ReplyBudgetControlMiddleware(token_budget=100, input_token_weight=1, output_token_weight=1)],
        context_config=ContextConfig(trigger_ratio=0.8, reserve_ratio=0.2, context_buffer_ratio=0.1),
        injection_config=InjectionConfig(inject_runtime_state=False),
    )
    await agent.reply(UserMsg(name="user", content="Chạy thử"))
    assert len(model.calls) == 2
    second_tc = model.calls[1]["tool_choice"]
    assert second_tc is not None and second_tc.mode == "none"

    # Kiểm chứng _split_context_for_compression không cắt đứt cặp tool_call / tool_result
    tc = ToolCallBlock(id="pair-1", name="echo_tool", input='{"x": "hi"}')
    tr = ToolResultBlock(id="pair-1", name="echo_tool", output=[TextBlock(text="kết quả " * 50)])
    agent.state.context = [
        UserMsg(name="user", content="Cũ 1 " * 40),
        AssistantMsg(name="BudgetTest", content=[tc, tr]),
        UserMsg(name="user", content="Mới nhất"),
    ]
    to_compress, to_reserve = await agent._split_context_for_compression(120, [])
    call_ids_reserved = {
        b.id for m in to_reserve for b in m.get_content_blocks("tool_call")
    }
    res_ids_reserved = {
        b.id for m in to_reserve for b in m.get_content_blocks("tool_result")
    }
    assert res_ids_reserved.issubset(call_ids_reserved)


async def test_model_router_middleware_offline() -> None:
    """ModelRouterMiddleware hoán đổi model theo reply và khôi phục original_model sau khi xong."""
    from agentscope.classifier import ChoiceAnswer, ClassifierModelBase, ClassifierResponse

    class _FakeClassifier(ClassifierModelBase):
        def __init__(self, target: str) -> None:
            super().__init__(credential=None, model="fake-clf")
            self.target = target

        async def __call__(self, state: Any, questions: dict[str, Any], **kwargs: Any) -> ClassifierResponse:
            return ClassifierResponse(
                model=self.model,
                content={
                    "chat_model": ChoiceAnswer(
                        choice=self.target,
                        confidence=1.0,
                        probabilities={self.target: 1.0},
                    )
                },
            )

    fast = _DummyChatModel(model_name="fast-chat")
    deep = _DummyChatModel(model_name="deep-reasoner")
    clf = _FakeClassifier(target="deep")
    router = ModelRouterMiddleware(
        classifier_model=clf,
        candidates=[
            ChatModelCandidate(name="fast", model=fast, description="Câu hỏi đơn giản."),
            ChatModelCandidate(name="deep", model=deep, description="Tối ưu lịch trình phức tạp."),
        ],
    )
    agent = Agent(
        name="RouterTest",
        system_prompt="System.",
        model=fast,
        middlewares=[router],
        injection_config=InjectionConfig(inject_runtime_state=False),
    )

    await agent.reply(UserMsg(name="user", content="Tối ưu 3 ngày mưa"))
    assert len(deep.calls) == 1
    assert len(fast.calls) == 0
    assert agent.model is fast  # luôn khôi phục original_model trong finally

    clf.target = "unknown-candidate"
    await agent.reply(UserMsg(name="user", content="Xin chào"))
    assert len(fast.calls) == 1  # fallback an toàn về original_model


def test_kv_cache_memory_formula() -> None:
    """Đối chiếu đúng ví dụ phân tích 1 GiB trong how-agentic Mục 3.5.2."""
    kv_bytes = estimate_kv_cache_bytes(
        batch_size=1,
        num_layers=32,
        seq_len=8192,
        num_kv_heads=8,
        head_dim=128,
        bytes_per_element=2,
    )
    assert kv_bytes == 1_073_741_824  # chính xác 1 GiB


def test_cli_router_propagates_max_input_tokens() -> None:
    """build_router_middleware của CLI đồng bộ context_size=max_input_tokens cho cả hai model ứng viên."""
    from chapter03.travel_assistant.main import build_router_middleware

    fast = _DummyChatModel(model_name="deepseek-chat", context_size=65536)
    deep = _DummyChatModel(model_name="deepseek-reasoner", context_size=65536)
    clf = _DummyChatModel(model_name="classifier", context_size=65536)

    default_model, router = build_router_middleware(
        max_input_tokens=12_345,
        fast_model=fast,
        deep_model=deep,
        classifier_model=clf,
    )

    assert default_model is fast
    assert fast.context_size == 12_345
    assert deep.context_size == 12_345
    assert router._models["fast"] is fast
    assert router._models["deep"] is deep
    assert router._models["fast"].context_size == 12_345
    assert router._models["deep"].context_size == 12_345


async def test_read_offloaded_file_start_offset_and_invalid_inputs(tmp_path: Path) -> None:
    """read_offloaded_file hỗ trợ start_offset tìm kết quả thứ 2, chặn null byte và bắt lỗi UTF-8."""
    from chapter03.travel_assistant.context_middleware import build_read_offloaded_file_tool

    offload_dir = tmp_path / "offload"
    offload_dir.mkdir()
    sample = offload_dir / "dup.txt"
    filler = "x" * 1200
    sample.write_text(f"Mục 1: MA-TRUNG-LAP alpha\n{filler}\nMục 2: MA-TRUNG-LAP beta\n", encoding="utf-8")

    read_tool = build_read_offloaded_file_tool(offload_dir)
    first_res = await read_tool(path="dup.txt", query="MA-TRUNG-LAP", max_chars=400)
    first_payload = json.loads(first_res.content[0].text)
    assert first_payload["ok"] is True
    assert first_payload["found"] is True
    assert "alpha" in first_payload["content"]
    assert "beta" not in first_payload["content"]

    second_res = await read_tool(
        path="dup.txt",
        query="MA-TRUNG-LAP",
        start_offset=first_payload["next_search_offset"],
        max_chars=400,
    )
    second_payload = json.loads(second_res.content[0].text)
    assert second_payload["ok"] is True
    assert second_payload["found"] is True
    assert second_payload["match_offset"] > first_payload["match_offset"]
    assert "beta" in second_payload["content"]

    null_res = await read_tool(path="dup\x00.txt")
    null_payload = json.loads(null_res.content[0].text)
    assert null_payload["ok"] is False
    assert null_payload["error_type"] == "invalid_path"

    bad_utf8 = offload_dir / "bad_utf8.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    utf8_res = await read_tool(path="bad_utf8.txt")
    utf8_payload = json.loads(utf8_res.content[0].text)
    assert utf8_payload["ok"] is False
    assert utf8_payload["error_type"] == "invalid_utf8"


async def test_cli_router_compress_after_guards_fast_max_tokens(monkeypatch: Any) -> None:
    """build_router_middleware và run_cli đảm bảo max_tokens >= 2048 cho fast model khi compress_after=True."""
    import argparse
    from types import SimpleNamespace

    from agentscope.model import DeepSeekChatModel
    from chapter03.travel_assistant import main as ch03_main

    created: list[dict[str, Any]] = []

    def _fake_create_deepseek_model(**kwargs: Any) -> _DummyChatModel:
        created.append(dict(kwargs))
        dummy = _DummyChatModel(model_name=str(kwargs.get("model", "deepseek-chat")))
        dummy.parameters = DeepSeekChatModel.Parameters(
            temperature=kwargs.get("temperature"),
            thinking_enable=kwargs.get("thinking_enable"),
            max_tokens=kwargs.get("max_tokens"),
        )
        return dummy

    monkeypatch.setattr(ch03_main, "create_deepseek_model", _fake_create_deepseek_model)

    # Mặc định không nén: fast=800, deep=6000
    fast_no_cmp, _ = ch03_main.build_router_middleware(max_input_tokens=8000, compress_after=False)
    assert fast_no_cmp.parameters.max_tokens == 800
    assert created[1]["model"] == "deepseek-reasoner"
    assert created[1]["max_tokens"] == 6000

    # Khi compress_after=True: fast được nâng tối thiểu lên 2048
    created.clear()
    fast_cmp, _ = ch03_main.build_router_middleware(max_input_tokens=8000, compress_after=True)
    assert fast_cmp.parameters.max_tokens >= 2048
    assert created[0]["max_tokens"] >= 2048
    assert created[1]["max_tokens"] == 6000

    # Kể cả khi truyền tường minh fast_model có max_tokens=800
    explicit_fast = _DummyChatModel(model_name="deepseek-chat")
    explicit_fast.parameters = DeepSeekChatModel.Parameters(max_tokens=800)
    explicit_deep = _DummyChatModel(model_name="deepseek-reasoner")
    explicit_clf = _DummyChatModel(model_name="deepseek-chat")
    guarded_fast, _ = ch03_main.build_router_middleware(
        max_input_tokens=8000,
        compress_after=True,
        fast_model=explicit_fast,
        deep_model=explicit_deep,
        classifier_model=explicit_clf,
    )
    assert guarded_fast.parameters.max_tokens >= 2048

    # Kiểm chứng wiring trong run_cli truyền compress_after=True
    captured_router_kwargs: dict[str, Any] = {}
    orig_build_router = ch03_main.build_router_middleware

    def _spy_build_router(**kwargs: Any) -> Any:
        captured_router_kwargs.update(kwargs)
        return orig_build_router(**kwargs)

    class _FakeAgent:
        def __init__(self) -> None:
            self.state = SimpleNamespace(context=[UserMsg(name="user", content="a")], summary="")
            self.model = explicit_fast

        async def compress_context(self, context_config: Any = None) -> None:
            self.state.summary = "summary ok"

    async def _fake_trace(agent: Any, msg: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(ch03_main, "build_router_middleware", _spy_build_router)
    monkeypatch.setattr(
        ch03_main,
        "build_context_agent",
        lambda **kw: (_FakeAgent(), CacheMetricsMiddleware()),
    )
    monkeypatch.setattr(ch03_main, "collect_agent_trace", _fake_trace)
    monkeypatch.setattr(ch03_main, "format_trace_markdown", lambda summary, title="": title)

    args = argparse.Namespace(
        prompt="test",
        max_input_tokens=8000,
        tool_result_limit=750,
        offload_dir=str(DEFAULT_OFFLOAD_DIR),
        budget=0,
        use_router=True,
        compress_after=True,
    )
    await ch03_main.run_cli(args)
    assert captured_router_kwargs["compress_after"] is True


async def test_router_telemetry_wrapper_records_classifier_overhead() -> None:
    """RouterTelemetryWrapper ghi đủ số lần gọi, token và độ trễ của classifier bị bypass on_model_call."""
    from agentscope.model import StructuredResponse
    from chapter03.travel_assistant.context_middleware import RouterTelemetryWrapper

    class _FakeClassifierChatModel(_DummyChatModel):
        async def generate_structured_output(
            self,
            messages: list[Any],
            structured_model: Any,
            **kwargs: Any,
        ) -> StructuredResponse:
            return StructuredResponse(
                content={"choice": "deep"},
                usage=ChatUsage(
                    input_tokens=150,
                    output_tokens=12,
                    cache_input_tokens=64,
                    time=0.02,
                ),
            )

    fast = _DummyChatModel(model_name="fast-chat")
    deep = _DummyChatModel(model_name="deep-reasoner")
    wrapped_clf = RouterTelemetryWrapper(_FakeClassifierChatModel(model_name="deepseek-chat"))
    cache_mw = CacheMetricsMiddleware()
    router = ModelRouterMiddleware(
        classifier_model=wrapped_clf,
        candidates=[
            ChatModelCandidate(name="fast", model=fast, description="Câu hỏi đơn giản."),
            ChatModelCandidate(name="deep", model=deep, description="Tối ưu lịch trình phức tạp."),
        ],
    )
    agent = Agent(
        name="RouterTelemetryTest",
        system_prompt="System.",
        model=fast,
        middlewares=[router, cache_mw],
        injection_config=InjectionConfig(inject_runtime_state=False),
    )

    await agent.reply(UserMsg(name="user", content="Tối ưu ngân sách 3 ngày"))
    assert len(deep.calls) == 1
    assert len(fast.calls) == 0
    # CacheMetricsMiddleware chỉ thấy model trả lời chính, không thấy classifier
    assert len(cache_mw.records) == 1
    assert cache_mw.records[0].model == "deep-reasoner"
    # RouterTelemetryWrapper ghi nhận đúng chi phí ẩn của classifier
    assert wrapped_clf.total_calls == 1
    assert wrapped_clf.total_input_tokens == 150
    assert wrapped_clf.total_output_tokens == 12
    assert wrapped_clf.total_cache_hit_tokens == 64
    assert wrapped_clf.total_elapsed_s >= 0.0
    md = wrapped_clf.format_markdown()
    assert "Tổng (1 calls)" in md
    assert "150" in md
