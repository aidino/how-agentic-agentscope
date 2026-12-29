"""Lab 3-4 (offline + --live): Định tuyến mô hình với ModelRouterMiddleware (deepseek-chat vs deepseek-reasoner)."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from agentscope.agent import Agent, InjectionConfig, ReActConfig
from agentscope.classifier import ChoiceAnswer, ClassifierModelBase, ClassifierResponse
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.message import TextBlock, UserMsg
from agentscope.middleware import ChatModelCandidate, ModelRouterMiddleware
from agentscope.model import ChatModelBase, ChatResponse, ChatUsage, FinishedReason

from chapter03.travel_assistant.context_middleware import (
    CacheMetricsMiddleware,
    RouterTelemetryWrapper,
)
from shared.config import create_deepseek_model
from shared.trace_view import collect_agent_trace, format_trace_markdown


class _RuleClassifier(ClassifierModelBase):
    """Bộ phân loại giả lập offline dựa trên độ dài/từ khóa (0 token)."""

    def __init__(self) -> None:
        super().__init__(credential=None, model="rule-clf")

    async def __call__(
        self,
        state: Any,
        questions: dict[str, Any],
        **kwargs: Any,
    ) -> ClassifierResponse:
        text = str(state).lower()
        complex_keywords = ("tối ưu", "ràng buộc", "ngân sách", "mưa", "lịch trình")
        choice = "deep" if any(k in text for k in complex_keywords) else "fast"
        return ClassifierResponse(
            model=self.model,
            content={
                "chat_model": ChoiceAnswer(
                    choice=choice,
                    confidence=1.0,
                    probabilities={"fast": 1.0 if choice == "fast" else 0.0, "deep": 1.0 if choice == "deep" else 0.0},
                )
            },
        )


class _EchoModel(ChatModelBase):
    def __init__(self, model_name: str) -> None:
        super().__init__(
            credential=None,
            model=model_name,
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
        )
        self.formatter = DeepSeekChatFormatter()

    async def _call_api(self, model_name: str, messages: list, tools=None, tool_choice=None, **kw):
        return ChatResponse(
            content=[TextBlock(text=f"Phản hồi từ {model_name}")],
            is_last=True,
            finished_reason=FinishedReason.COMPLETED,
            usage=ChatUsage(input_tokens=80, output_tokens=12, time=0.01),
        )


async def run_offline() -> None:
    print("=== Lab 3-4 (Offline): ModelRouterMiddleware với Rule Classifier ===\n")
    fast = _EchoModel("deepseek-chat (mô phỏng)")
    deep = _EchoModel("deepseek-reasoner (mô phỏng)")
    cache_mw = CacheMetricsMiddleware()
    router = ModelRouterMiddleware(
        classifier_model=_RuleClassifier(),
        candidates=[
            ChatModelCandidate(name="fast", model=fast, description="Câu hỏi ngắn, chào hỏi, tra cứu đơn giản."),
            ChatModelCandidate(name="deep", model=deep, description="Bài toán tối ưu lịch trình nhiều ràng buộc."),
        ],
    )
    agent = Agent(
        name="RouterOfflineDemo",
        system_prompt="Bạn là trợ lý du lịch Đà Lạt.",
        model=fast,
        middlewares=[router, cache_mw],
        injection_config=InjectionConfig(inject_runtime_state=False),
    )

    for q in (
        "Đà Lạt tháng 12 có lạnh không?",
        "Hãy tối ưu lịch trình 3 ngày 2 đêm với ngân sách 4.5 triệu và trời mưa chiều ngày 2.",
    ):
        ans = await agent.reply(UserMsg(name="user", content=q))
        print(f"- Q: {q}\n  -> {ans.get_text_content()}")
    print()
    print(cache_mw.format_markdown(title="Routed Models (Offline)"))


async def run_live() -> dict[str, Any]:
    print("=== Lab 3-4 (Live DeepSeek): ModelRouterMiddleware (deepseek-chat vs deepseek-reasoner) ===\n")
    fast_model = create_deepseek_model(
        model="deepseek-chat",
        temperature=0.0,
        thinking_enable=False,
        max_tokens=200,
    )
    deep_model = create_deepseek_model(
        model="deepseek-reasoner",
        thinking_enable=True,
        max_tokens=6000,
    )
    classifier = RouterTelemetryWrapper(
        create_deepseek_model(
            model="deepseek-chat",
            temperature=0.0,
            thinking_enable=False,
            max_tokens=100,
        )
    )
    cache_mw = CacheMetricsMiddleware()
    router = ModelRouterMiddleware(
        classifier_model=classifier,
        candidates=[
            ChatModelCandidate(
                name="fast",
                model=fast_model,
                description="Câu hỏi tra cứu ngắn, chào hỏi hoặc sự thật đơn giản chỉ cần 1–2 câu trả lời.",
            ),
            ChatModelCandidate(
                name="deep",
                model=deep_model,
                description="Bài toán lập kế hoạch, tính toán phân bổ ngân sách hoặc tối ưu lịch trình có nhiều ràng buộc xung đột cần suy luận sâu.",
            ),
        ],
        instructions=(
            "Chọn 'fast' cho câu hỏi ngắn/đơn giản không cần lập kế hoạch nhiều bước. "
            "Chọn 'deep' cho bài toán tối ưu hóa lịch trình, tính toán ngân sách nhiều ràng buộc."
        ),
    )
    agent = Agent(
        name="RouterLiveDemo",
        system_prompt="Bạn là trợ lý du lịch Đà Lạt. Trả lời tiếng Việt ngắn gọn, rõ ràng.",
        model=fast_model,
        middlewares=[router, cache_mw],
        react_config=ReActConfig(max_iters=3),
        injection_config=InjectionConfig(inject_runtime_state=False),
    )

    simple_q = "Chào bạn! Đà Lạt có khí hậu mát mẻ quanh năm không? Trả lời đúng 1 câu ngắn."
    complex_q = (
        "Hãy tối ưu phân bổ ngân sách và khung giờ 3 ngày 2 đêm ở Đà Lạt cho 1 người với các ràng buộc: "
        "(1) Tổng chi tối đa 4.500.000 VND và bắt buộc giữ lại quỹ dự phòng đúng >= 10% (450.000 VND), "
        "(2) Hai đêm ở phòng yên tĩnh giá 680.000 VND/đêm, ăn uống 3 ngày, taxi nội thành, vé tham quan và 1 buổi workshop gốm 350.000 VND, "
        "(3) Ngày 1 đến lúc 10:00, Ngày 2 mưa lớn từ 13:00–17:00 nên điểm ngoài trời phải xong trước 11:30, "
        "(4) Ngày 3 trả phòng muộn miễn phí 15:30 nhưng phải rời trung tâm trước 16:00. "
        "Hãy kiểm toán tổng tiền chính xác và xuất bảng ngắn gọn."
    )

    s_simple = await collect_agent_trace(agent, UserMsg(name="user", content=simple_q))
    s_complex = await collect_agent_trace(agent, UserMsg(name="user", content=complex_q))

    print(format_trace_markdown(s_simple, title="Live Router — Câu hỏi đơn giản"))
    print()
    print(format_trace_markdown(s_complex, title="Live Router — Bài toán tối ưu phức tạp"))
    print()
    print(cache_mw.format_markdown(title="Cache & Model Routing Metrics"))
    print()
    print(classifier.format_markdown(title="Classifier Routing Overhead (Hidden LLM Calls)"))
    return {
        "simple_summary": s_simple,
        "complex_summary": s_complex,
        "records": cache_mw.records,
        "classifier_records": classifier.records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3-4: ModelRouterMiddleware")
    parser.add_argument("--live", action="store_true", help="Chạy thật với deepseek-chat và deepseek-reasoner.")
    args = parser.parse_args()
    asyncio.run(run_live() if args.live else run_offline())


if __name__ == "__main__":
    main()
