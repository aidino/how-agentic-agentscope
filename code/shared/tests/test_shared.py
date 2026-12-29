import code as stdlib_code
import http.client
import json
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import agentscope
import pytest
from agentscope.agent import Agent
from agentscope.message import UserMsg

import shared.config as shared_config
from shared.config import (
    DEFAULT_DEEPSEEK_MODEL,
    create_deepseek_model,
    has_deepseek_api_key,
    load_deepseek_credential,
)
from shared.embeddings import (
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    MAX_BODY_BYTES,
    LocalEmbeddingModel,
    start_local_embedding_server,
)
from shared.trace_view import (
    TraceSummary,
    collect_agent_trace,
    format_trace_markdown,
)


def test_agentscope_version_pinned():
    assert agentscope.__version__ == "2.0.13"
    assert hasattr(stdlib_code, "InteractiveConsole")


def test_missing_deepseek_key_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    assert has_deepseek_api_key(env_path=empty_env) is False
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load_deepseek_credential(env_path=empty_env)


@pytest.mark.asyncio
async def test_local_embedding_vietnamese_similarity():
    emb = LocalEmbeddingModel()
    resp = await emb(
        ["du lịch Đà Lạt mùa thu", "kinh nghiệm đi Đà Lạt", "bộ nhớ đệm CPU L1"]
    )
    assert len(resp.embeddings) == 3
    assert len(resp.embeddings[0]) == emb.dimensions

    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return dot / (na * nb)

    assert cos(resp.embeddings[0], resp.embeddings[1]) > cos(
        resp.embeddings[0], resp.embeddings[2]
    )


def test_format_trace_markdown_includes_metrics():
    s = TraceSummary(
        2,
        ["search_flights"],
        120,
        45,
        80,
        40,
        512.3,
        "Xong",
        ["reply_start", "reply_end"],
    )
    md = format_trace_markdown(s, title="Demo")
    assert "search_flights" in md and "80" in md and "120" in md


def test_local_embedding_server_openai_compatible():
    base_url, shutdown = start_local_embedding_server()
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["dimensions"] == 384

        req = urllib.request.Request(
            f"{base_url}/v1/embeddings",
            data=json.dumps({"input": ["xin chào Đà Lạt", "hà nội mùa thu"]}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["object"] == "list"
        assert len(payload["data"]) == 2
        assert len(payload["data"][0]["embedding"]) == 384
    finally:
        shutdown()


def test_local_embedding_server_validation_and_edge_cases():
    class _SpyEmbeddingModel:
        model = "spy-model"
        dimensions = 3
        calls: list[list[str]] = []

        def embed_sync(self, texts: list[str]) -> tuple[list[list[float]], float]:
            self.calls.append(texts)
            raise AssertionError(f"embed_sync should not be called, got {texts!r}")

    spy = _SpyEmbeddingModel()
    base_url, shutdown = start_local_embedding_server(spy)  # type: ignore[arg-type]
    parsed = urlsplit(base_url)

    def _request(
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    try:
        # Query string stripped on /health
        status, health = _request("GET", "/health?ping=1")
        assert status == 200
        assert health == {"status": "ok", "model": "spy-model", "dimensions": 3}

        # Malformed JSON -> 400
        status, _ = _request(
            "POST",
            "/v1/embeddings",
            body=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400

        # Missing `input` -> 400
        status, _ = _request(
            "POST",
            "/v1/embeddings",
            body=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400

        # Non-list/int `input` and mixed-type list `input` -> 400
        for bad_input in (123, {"a": 1}, ["ok", 2]):
            status, _ = _request(
                "POST",
                "/v1/embeddings",
                body=json.dumps({"input": bad_input}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400, f"Expected 400 for input={bad_input!r}, got {status}"

        # Invalid/negative Content-Length -> 400; oversized -> 413
        status, _ = _request(
            "POST",
            "/v1/embeddings",
            headers={"Content-Type": "application/json", "Content-Length": "abc"},
        )
        assert status == 400
        status, _ = _request(
            "POST",
            "/v1/embeddings",
            headers={"Content-Type": "application/json", "Content-Length": "-1"},
        )
        assert status == 400
        status, _ = _request(
            "POST",
            "/v1/embeddings",
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(MAX_BODY_BYTES + 1),
            },
        )
        assert status == 413

        # Empty input list -> 200 with data: [] and without calling embed_sync
        status, payload = _request(
            "POST",
            "/v1/embeddings?mode=test",
            body=json.dumps({"input": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert payload["data"] == []
        assert spy.calls == []
    finally:
        shutdown()


def test_placeholder_deepseek_key_rejected(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    sample_env = tmp_path / ".env"
    sample_env.write_text("DEEPSEEK_API_KEY=your_deepseek_api_key_here\n", encoding="utf-8")
    assert has_deepseek_api_key(env_path=sample_env) is False
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load_deepseek_credential(env_path=sample_env)


def test_env_model_overrides_and_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-dummy-key-offline")

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "DEEPSEEK_MODEL=deepseek-reasoner\n"
        "LOCAL_EMBEDDING_MODEL=minishlab/potion-multilingual-128M\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(shared_config, "_REPO_ROOT", tmp_path)

    # 1. Default `.env` is read when os.environ does not set the override
    llm_from_dotenv = create_deepseek_model()
    emb_from_dotenv = LocalEmbeddingModel()
    assert llm_from_dotenv.model == "deepseek-reasoner"
    assert emb_from_dotenv.model == "minishlab/potion-multilingual-128M"
    assert emb_from_dotenv.dimensions == 256

    # 2. os.environ wins over `.env`
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setenv("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL)
    assert create_deepseek_model().model == "deepseek-chat"
    assert LocalEmbeddingModel().model == DEFAULT_LOCAL_EMBEDDING_MODEL

    # 3. Explicit constructor argument wins over both
    assert create_deepseek_model(model="deepseek-reasoner").model == "deepseek-reasoner"
    assert (
        LocalEmbeddingModel(model="minishlab/potion-multilingual-128M").model
        == "minishlab/potion-multilingual-128M"
    )

    # 4. Empty `.env` falls back to code defaults
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_EMBEDDING_MODEL", raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    assert create_deepseek_model(env_path=empty_env).model == DEFAULT_DEEPSEEK_MODEL
    assert LocalEmbeddingModel(env_path=empty_env).model == DEFAULT_LOCAL_EMBEDDING_MODEL


def test_env_example_embedding_models_supported():
    from fastembed import TextEmbedding

    repo_root = Path(__file__).resolve().parents[3]
    env_example = (repo_root / ".env.example").read_text(encoding="utf-8")
    supported = {m["model"] for m in TextEmbedding.list_supported_models()}
    models = re.findall(
        r"^\s*#?\s*LOCAL_EMBEDDING_MODEL\s*=\s*(\S+)\s*$",
        env_example,
        flags=re.MULTILINE,
    )
    assert models, "Không tìm thấy LOCAL_EMBEDDING_MODEL trong .env.example"
    for model_name in models:
        assert model_name in supported, (
            f"Model '{model_name}' trong .env.example không nằm trong danh sách fastembed hỗ trợ"
        )


@pytest.mark.asyncio
async def test_live_deepseek_smoke():
    if not has_deepseek_api_key():
        pytest.skip("Chưa cấu hình DEEPSEEK_API_KEY trong môi trường hoặc .env")
    model = create_deepseek_model(temperature=0.0, max_tokens=64)
    agent = Agent(
        name="smoke_tester",
        system_prompt="Bạn là trợ lý ngắn gọn. Trả lời bằng tiếng Việt trong 1 câu.",
        model=model,
    )
    summary = await collect_agent_trace(
        agent,
        UserMsg(name="user", content="Hãy trả lời đúng một từ: SẴN_SÀNG"),
    )
    assert summary.final_text.strip() != ""
    assert summary.input_tokens > 0
    assert summary.output_tokens > 0
    assert summary.turns >= 1
    assert "reply_start" in summary.events
    assert "reply_end" in summary.events
