"""Tiện ích dùng chung tối giản cho giáo trình how-agentic-agentscope.

Chỉ cung cấp cấu hình DeepSeek, local embedding và hiển thị trace sự kiện.
Không bọc lại các primitive cốt lõi của AgentScope 2.0.13 (Agent, Toolkit, Middleware...).
"""

from shared.config import (
    create_deepseek_model,
    has_deepseek_api_key,
    load_deepseek_credential,
    read_env_value,
)
from shared.embeddings import (
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    LocalEmbeddingCredential,
    LocalEmbeddingModel,
    start_local_embedding_server,
)
from shared.trace_view import (
    TraceSummary,
    collect_agent_trace,
    format_trace_markdown,
)

__all__ = [
    "DEFAULT_LOCAL_EMBEDDING_MODEL",
    "LocalEmbeddingCredential",
    "LocalEmbeddingModel",
    "TraceSummary",
    "collect_agent_trace",
    "create_deepseek_model",
    "format_trace_markdown",
    "has_deepseek_api_key",
    "load_deepseek_credential",
    "read_env_value",
    "start_local_embedding_server",
]
