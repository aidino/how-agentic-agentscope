"""Gói travel_assistant v1 sử dụng trực tiếp AgentScope 2.0.13."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chapter01.travel_assistant.main import create_travel_agent, run_trip_request
    from chapter01.travel_assistant.tools import build_travel_toolkit

__all__ = [
    "build_travel_toolkit",
    "create_travel_agent",
    "run_trip_request",
]


def __getattr__(name: str) -> Any:
    """Nạp lười để tránh RuntimeWarning khi chạy `python -m chapter01.travel_assistant.main`."""
    if name == "build_travel_toolkit":
        from chapter01.travel_assistant.tools import build_travel_toolkit

        return build_travel_toolkit
    if name in ("create_travel_agent", "run_trip_request"):
        from chapter01.travel_assistant import main as _main

        return getattr(_main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
