"""Tích hợp cấu hình và workflow mẫu chuẩn `Trinity-RFT==0.6.0` (không kéo PyTorch/vLLM/Ray)."""

from chapter08.trinity_rft.validate_config import (
    validate_trinity_config,
    validate_tuft_config,
)

__all__ = [
    "validate_trinity_config",
    "validate_tuft_config",
]
