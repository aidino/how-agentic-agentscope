"""Trình kiểm tra schema offline cho YAML `Trinity-RFT==0.6.0` và `TuFT==0.2.2`.

Các quy tắc kiểm tra đối chiếu trực tiếp từ mã nguồn chính thức:
- `agentscope-ai/Trinity-RFT` tag `v0.6.0`: `trinity/common/config.py`, `constants.py`,
  `config_validator.py`, và `trinity/algorithm/advantage_fn/gigpo_advantage.py`.
- `agentscope-ai/TuFT` tag `v0.2.2`: `src/tuft/config.py` và `config/tuft_config.example.yaml`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TRINITY_SECTIONS = (
    "mode",
    "model",
    "cluster",
    "explorer",
    "buffer",
    "trainer",
    "algorithm",
)

VALID_TRINITY_MODES = {"explore", "train", "both", "bench", "serve", "colocate"}
VALID_TRINITY_ALGORITHMS = {
    "ppo",
    "grpo",
    "multi_step_grpo",
    "gigpo",
    "dapo",
    "rloo",
    "remax",
    "reinforce",
    "reinforce_plus_plus",
    "opmd",
    "sft",
    "dpo",
}
VALID_STORAGE_TYPES = {"file", "sql", "queue"}
VALID_CONCURRENT_MODES = {"sequential", "asynchronous", "multi-threading"}
VALID_ENGINE_TYPES = {"vllm", "sglang", "tinker", "external"}
VALID_TRAINER_STRATEGIES = {"fsdp", "fsdp2", "megatron"}
VALID_SYNC_STYLES = {
    "fixed",
    "trainer_driven",
    "explorer_driven",
    "fully_async",
    "dynamic_by_explorer",
    "dynamic_by_trainer",
}
VALID_SYNC_METHODS = {"nccl", "checkpoint", "memory", "online", "offline"}
VALID_LOSS_AGG_MODES = {
    "token-mean",
    "seq-mean-token-sum",
    "seq-mean-token-mean",
    "seq-mean-token-sum-norm",
}
VALID_GIGPO_FNORM = {"std", "none"}
VALID_TUFT_CAPABILITIES = {"training", "sampling"}
VALID_TUFT_BACKENDS = {"hf", "fsdp"}
VALID_TUFT_PERSISTENCE = {"DISABLE", "REDIS", "FILE"}


def _load_yaml_dict(yaml_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not yaml_path.is_file():
        return None, [f"Không tìm thấy tệp cấu hình: {yaml_path}"]
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return None, [f"Lỗi cú pháp YAML: {exc}"]
    if not isinstance(raw, dict):
        return None, ["Nội dung YAML gốc phải là mapping (dict)."]
    return raw, []


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_positive_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and val > 0
    )


def _is_positive_numeric_or_str(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, str):
        try:
            num = float(val)
        except (TypeError, ValueError):
            return False
        return math.isfinite(num) and num > 0
    return _is_positive_number(val)


def validate_trinity_config(yaml_path: Path) -> list[str]:
    """Kiểm tra file YAML cấu hình theo schema `Trinity-RFT==0.6.0`.

    Returns:
        Danh sách lỗi (rỗng `[]` nếu hoàn toàn hợp lệ).
    """
    data, errors = _load_yaml_dict(Path(yaml_path))
    if data is None:
        return errors

    for section in REQUIRED_TRINITY_SECTIONS:
        if section not in data or data[section] is None:
            errors.append(f"Thiếu mục bắt buộc ở cấp gốc: `{section}`.")

    # 1. mode
    mode = data.get("mode")
    if mode is not None and mode not in VALID_TRINITY_MODES:
        errors.append(
            f"`mode` không hợp lệ: {mode!r}. Giá trị hợp lệ: {sorted(VALID_TRINITY_MODES)}."
        )

    # 2. model
    model = data.get("model")
    if isinstance(model, dict):
        model_path = model.get("model_path")
        if not isinstance(model_path, str) or not model_path.strip():
            errors.append("`model.model_path` phải là chuỗi không rỗng.")
        max_model_len = model.get("max_model_len")
        if max_model_len is not None and not _is_positive_int(max_model_len):
            errors.append("`model.max_model_len` phải là số nguyên dương.")
    elif "model" in data:
        errors.append("`model` phải là mapping.")

    # 3. cluster
    cluster = data.get("cluster")
    if isinstance(cluster, dict):
        if not _is_positive_int(cluster.get("node_num")):
            errors.append("`cluster.node_num` phải là số nguyên >= 1.")
        if not _is_positive_int(cluster.get("gpu_per_node")):
            errors.append("`cluster.gpu_per_node` phải là số nguyên >= 1.")
    elif "cluster" in data:
        errors.append("`cluster` phải là mapping.")

    # 4. algorithm
    alg = data.get("algorithm")
    if isinstance(alg, dict):
        alg_type = alg.get("algorithm_type")
        if alg_type not in VALID_TRINITY_ALGORITHMS:
            errors.append(
                f"`algorithm.algorithm_type` không hợp lệ: {alg_type!r}."
            )
        repeat_times = alg.get("repeat_times")
        if not _is_positive_int(repeat_times):
            errors.append("`algorithm.repeat_times` phải là số nguyên >= 1.")
        elif alg_type in {"grpo", "multi_step_grpo", "gigpo"} and repeat_times < 2:
            errors.append(
                f"`algorithm.repeat_times` phải >= 2 cho thuật toán nhóm `{alg_type}` (hiện là {repeat_times})."
            )

        loss_agg = alg.get("loss_agg_mode")
        if loss_agg is not None and loss_agg not in VALID_LOSS_AGG_MODES:
            errors.append(
                f"`algorithm.loss_agg_mode` không hợp lệ: {loss_agg!r}."
            )

        if alg_type == "gigpo":
            adv_fn = alg.get("advantage_fn")
            if adv_fn != "gigpo":
                errors.append(
                    f"Với `algorithm_type: gigpo`, `algorithm.advantage_fn` phải là 'gigpo' (hiện là {adv_fn!r})."
                )
            adv_args = alg.get("advantage_fn_args") or {}
            if not isinstance(adv_args, dict):
                errors.append("`algorithm.advantage_fn_args` phải là mapping.")
            else:
                omega = adv_args.get("omega")
                if omega is not None and (
                    not isinstance(omega, (int, float))
                    or isinstance(omega, bool)
                    or not math.isfinite(omega)
                    or omega < 0
                ):
                    errors.append("`algorithm.advantage_fn_args.omega` phải là số hữu hạn >= 0.")
                gamma = adv_args.get("gamma")
                if gamma is not None and (
                    not isinstance(gamma, (int, float))
                    or isinstance(gamma, bool)
                    or not (0 < gamma <= 1)
                ):
                    errors.append("`algorithm.advantage_fn_args.gamma` phải nằm trong (0, 1].")
                fnorm = adv_args.get("fnorm")
                if fnorm is not None and fnorm not in VALID_GIGPO_FNORM:
                    errors.append(
                        f"`algorithm.advantage_fn_args.fnorm` không hợp lệ: {fnorm!r}. Chỉ chấp nhận 'std' hoặc 'none'."
                    )
                epsilon = adv_args.get("epsilon")
                if epsilon is not None and not _is_positive_numeric_or_str(epsilon):
                    errors.append("`algorithm.advantage_fn_args.epsilon` phải là số hữu hạn > 0.")

        opt = alg.get("optimizer")
        if isinstance(opt, dict) and "lr" in opt:
            if not _is_positive_numeric_or_str(opt["lr"]):
                errors.append("`algorithm.optimizer.lr` phải là số hữu hạn dương.")
    elif "algorithm" in data:
        errors.append("`algorithm` phải là mapping.")

    # 5. buffer
    buf = data.get("buffer")
    if isinstance(buf, dict):
        if not _is_positive_int(buf.get("batch_size")):
            errors.append("`buffer.batch_size` phải là số nguyên >= 1.")
        if not _is_positive_int(buf.get("total_epochs")):
            errors.append("`buffer.total_epochs` phải là số nguyên >= 1.")
        tbs = buf.get("train_batch_size")
        if tbs is not None and not _is_positive_int(tbs):
            errors.append("`buffer.train_batch_size` phải là số nguyên >= 1.")
        batch_size = buf.get("batch_size")
        repeat_times = alg.get("repeat_times") if isinstance(alg, dict) else None
        if (
            tbs is not None
            and _is_positive_int(tbs)
            and _is_positive_int(batch_size)
            and _is_positive_int(repeat_times)
        ):
            group_batch = batch_size * repeat_times
            if tbs % group_batch != 0:
                errors.append(
                    f"`buffer.train_batch_size` ({tbs}) phải chia hết cho "
                    f"`buffer.batch_size * algorithm.repeat_times` ({batch_size} * {repeat_times} = {group_batch})."
                )

        exp_in = buf.get("explorer_input")
        if not isinstance(exp_in, dict) or not isinstance(exp_in.get("taskset"), dict):
            errors.append("`buffer.explorer_input.taskset` bắt buộc phải được cấu hình.")
        else:
            ts = exp_in["taskset"]
            for key in ("name", "path", "default_workflow_type"):
                if not isinstance(ts.get(key), str) or not ts.get(key).strip():
                    errors.append(f"`buffer.explorer_input.taskset.{key}` phải là chuỗi không rỗng.")
            if ts.get("storage_type") not in VALID_STORAGE_TYPES:
                errors.append(
                    f"`buffer.explorer_input.taskset.storage_type` không hợp lệ: {ts.get('storage_type')!r}."
                )

        trn_in = buf.get("trainer_input")
        if not isinstance(trn_in, dict) or not isinstance(trn_in.get("experience_buffer"), dict):
            errors.append("`buffer.trainer_input.experience_buffer` bắt buộc phải được cấu hình.")
        else:
            eb = trn_in["experience_buffer"]
            if not isinstance(eb.get("name"), str) or not eb.get("name").strip():
                errors.append("`buffer.trainer_input.experience_buffer.name` phải là chuỗi không rỗng.")
            if eb.get("storage_type") not in VALID_STORAGE_TYPES:
                errors.append(
                    f"`buffer.trainer_input.experience_buffer.storage_type` không hợp lệ: {eb.get('storage_type')!r}."
                )
    elif "buffer" in data:
        errors.append("`buffer` phải là mapping.")

    # 6. explorer
    explorer = data.get("explorer")
    if isinstance(explorer, dict):
        if "runner_per_model" in explorer and not _is_positive_int(explorer.get("runner_per_model")):
            errors.append("`explorer.runner_per_model` phải là số nguyên >= 1.")
        cm = explorer.get("concurrent_mode")
        if cm is not None and cm not in VALID_CONCURRENT_MODES:
            errors.append(f"`explorer.concurrent_mode` không hợp lệ: {cm!r}.")
        rm = explorer.get("rollout_model")
        if isinstance(rm, dict):
            et = rm.get("engine_type")
            if et is not None and et not in VALID_ENGINE_TYPES:
                errors.append(f"`explorer.rollout_model.engine_type` không hợp lệ: {et!r}.")
            tp = rm.get("tensor_parallel_size")
            if tp is not None and not _is_positive_int(tp):
                errors.append("`explorer.rollout_model.tensor_parallel_size` phải >= 1.")
    elif "explorer" in data:
        errors.append("`explorer` phải là mapping.")

    # 7. trainer
    trainer = data.get("trainer")
    if isinstance(trainer, dict):
        tt = trainer.get("trainer_type")
        if tt is not None and tt != "verl":
            errors.append(f"`trainer.trainer_type` không hợp lệ trong Trinity-RFT v0.6.0: {tt!r}.")
        ts_strat = trainer.get("trainer_strategy")
        if ts_strat is not None and ts_strat not in VALID_TRAINER_STRATEGIES:
            errors.append(f"`trainer.trainer_strategy` không hợp lệ: {ts_strat!r}.")
        if "grad_clip" in trainer and not _is_positive_number(trainer.get("grad_clip")):
            errors.append("`trainer.grad_clip` phải là số dương.")
    elif "trainer" in data:
        errors.append("`trainer` phải là mapping.")

    # 8. synchronizer (optional)
    sync = data.get("synchronizer")
    if isinstance(sync, dict):
        if sync.get("sync_style") is not None and sync.get("sync_style") not in VALID_SYNC_STYLES:
            errors.append(f"`synchronizer.sync_style` không hợp lệ: {sync.get('sync_style')!r}.")
        if sync.get("sync_method") is not None and sync.get("sync_method") not in VALID_SYNC_METHODS:
            errors.append(f"`synchronizer.sync_method` không hợp lệ: {sync.get('sync_method')!r}.")
        if "sync_interval" in sync and not _is_positive_int(sync.get("sync_interval")):
            errors.append("`synchronizer.sync_interval` phải >= 1.")

    return errors


def validate_tuft_config(
    yaml_path: Path,
    *,
    require_rl_capabilities: bool = False,
) -> list[str]:
    """Kiểm tra file YAML cấu hình máy chủ `TuFT==0.2.2`."""
    data, errors = _load_yaml_dict(Path(yaml_path))
    if data is None:
        return errors

    models = data.get("supported_models")
    if not isinstance(models, list) or not models:
        errors.append("`supported_models` phải là danh sách không rỗng.")
    else:
        for idx, item in enumerate(models):
            prefix = f"supported_models[{idx}]"
            if not isinstance(item, dict):
                errors.append(f"`{prefix}` phải là mapping.")
                continue
            for key in ("model_name", "model_path"):
                if not isinstance(item.get(key), str) or not item.get(key).strip():
                    errors.append(f"`{prefix}.{key}` phải là chuỗi không rỗng.")
            if not _is_positive_int(item.get("max_model_len")):
                errors.append(f"`{prefix}.max_model_len` phải là số nguyên >= 1.")

            caps = item.get("capabilities")
            if caps is not None:
                if not isinstance(caps, list) or not caps or not set(caps).issubset(VALID_TUFT_CAPABILITIES):
                    errors.append(
                        f"`{prefix}.capabilities` phải là tập con không rỗng của {sorted(VALID_TUFT_CAPABILITIES)}."
                    )
                elif require_rl_capabilities and not VALID_TUFT_CAPABILITIES.issubset(set(caps)):
                    errors.append(
                        f"`{prefix}.capabilities` cho on-policy RL bắt buộc gồm cả 'training' và 'sampling'."
                    )
            backend = item.get("training_backend")
            if backend is not None and backend not in VALID_TUFT_BACKENDS:
                errors.append(f"`{prefix}.training_backend` không hợp lệ: {backend!r}.")
            if "max_lora_rank" in item and not _is_positive_int(item.get("max_lora_rank")):
                errors.append(f"`{prefix}.max_lora_rank` phải >= 1.")
            if "lora_alpha_ratio" in item and not _is_positive_int(item.get("lora_alpha_ratio")):
                errors.append(f"`{prefix}.lora_alpha_ratio` phải >= 1.")

    persistence = data.get("persistence")
    if isinstance(persistence, dict):
        pmode = persistence.get("mode")
        if pmode is not None and pmode not in VALID_TUFT_PERSISTENCE:
            errors.append(f"`persistence.mode` không hợp lệ: {pmode!r}.")

    return errors
