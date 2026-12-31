# Hướng dẫn Triển khai Local Gemma 4 (`vLLM` & Dự phòng `llama-server` GGUF) trên RTX 3070 8 GB

Tài liệu này hướng dẫn từng bước thiết lập môi trường suy luận cục bộ tách biệt (`.venv-vllm`) cho **AI-Agent Consultant** (`code/final_project/`), đối chiếu **số liệu đo thực tế trên RTX 3070 8 GB VRAM**, giải thích vì sao **Quyết định 2B (`llama-server` GGUF Q4_0)** thắng áp đảo trên GPU 8 GB trong khi `vLLM` phù hợp GPU ≥ 12–16 GB, và cách chuyển đổi giữa Local ↔ DeepSeek Cloud chỉ bằng **1 cờ CLI hoặc 1 biến môi trường**.

> **Lưu ý an toàn môi trường:** Không bao giờ cài `vLLM` hoặc PyTorch CUDA trực tiếp vào `.venv` gốc của repo. `.venv` gốc luôn giữ cố định Python `3.12` và `agentscope==2.0.13`.

---

## 1. Cấu hình máy đích đã kiểm chứng

| Hạng mục | Giá trị thực tế |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3070 (`8192 MiB` VRAM, PyTorch thấy `7.66 GiB`, driver `595.112.07`) |
| VRAM khi rảnh (idle) | `472–499 MiB` đang dùng (`7341–7369 MiB` trống) |
| RAM / CPU | `30 GiB` RAM (`20 GiB` khả dụng), `16` lõi CPU |
| Dung lượng đĩa trống | `176 GiB` (`install_vllm.sh` báo `175 GiB`) |
| `.venv` gốc repo (giữ nguyên) | Python `3.12.15`, `agentscope==2.0.13`, `httpx 0.29.0`, `openai 3.76.1`, `pytest 9.2.0` |
| `.venv-vllm` tách biệt | Python `3.12.15`, `vllm 0.36.0`, `torch 2.14.0+cu130` (`cuda_available=True`), `huggingface-hub 2.9.0`, `hf-transfer 0.1.9`, `hf-xet 1.8.2` |
| `llama.cpp` prebuilt (2B) | Release `b13844` (`llama-b13844-bin-ubuntu-cuda-12.8-x64.tar.gz` `233.6 MB` + `cudart-llama-b13844-bin-ubuntu-cuda-12.8-x64.tar.gz` `566.8 MB`) tại `.venv-vllm/llama-cpp/` |
| Công cụ tải & sandbox | `/home/dino/.local/bin/hf` (`2.4.0`), `/usr/bin/bwrap` |

---

## 2. Bài toán VRAM trên RTX 3070 8 GB: `w4a16-ct` vs `q4_0-gguf`

Tất cả 4 checkpoint Gemma 4 QAT chính thức của Google trên Hugging Face đều **ungated** (`gated=False`, không cần token HF). Kích thước tệp thực tế đã kiểm chứng:

| Hugging Face Repo | Tổng dung lượng | Tệp trọng số chính | Gắn với engine |
| --- | ---: | :--- | --- |
| `google/gemma-4-E4B-it-qat-w4a16-ct` | `10.75 GiB` | `model.safetensors` (`10.72 GiB`) | `vLLM` (`e4b`) |
| `google/gemma-4-E2B-it-qat-w4a16-ct` | `7.78 GiB` | `model.safetensors` (`7.75 GiB`) | `vLLM` (`e2b`) |
| `google/gemma-4-E4B-it-qat-q4_0-gguf` | `5.72 GiB` | `gemma-4-E4B_q4_0-it.gguf` (`4.80 GiB` / `5,139,117,224` B) + `mmproj` (`0.92 GiB`) | `llama-server` (`e4b`, **2B**) |
| `google/gemma-4-E2B-it-qat-q4_0-gguf` | `4.04 GiB` | `gemma-4-E2B_q4_0-it.gguf` (`3.12 GiB`) + `mmproj` (`0.92 GiB`) | `llama-server` (`e2b`, **2B**) |

**Vì sao `w4a16-ct` không vừa 8 GB VRAM ngay cả khi bật `--cpu-offload-gb`?**
- RTX 3070 chỉ còn khoảng `7.17–7.3 GiB` khả dụng trên GPU (`7.66 GiB` PyTorch usable trừ VRAM hệ điều hành).
- Trên `vLLM 0.36.0`, các phần **không lượng tử hóa `bf16`** (vision tower, `embed_tokens_per_layer`, `lm_head`) bắt buộc nằm lại trên GPU; cơ chế `UVAOffloader` thực tế chỉ đẩy được `0.32 GiB` (với `e4b`) và bị chặn trần ở **`1.29 GiB`** (với `e2b`, kể cả khi tăng `--cpu-offload-gb` từ `2` lên `4`).
- Kết quả: `e2b` vẫn chiếm `6.1 GiB` trọng số trên GPU → bộ nhớ KV cache còn lại là **`-0.33 GiB`** → sập lúc khởi động.
- Ngược lại, `serve_llama_gguf.sh` **không tải `mmproj` (`0.92 GiB`)** vì Consultant chỉ dùng văn bản; tệp `gemma-4-E4B_q4_0-it.gguf` chỉ nặng **`4.80 GiB`**, nạp trọn 100% lên GPU (`-ngl 99`) với `3680–3792 / 8192 MiB` VRAM thực tế (`~3.25 GiB` trên idle), chừa hơn **`4 GiB` VRAM trống** cho KV cache **`-c 12288`**!

---

## 3. Bảng so sánh đo đạc thực tế (RTX 3070 8 GB + DeepSeek Cloud)

Toàn bộ số liệu dưới đây được thu trực tiếp trong Task 7 (các log thô lưu tại `code/final_project/outputs/live_traces/`, đã gitignore):

| Engine / Profile | Mô hình | Cờ chính | Khởi động | Kết quả | GPU VRAM | CPU Offload | Ghi chú kỹ thuật |
| --- | --- | --- | ---: | :--- | :--- | ---: | :--- |
| `vLLM 0.36.0` `e4b` | `gemma-4-E4B-it-qat-w4a16-ct` (`10.75 GiB`) | `--cpu-offload-gb 5 --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager --limit-mm-per-prompt '{"image":0,"audio":0}'` | `50s` | **FAIL (OOM)** | `7.09 / 7.66 GiB` | `0.32 GiB` | `torch.OutOfMemoryError` tại `Gemma4RotaryEmbedding` (`Tried to allocate 128.00 MiB`). |
| `vLLM 0.36.0` `e2b` | `gemma-4-E2B-it-qat-w4a16-ct` (`7.78 GiB`) | `--cpu-offload-gb 2 --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager` | `626s` (`509.25s` DL + `21.88s` load) | **FAIL (KV cache)** | `6.1 GiB` weights | `1.29 GiB` | `Available KV cache memory: -0.33 GiB` (`ValueError: No available memory for the cache blocks`). |
| `vLLM 0.36.0` `e2b` (`offload=4`) | `gemma-4-E2B-it-qat-w4a16-ct` (cached) | `--cpu-offload-gb 4 --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager` | `90s` (`31.77s` load) | **FAIL (KV cache)** | `6.1 GiB` weights | `1.29 GiB` | `UVAOffloader` vẫn chặn ở `1.29 GiB`; KV cache còn `-0.33 GiB`. |
| **`llama-server b13844` CUDA 12.8 `e4b` (2B)** | **`gemma-4-E4B_q4_0-it.gguf` (`4.80 GiB`)** | `--jinja -c 8192 -ngl 99` (sau nâng mặc định lên **`-c 12288`**) | **`1.73s`** (sau tải; `<3s` lên `/v1/models`) | **PASS (4/4 probe)** | **`3680–3724 / 8192 MiB`** (`-c 8192`); **`3764–3792 / 8192 MiB`** (`-c 12288`) | N/A | `n_slots=4, kv_unified=true`, peak GPU util `98%`, **`~100 tok/s`**, `inline_tag=False`. |
| **DeepSeek Cloud** | `deepseek-chat` | HTTPS API (`DEEPSEEK_API_KEY`, `max_tokens=8192`) | Tức thời | **PASS (2/2 live)** | Cloud (0 MiB local) | N/A | `fast_consult`: `7.70–10.09s` (index cached; `39.02s` lần đầu dựng index); `deep_blueprint`: **`VERIFIED` attempt 1 trong `19.4623s`** (`6 passed in 0.83s` trong `bwrap`). |

### Chi tiết kết quả `probe_vllm.py` trên `llama-server b13844` (Gemma 4 E4B Q4_0)

| Lần đo | Cấu hình | `GET /v1/models` | Plain chat (VN) | Reasoning (`expected=9`) | Tool call (`get_server_metrics`) | VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| Run A | `-c 8192`, `--max-tokens 512` | PASS (`23.2 ms`) | PASS (`4.73s`, `475` tok, **`100.41 tok/s`**, `stop`) | FAIL (`5.026s`, `512` tok, `101.88 tok/s`, `length`, bị cắt giữa suy luận) | PASS (`1.552s`, `153` tok, **`98.57 tok/s`**, `tool_calls`) | `3696 → 3724 / 8192 MiB` |
| Run B | `-c 8192`, `--max-tokens 1024` (mặc định mới) | PASS (`22.5 ms`) | PASS (`4.163s`, `417` tok, **`100.16 tok/s`**, `stop`) | PASS (`5.55s`, `569` tok, **`102.52 tok/s`**, answer `9`) | PASS (`1.54s`, `153` tok, **`99.32 tok/s`**, `{'host': 'prod-web-01', 'metric': 'cpu'}`) | `3696 → 3724 / 8192 MiB` |
| Sau nâng ctx | **`-c 12288`**, `--max-tokens 1024` | PASS (`23.7 ms`) | PASS (`4.356s`, `435` tok, **`99.86 tok/s`**, `stop`) | PASS (`5.606s`, `569` tok, **`101.50 tok/s`**, answer `9`) | PASS (`1.550s`, `153` tok, **`98.70 tok/s`**, `tool_calls`) | `3769 → 3791 / 8192 MiB` (`+67 MiB`) |
| Sau Fix Round 1 (`df9cbb2`) | **`-c 12288`**, `--max-tokens 1024` | PASS (`25.7 ms`) | PASS (`3.536s`, **`98.99 tok/s`**) | PASS (`5.616s`, **`101.32 tok/s`**, answer `9`) | PASS (`1.558s`, **`98.17 tok/s`**, `tool_calls`) | `3764 → 3792 / 8192 MiB` (`4049 MiB` free) |

Ở cả 4 lần đo, `structured_reasoning=True` (server tách suy luận vào `reasoning_content`) và `inline_tag=False` (không rò `<|channel>thought` ra `content`).

---

## 4. Hướng dẫn cài đặt từng bước

### Bước 1: Tạo `.venv-vllm` tách biệt

```bash
bash code/final_project/scripts/install_vllm.sh
```

Script này kiểm tra `nvidia-smi`, `uv`, dung lượng đĩa trống (`MIN_FREE_GIB=25`), tạo `.venv-vllm` (Python `3.12`), đặt `export HF_HUB_DISABLE_XET=1`, cài `vllm`, `huggingface_hub`, `hf-transfer`, in thông tin `torch`/`vllm`/CUDA, rồi tự xác minh `.venv` gốc của repo vẫn giữ đúng `agentscope==2.0.13`. (Thời gian cài thực tế trên máy đích: `3m34s`.)

Biến môi trường tùy chỉnh: `VLLM_VENV_DIR` (mặc định `<repo>/.venv-vllm`), `VLLM_VERSION`, `MIN_FREE_GIB` (mặc định `25`).

### Bước 2A (Khuyến nghị trên RTX 3070 8 GB — Quyết định 2B): Khởi chạy `llama-server` GGUF

```bash
# Profile e4b (mặc định: google/gemma-4-E4B-it-qat-q4_0-gguf, 4.80 GiB)
bash code/final_project/scripts/serve_llama_gguf.sh e4b

# Hoặc profile e2b (google/gemma-4-E2B-it-qat-q4_0-gguf, 3.12 GiB)
bash code/final_project/scripts/serve_llama_gguf.sh e2b
```

Script tự tải bản prebuilt `llama.cpp` Linux x64 (`LLAMA_VARIANT=cuda-12.8`, có thể đổi sang `cuda-13.5`, `vulkan`, `cpu` hoặc ghim `LLAMA_RELEASE_TAG`) vào `.venv-vllm/llama-cpp/`, tải đúng tệp `.gguf` vào `~/.cache/huggingface/gemma4-gguf` (không tải `mmproj`), và chạy đúng lệnh:

```text
llama-server -m <MODEL_PATH> --jinja -c 12288 -ngl 99 --host 127.0.0.1 --port 8000
```

Biến môi trường tùy chỉnh trong `serve_llama_gguf.sh`: `LLAMA_SERVER_BIN`, `LLAMA_CPP_DIR`, `LLAMA_VARIANT` (`cuda-12.8`), `LLAMA_RELEASE_TAG`, `LLAMA_CACHE_DIR`, `LLAMA_FORCE_DOWNLOAD` (`0`), `LLAMA_HOST` (`127.0.0.1`), `LLAMA_PORT` (`8000`), `LLAMA_CTX_SIZE` (`12288`), `LLAMA_NGL` (`99`), `LLAMA_MIN_FREE_GIB` (`8`), `LLAMA_EXTRA_ARGS`.

### Bước 2B (Dành cho GPU ≥ 12–16 GB VRAM): Khởi chạy `vLLM`

```bash
bash code/final_project/scripts/serve_vllm.sh e4b   # 10.75 GiB w4a16-ct
bash code/final_project/scripts/serve_vllm.sh e2b   # 7.78 GiB w4a16-ct
```

Toàn bộ cờ mặc định mà script truyền vào `vllm serve` (đã xác minh khớp verbatim với `vllm 0.36.0`):

- `--host 127.0.0.1 --port 8000`
- `--limit-mm-per-prompt '{"image":0,"audio":0}'` — tắt đầu vào ảnh/âm thanh để dành VRAM cho văn bản & KV cache
- `--max-model-len 8192` — cửa sổ ngữ cảnh tối đa (`VLLM_MAX_MODEL_LEN`)
- `--gpu-memory-utilization 0.85` (`VLLM_GPU_MEM_UTIL`)
- `--cpu-offload-gb 5` cho `e4b` / `2` cho `e2b` (`VLLM_CPU_OFFLOAD_GB`)
- `--enforce-eager` — bỏ qua CUDA graph capture để tiết kiệm VRAM (`VLLM_ENFORCE_EAGER=1`)
- `--enable-prefix-caching` — tái sử dụng KV cache cho phần prefix tĩnh (`VLLM_ENABLE_PREFIX_CACHE=1`)
- `--enable-auto-tool-choice`
- `--tool-call-parser gemma4` (`VLLM_TOOL_CALL_PARSER`)
- `--reasoning-parser gemma4` (`VLLM_REASONING_PARSER`, đặt rỗng để tắt)

Biến môi trường bổ sung: `VLLM_VENV_DIR`, `VLLM_MODEL`, `VLLM_MIN_FREE_GIB` (`15`), `VLLM_EXTRA_ARGS`.

---

## 5. Kiểm tra server bằng `probe_vllm.py`

Trong terminal thứ hai (khi server local đang nghe ở `127.0.0.1:8000`):

```bash
uv run python code/final_project/scripts/probe_vllm.py \
  --base-url http://127.0.0.1:8000/v1 \
  --timeout 180
```

Các cờ đầy đủ:
- `--base-url` (mặc định: `LOCAL_LLM_BASE_URL` / `VLLM_BASE_URL` / `http://127.0.0.1:8000/v1`)
- `--api-key` (mặc định: `LOCAL_LLM_API_KEY` / `VLLM_API_KEY` / `local-vllm`)
- `--model` (tùy chọn; bỏ trống sẽ tự phân giải ID đầu tiên từ `GET /v1/models`)
- `--timeout` (mặc định: `120.0` giây)
- `--max-tokens` (mặc định: **`1024`** — đã nâng từ `512` để `reasoning_check` không bị cắt `finish_reason=length`)
- `--json-only` (chỉ in JSON báo cáo)

`_compute_overall_ok(report)` yêu cầu cả **4/4 bài kiểm tra đều PASS**: `models_endpoint` (`GET /v1/models`), `plain_completion` (2 câu tiếng Việt về sandbox), `reasoning_check` (bài toán RAM ra đáp án `"9"`), và `tool_call_check` (gọi tool `get_server_metrics` với JSON hợp lệ gồm `host` và `metric`), đồng thời in `nvidia-smi` VRAM trước/sau.

Hoặc kiểm tra nhanh qua CLI của Consultant:

```bash
uv run python -m final_project.consultant.cli probe --backend vllm --model "$(curl -s http://127.0.0.1:8000/v1/models | uv run python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
```

---

## 6. Chuyển đổi 1 dòng giữa Local (`vllm` / `llama-server`) ↔ DeepSeek Cloud

Cả `vLLM` lẫn `llama-server` đều cung cấp cùng chuẩn OpenAI `/v1`, nên **không cần sửa một dòng code ứng dụng nào**:

```bash
# Chạy bằng Local Gemma 4 (đang phục vụ ở http://127.0.0.1:8000/v1)
uv run python -m final_project.consultant.cli consult "Nên dùng chương nào để làm Server Monitor Agent?" --backend vllm

# Đổi sang DeepSeek Cloud ngay trên 1 cờ
uv run python -m final_project.consultant.cli consult "Nên dùng chương nào để làm Server Monitor Agent?" --backend deepseek
```

Hoặc đặt cố định trong `.env` (tham khảo `.env.example`):

| Biến môi trường | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `CONSULTANT_BACKEND` | `vllm` | `vllm` (alias `local`) hoặc `deepseek` |
| `VLLM_PROFILE` | `e4b` | `e4b` hoặc `e2b` |
| `LOCAL_LLM_BASE_URL` (hoặc `VLLM_BASE_URL`) | `http://127.0.0.1:8000/v1` | Endpoint OpenAI-compatible cục bộ |
| `LOCAL_LLM_MODEL` (hoặc `VLLM_MODEL`) | Theo profile `LOCAL_PROFILES` | Ghi đè tên model (hữu ích khi dùng GGUF) |
| `LOCAL_LLM_API_KEY` (hoặc `VLLM_API_KEY`) | `local-vllm` | Bearer key cục bộ |
| `LOCAL_LLM_CONTEXT_SIZE` (hoặc `VLLM_CONTEXT_SIZE`) | `8192` | Context size phía client (`test_final_live.py` tự đọc `meta.n_ctx` từ `/v1/models`, vd `12288`) |
| `DEEPSEEK_API_KEY` | *(bắt buộc khi dùng DeepSeek)* | Khóa API DeepSeek Cloud |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Tên model DeepSeek |

> **Mẹo đồng bộ context size:** `serve_llama_gguf.sh` mặc định khởi chạy `llama-server` với `-c 12288`. Khi chạy CLI (`consult`, `blueprint`, `serve`) với server GGUF mặc định, hãy đặt `LOCAL_LLM_CONTEXT_SIZE=12288` (hoặc truyền `--context-size 12288`) để đồng bộ giới hạn ngữ cảnh phía client.

---

## 7. Ma trận xử lý sự cố (Troubleshooting Matrix)

| Triệu chứng / Thông báo lỗi | Nguyên nhân gốc | Cách khắc phục |
| --- | --- | --- |
| `hf-xet==1.8.2` báo `os error 17` khi tải model từ Hugging Face | Xung đột ở backend tải Xet | Các script đã tự đặt `export HF_HUB_DISABLE_XET=1`. Nếu tự chạy `hf download`, hãy thêm `HF_HUB_DISABLE_XET=1` ở đầu lệnh. |
| `torch.OutOfMemoryError` tại `Gemma4RotaryEmbedding` (`vLLM e4b`) | Trọng số `w4a16-ct` `10.75 GiB` + phần `bf16` không lượng tử vượt `7.66 GiB` usable; `UVAOffloader` chỉ đẩy được `0.32 GiB` | Trên GPU 8 GB, chuyển sang `serve_llama_gguf.sh e4b` (4.80 GiB). Muốn chạy `vLLM e4b`, dùng GPU ≥ 12–16 GB VRAM. |
| `ValueError: No available memory for the cache blocks` (`Available KV cache memory: -0.33 GiB`) | `vLLM e2b` vẫn giữ `6.1 GiB` trọng số trên GPU vì `UVAOffloader` chặn trần ở `1.29 GiB` (kể cả `--cpu-offload-gb 4`) | Chuyển sang `serve_llama_gguf.sh e4b` hoặc `e2b`. |
| `vLLM` cảnh báo `FlashInfer kernels are disabled` / ép `TRITON_ATTN` | Thiếu `nvcc`/`ninja` và Gemma 4 dùng heterogeneous head dimensions (`256` sliding / `512` full) | Cảnh báo bình thường khi chạy `vLLM 0.36.0` trên máy không có CUDA toolkit; không ảnh hưởng correctness. |
| `probe_vllm.py` báo `reasoning_check` FAIL với `finish_reason=length` | `max_tokens=512` không đủ cho phần `reasoning_content` dài của Gemma 4 | Dùng mặc định mới `--max-tokens 1024` (đã cập nhật trong `probe_vllm.py`). |
| `llama-server` log `control token 50 '<|tool_response>'` và cảnh báo không có API key / CORS | Tương thích control token Gemma 4 và mặc định local không bật key | Bình thường trên `127.0.0.1`; nếu expose ra mạng khác, đặt firewall/reverse proxy & API key. |
| `Không thể kết nối tới local OpenAI-compatible LLM tại http://127.0.0.1:8000/v1` | Chưa khởi động server local hoặc sai cổng | Chạy `bash code/final_project/scripts/serve_llama_gguf.sh e4b` (hoặc `serve_vllm.sh`), hay thêm `--backend deepseek`. |
| Model rò thẻ `<|channel>thought...<channel|>` trong câu trả lời hoặc code | Một số cấu hình server chưa tách riêng `reasoning_content` | Tầng ứng dụng đã phòng vệ bằng `strip_gemma_thought_channels()` (cho Markdown) và `strip_python_thought_channels()` (giữ nguyên string literal/comment trong `.py`). |
| Cảnh báo `exceeds the model's context length` khi chạy `deep_blueprint` | Ngữ cảnh đầu vào cộng `max_tokens` vượt `context_size` | `serve_llama_gguf.sh` đã nâng mặc định lên `-c 12288` (`+67 MiB` VRAM), và `pipeline.py` dùng `_compute_trigger_ratio(model)` kẹp trong `[0.55, 0.75]` (`0.667 * 12288 = 8196`). |
| Không biết server local còn treo hay giải phóng VRAM chưa | Quên tắt tiến trình nền | Kiểm tra `ss -tlnp \| grep ':8000'`, `pgrep -af 'vllm\|llama-server'`, và `nvidia-smi`. |
