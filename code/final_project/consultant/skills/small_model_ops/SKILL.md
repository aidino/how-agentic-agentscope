---
name: small_model_ops
description: Quy tắc tối ưu ngữ cảnh, tool calling và vận hành ổn định cho mô hình nhỏ local (Gemma 4 E4B/E2B) trên GPU 8 GB VRAM.
---

# Tối ưu Vận hành Mô hình Nhỏ Local (`small_model_ops`)

Áp dụng khi hệ thống chạy trên `vLLM` hoặc `llama-server` GGUF (`google/gemma-4-E4B` / `E2B`, RTX 3070 8 GB VRAM, cửa sổ ngữ cảnh `4k–8k`).

## 1. Ngân sách ngữ cảnh & Cách ly pha

- Giữ đầu vào mỗi lượt **<= 3.500 token** (Grounding Packet <= 1.800 token; Error Repair Packet <= 600 token).
- Không dồn tra cứu RAG + thiết kế kiến trúc + viết 3 file code vào chung 1 cửa sổ hội thoại. Tách pha qua `SOPEngine` tuyến tính (mỗi micro-agent chỉ nhận đúng dữ liệu cần thiết của bước đó).
- Bật `Offloader` + `ContextConfig` để đẩy output tool dài (log server, kết quả RAG) ra đĩa và chỉ đưa bản tóm tắt gọn vào context.
- Giữ system prompt và schema tool **tĩnh ở đầu prompt** để tận dụng `--enable-prefix-caching`.

## 2. Tool calling & Kiểm soát vòng lặp

- Đặt tối đa **<= 4 tool / agent** và đặt `parallel_tool_calls=False` ở backend local để giảm lỗi parse JSON và tránh ghi đè file.
- Chặn chi phí ẩn sau mỗi lượt: mặc định dùng truy xuất ký ức **0-LLM** (`memory_search` + daily card xác định) thay vì `ReMeMiddleware.on_reply()` tự gọi thêm LLM.
- Tự sửa lỗi trong sandbox giới hạn tối đa **2 vòng sửa** (`max_attempts=3`); gói lỗi trả về chỉ gồm tên file, số dòng, traceback rút gọn và chữ ký API đúng.

## 3. Làm sạch đầu ra & Xử lý sự cố VRAM

- Trước khi trích xuất mã Python hoặc ghi `BLUEPRINT.md`, lọc bỏ thẻ `<|channel>thought...<channel|>` ở ngoài fenced code block (`strip_gemma_thought_channels`) và ngoài string literal/comment trong code Python thô (`strip_python_thought_channels`).
- Chạy single-flight (`asyncio.Semaphore(1)`) trên backend local để tránh 2 request đồng thời gây OOM 8 GB VRAM.
- Nếu `vLLM` kèm `--cpu-offload-gb` lỗi engine hoặc quá chậm trên 8 GB VRAM, chuyển sang `serve_llama_gguf.sh` (GGUF Q4_0 ~4,80 GiB) trên cùng cổng `http://127.0.0.1:8000/v1` hoặc đổi `--backend deepseek` mà không sửa code ứng dụng.
