# Brief Biên tập: Bộ giới hạn tốc độ bất đồng bộ (`AsyncTokenBucketRateLimiter`)

## Mục tiêu sản phẩm
Đội biên tập **Tech Editorial & Code Studio** cần sản xuất **2 tệp** đồng bộ tuyệt đối trong workspace:

1. **`rate_limiter.py`** — Mã nguồn Python 3.12 thuần thư viện chuẩn (stdlib only, không cài thêm gói ngoài):
   - Định nghĩa lớp `AsyncTokenBucketRateLimiter` theo thuật toán **Token Bucket**:
     - `__init__(self, rate: float, capacity: float)` (kiểm tra `rate > 0` và `capacity > 0`, nếu không raise `ValueError`).
     - `try_acquire(self, tokens: float = 1.0) -> bool`: không block; trả `True` và trừ token nếu đủ, `False` nếu thiếu.
     - `async def acquire(self, tokens: float = 1.0) -> float`: đợi không đồng bộ bằng `asyncio.sleep` cho tới khi đủ token, dùng `time.monotonic()` và `asyncio.Lock()`, trả về tổng thời gian đã đợi (giây).
     - Kiểm tra `tokens <= 0` hoặc `tokens > capacity` thì raise `ValueError` để tránh deadlock.
   - Có khối `if __name__ == "__main__":` chạy thử nghiệm nhỏ bằng `asyncio.run(...)` chứng minh:
     - burst ban đầu đi qua ngay,
     - `try_acquire()` trả `False` khi cạn bucket,
     - `acquire()` đợi rồi tiếp tục thành công sau khi nạp lại token.
   - In ra dòng xác nhận ngắn (ví dụ `OK: AsyncTokenBucketRateLimiter verified`).

2. **`article.md`** — Bài viết kỹ thuật tiếng Việt súc tích (khoảng 250–450 từ) gồm đủ các phần:
   - **Bài toán thực tế:** Vì sao gọi API LLM/dịch vụ ngoài bất đồng bộ cần Rate Limiter thay vì `sleep` cứng.
   - **Nguyên lý Token Bucket:** Giải thích `rate`, `capacity`, `time.monotonic()` và cách nạp lại token theo thời gian trôi qua.
   - **Ví dụ sử dụng Python hoàn chỉnh** (trong block ` ```python ... ``` `): gọi đúng tên lớp `AsyncTokenBucketRateLimiter` và các phương thức `try_acquire()` / `acquire()` khớp 100% với `rate_limiter.py`.
   - **Các bẫy edge-case thường gặp:** `tokens > capacity` gây deadlock, dùng đồng hồ tường `time.time()` bị nhảy ngược NTP, thiếu `asyncio.Lock()` gây race condition.

## Tiêu chí nghiệm thu (Acceptance Criteria)
- `rate_limiter.py` parse AST sạch và chạy `python rate_limiter.py` thoát mã `0`.
- `article.md` chỉ nhắc đúng tên lớp/hàm thực sự có trong `rate_limiter.py` (không ghi nhầm tên như `limit_calls` hoặc `rate_limit`).
- Mọi đoạn code ```python``` trong `article.md` đều hợp lệ cú pháp Python.
