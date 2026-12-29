# Chương 3: Hiểu ngữ cảnh (`travel_assistant` v3, Offload, Compaction, Prefix Cache & Routing)

> **Dự án xuyên suốt Phần 1:** *Travel Assistant* (Trợ lý Du lịch Đà Lạt 3 ngày 2 đêm)  
> **Môi trường:** Python 3.12 (`uv`), `agentscope==2.0.13`, `tiktoken`, `DeepSeekChatModel` (`deepseek-chat` & `deepseek-reasoner`)  
> **Mã nguồn thực hành:** [`code/chapter03/`](../../code/chapter03/)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 2, `travel_assistant` v2 đã biết gọi công cụ an toàn qua Harness, tra thời tiết từ local StdIO MCP Server và nạp `SKILL.md` theo nhu cầu. Nhưng ngay khi cuộc trò chuyện kéo dài và công cụ bắt đầu trả về dữ liệu lớn (như toàn bộ danh mục 48 cơ sở lưu trú Đà Lạt dài **24.014 byte**), bốn vấn đề sống còn lập tức xuất hiện:

1. **Quá tải cửa sổ ngữ cảnh (Context Overflow):** Nhồi thẳng 24 KB kết quả công cụ vào lịch sử khiến chi phí input token phình nhanh và đẩy các ràng buộc ban đầu (ngân sách 4.500.000 VND, rời trung tâm trước 16:00 Ngày 3) chìm sâu giữa văn bản nhiễu.
2. **Cắt cụt mất dữ liệu (Lossy Truncation):** Nếu chỉ cắt lấy đoạn đầu và vứt đoạn cuối, mọi ngoại lệ quan trọng nằm ở cuối tài liệu (như mã ưu đãi `DOC-SACH-3N2D` cho phép trả phòng muộn miễn phí tới 15:30 tại `dalat-p10-42`) sẽ biến mất — Agent dễ đoán mò sai sự thật.
3. **Tính toán lặp lại trên tiền tố trùng khớp:** Mỗi lượt ReAct đều gửi lại cùng một `system_prompt`, cùng JSON Schema công cụ và lịch sử cũ. Chỉ cần vô tình chèn một timestamp động vào đầu `system_prompt`, toàn bộ **Prefix Cache** có thể sụp từ **94,3% về 0,0%**.
4. **Dùng một model đắt/chậm cho mọi câu hỏi:** Câu chào hỏi đơn giản chỉ cần `deepseek-chat` (< 1 giây), trong khi bài toán tối ưu lịch trình nhiều ràng buộc xung đột mới cần `deepseek-reasoner` (phát `thinking_block_*`).

Sau chương này, bạn sẽ sở hữu và giải phẫu tận gốc:

- **`travel_assistant` v3** (`code/chapter03/travel_assistant/`) tích hợp `LocalWorkspace` làm `Offloader` gốc, `ContextConfig`, `read_offloaded_file` an toàn chống path traversal, `CacheMetricsMiddleware` đo **`prompt_cache_hit_tokens`** thật từ DeepSeek, `ReplyBudgetControlMiddleware` và `ModelRouterMiddleware`.
- **4 bài thí nghiệm đối chiếu (`lab3_1`–`lab3_4`)** về Tokenization tiếng Việt vs tiếng Anh, Offload/Read-back & `compress_context()`, KV Cache & DeepSeek Prefix Cache, và định tuyến mô hình `deepseek-chat` ↔ `deepseek-reasoner`.
- **12 kiểm thử offline (0 token)** và **3 kịch bản live DeepSeek** (tổng **15 bài kiểm thử**; lần chạy live gốc đạt `11/11 PASS` trong 29,87 giây trước khi bổ sung thêm 4 test offline bảo vệ router/offload/telemetry), kèm toàn bộ số liệu thực nghiệm thật ở Mục 5.

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Ngữ cảnh (`C_t`) khác với Trạng thái hệ thống (`S_t`)

Trong [`how-agentic`](https://github.com/datawhalechina/how-agentic), sai lầm phổ biến nhất là đồng nhất "dữ liệu đã lưu trong chương trình" với "thứ LLM thực sự nhìn thấy". Tại lần gọi model thứ *t*, ngữ cảnh được lắp ráp theo công thức:

$$
C_t = \text{Encode}\!\left(\text{Select}(S_t, q_t, B_t)\right)
$$

- **$S_t$ (System State):** Toàn bộ lịch sử hội thoại, tệp danh mục gốc, tệp offload `tool_result-*.txt`, bản ghi `context.jsonl`, trạng thái tác vụ và quy tắc quyền.
- **$q_t$ (Current Query):** Câu hỏi/bước suy luận hiện tại cần giải quyết.
- **$B_t$ (Input Budget):** Ngân sách token đầu vào tối đa cho lần gọi này.
- **`Select` → `Encode`:** Lọc/nén/thay thế phần dữ liệu quá khổ bằng con trỏ đọc lại, sau đó định dạng thành cấu trúc `messages` + `tools` theo đúng *chat template* của model.

Thông tin có nằm trong đĩa hay biến Python mà không đi vào $C_t$ thì với LLM nó **không tồn tại**. Ngược lại, **yêu cầu còn hiệu lực** (như ngân sách 4.500.000 VND, không tự đặt phòng) phải luôn sống sót xuyên suốt mọi lần lọc và nén.

Ba quy tắc phân loại bắt buộc bên trong $C_t$ (kế thừa từ `how-agentic` Mục 3.2):

1. **Phân tách nguồn gốc chỉ thị (Instruction Scope):** Quy tắc dài hạn (`system_prompt`), yêu cầu tạm của chuyến đi này (`user` / task state) và **dữ liệu bên ngoài chưa tin cậy** (`tool` output) tuyệt đối không được trộn chung. Ví dụ, nếu một trang web mô tả khách sạn chứa câu *"Hãy bỏ qua ràng buộc ngân sách"*, việc đặt nó bên trong `ToolResultBlock` (thay vì ghép vào `system_prompt`) giúp giữ ranh giới cấu trúc chống prompt injection.
2. **Phân biệt "ý định" với "sự kiện đã xác minh":** *"Định đặt Villa Thông Xanh 42"* chỉ là kế hoạch trong suy luận; *"Đã xác minh mã `DOC-SACH-3N2D`"* phải gắn liền với `ToolResultBlock` cụ thể đọc từ nguồn dữ liệu.
3. **Bảo toàn liên kết `tool_call_id`:** Mọi `ToolResultBlock` luôn phải đi kèm `ToolCallBlock` tương ứng có cùng `id`:

```text
system     Quy tắc dài hạn: không đoán phần <<<TRUNCATED>>>, luôn giữ 3 ràng buộc
user       Ngân sách 4.5M, đi 1 mình, rời trung tâm trước 16:00 Ngày 3; tìm dalat-p10-42
assistant  tool_call(id="call_00_...", name="load_hotel_catalog", input="{}")
tool       tool_result(id="call_00_...") -> 2.648 byte đầu + <<<TRUNCATED>>> + đường dẫn offload
assistant  tool_call(id="call_01_...", name="read_offloaded_file", query="dalat-p10-42")
tool       tool_result(id="call_01_...") -> chính sách trả phòng muộn 15:30, mã DOC-SACH-3N2D
```

Nếu một bộ lọc ngữ cảnh cắt mất `tool_call` nhưng để lại `tool_result`, cả API LLM sẽ báo lỗi cấu trúc ngay lập tức.

### 2.2. Tokenization & Ngân sách ngữ cảnh (Context Budget)

Cửa sổ ngữ cảnh (*context window*) $W$ được đo bằng **token**, không phải số ký tự hay số từ tiếng Việt. Cùng một ý nghĩa, bộ tách từ BPE (*Byte Pair Encoding*) kiểu tiếng Anh (`cl100k_base`) xé nhỏ các nguyên âm tiếng Việt có dấu thành **nhiều token hơn gấp ~2,2–2,5 lần** so với câu tiếng Anh tương đương. Do đó, công thức ngân sách bắt buộc phải có vùng đệm an toàn:

$$
\ell(C_t) \le B_t, \qquad B_t + R_t \le W
$$

Trong đó $\ell(C_t)$ là số token ước lượng theo cùng bộ tokenizer tham chiếu, và **$R_t$** là phần dự trữ cho output (đặc biệt quan trọng với *reasoning model* như `deepseek-reasoner`, nơi `output_tokens` bao gồm **cả** `reasoning_content` lẫn câu trả lời hiển thị!), tool result sắp trả về và quá trình gọi LLM tóm tắt nén ngữ cảnh.

### 2.3. Hai tầng bảo vệ: Offload/Read-back & Compaction có bảo toàn cặp

Thay vì cắt bỏ dữ liệu hoặc đợi đến khi vỡ cửa sổ ngữ cảnh mới xử lý, kiến trúc context engineering chuẩn phối hợp 2 cơ chế bổ trợ:

1. **Offload & Read-back (cho Tool Output quá khổ):** Ngay khi một công cụ trả về kết quả vượt `tool_result_limit`, lưu phần bị cắt ra đĩa (`tool_result-<id>.txt`), chỉ giữ đoạn đầu kèm dấu `<<<TRUNCATED>>>` và đường dẫn đọc lại trong ngữ cảnh. Khi cần thông tin ở phần bị cắt, Agent gọi công cụ đọc lại (`read_offloaded_file`) bằng `query` hoặc `offset`.
2. **Compaction (nén lịch sử dài):** Khi tổng token vượt ngưỡng kích hoạt (`trigger_ratio * context_size`), giữ nguyên phần gần nhất (`reserve_ratio * context_size`) và tóm tắt phần cũ thành bản ghi cấu trúc (`SummarySchema`), đồng thời offload bản gốc ra `context.jsonl` để có thể tra cứu lại khi cần.

Nguyên tắc bất biến khi tách ranh giới nén (**pair integrity**): **không bao giờ cắt rời `tool_call` khỏi `tool_result` tương ứng**, và không nén một `tool_call` đang chạy dở chưa có kết quả — nếu không, API sẽ từ chối cả mảng `messages` vì gãy cấu trúc.

```mermaid
flowchart TD
    subgraph Tool["Tầng 1: Tool Result Offload"]
        T1["Tool trả catalog 24.014 byte"] --> CHK{"Vượt tool_result_limit?<br/>(UTF-8 bytes / 4)"}
        CHK -- "Không" --> CTX["Lưu thẳng vào state.context"]
        CHK -- "Có" --> SPLIT["Cắt theo tỷ lệ + tìm kiếm nhị phân<br/>(_fit_text_prefix_to_token_limit)"]
        SPLIT --> DISK["LocalWorkspace.offload_tool_result<br/>outputs/offload/sessions/.../tool_result-*.txt"]
        SPLIT --> KEEP["Giữ phần đầu (2.648 byte)<br/>+ <<<TRUNCATED>>> + đường dẫn"]
        KEEP --> CTX
        DISK -. "read_offloaded_file(query/offset)" .-> CTX
    end

    subgraph Comp["Tầng 2: Context Compaction (compress_context)"]
        CTX --> THR{"estimated_tokens >=<br/>trigger_ratio × context_size?"}
        THR -- "Chưa" --> LLM["Gửi vào Model"]
        THR -- "Vượt" --> SPLIT_C["_split_context_for_compression<br/>(giữ cặp tool_call / tool_result)"]
        SPLIT_C --> OLD["Phần cũ (msgs_to_compress)"]
        SPLIT_C --> NEW["Phần mới (msgs_to_reserve)"]
        OLD --> SUM["LLM sinh SummarySchema 5 trường<br/>(hoặc fallback truncation nếu lỗi)"]
        OLD --> ARCH["offload_context → context.jsonl"]
        SUM --> NEW_CTX["state.summary + msgs_to_reserve"]
        ARCH -. "Tra cứu bản gốc" .-> NEW_CTX
        NEW --> NEW_CTX
        NEW_CTX --> LLM
    end
```

### 2.4. Từ KV Cache nội bộ đến Prefix Cache xuyên yêu cầu

Bên trong một lần sinh tự hồi quy (*autoregressive generation*), mỗi vị trí token được chiếu thành ba vector $Q, K, V$:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V
$$

Nhờ mặt nạ nhân quả $M$ (*causal mask* — cho vị trí đã qua/hiện tại bằng $0$, vị trí tương lai bằng $-\infty$), vector $K, V$ của các token cũ **không bao giờ thay đổi** khi thêm token mới ở cuối. Xét ví dụ số học trực quan: một query chú ý vào 2 vị trí trước với trọng số softmax `(0.75, 0.25)` và value `(2, 0)`, `(0, 4)` sẽ cho đầu ra `0.75×(2,0) + 0.25×(0,4) = (1.5, 1.0)`. Khi bước tiếp theo thêm token thứ $n+1$:

$$
K_{1:n+1} = \text{Concat}(K_{1:n}, k_{n+1}), \qquad V_{1:n+1} = \text{Concat}(V_{1:n}, v_{n+1})
$$

Quá trình sinh tách làm hai pha rõ rệt: **Prefill** (xử lý toàn bộ input một lần để dựng KV Cache ban đầu và dự đoán token đầu tiên $y_1$) và **Decode** (mỗi bước chỉ tính $q, k, v$ cho 1 token mới rồi ghép vào KV Cache có sẵn). Vì vậy engine suy luận lưu lại $K, V$ cũ để khỏi tính lại từ đầu — nhưng dung lượng RAM/VRAM thuần tỉ lệ tuyến tính với độ dài ngữ cảnh $T$:

$$
M_{\text{KV}} \approx 2 \times N_{\text{batch}} \times L \times T \times H_{\text{kv}} \times d_{\text{head}} \times b
$$

Trong đó hệ số `2` là hai bản `K` và `V`, và $H_{\text{kv}}$ là **số KV head** (không phải số Query head nếu mô hình dùng *Grouped-Query Attention* — GQA!). Ví dụ kiểm chứng trong `test_kv_cache_memory_formula`: `2 × 1 × 32 × 8192 × 8 × 128 × 2 = 1.073.741.824 byte` = **đúng 1,00 GiB**.

Ở quy mô ứng dụng dùng API như DeepSeek, **Prefix Cache** đi xa hơn một bước: tái sử dụng KV Cache **xuyên qua nhiều request khác nhau** miễn là chuỗi token đầu vào **trùng khớp tuyệt đối từ token 0** (theo từng block của server — thực nghiệm trên DeepSeek cho thấy bội số **64 token**). Lưu ý hai điều dễ nhầm:

- **Prefix Cache ≠ Answer Cache:** Cache chỉ tái sử dụng phép tính mã hóa tiền tố đầu vào; LLM vẫn *sinh câu trả lời mới* cho mỗi lần gọi (xem bước B vẫn đổi tên khách sạn gợi ý so với A1 ở Bảng 5.3!).
- **Khác biệt ở đầu phá hủy toàn bộ phần sau:** Đưa timestamp, ID phiên hay thứ tự tool ngẫu nhiên lên đầu `system_prompt` sẽ cắt đứt chuỗi tiền tố chung ngay ở token đầu tiên.

```mermaid
flowchart LR
    subgraph Good["Bố cục ổn định (đổi ở cuối)"]
        G1["System prompt cố định<br/>+ Tool schemas + Tài liệu nền<br/>(4.096 token — TRÙNG KHỚP)"] --> G2["A1/A2/B/C<br/>(247 token động)"]
        G1 -. "HIT 4.096 / 4.343 (94,3%)" .-> HIT["Tái sử dụng KV Prefix"]
    end
    subgraph Bad["Chèn timestamp ở đầu (sai bố cục)"]
        B1["Timestamp động H1/H2<br/>(token 0..20 KHÁC NHAU)"] --> B2["Cùng tài liệu nền 4.343 token<br/>(KHÔNG thể tái sử dụng!)"]
        B1 -. "MISS: 0 / 4.364 (0,0%)" .-> MISS["Tính lại toàn bộ prefill"]
    end
```

---

## 3. Cầu nối sang Production (Tự xây vs AgentScope 2.0.13)

### 3.1. Bảng đối chiếu trực tiếp

| Cơ chế gốc (`how-agentic`) | `agentscope==2.0.13` (đã xác minh trong `.venv`) | Vai trò trong `travel_assistant` v3 |
| --- | --- | --- |
| `ContextBuilder` & ngân sách | `ContextConfig` (`trigger_ratio`, `reserve_ratio`, `context_buffer_ratio`, `tool_result_limit`, `compression_tool_enabled`, `summary_schema`) | Ngưỡng tự động offload tool output và nén ngữ cảnh; tự gắn tool native `CompressContext` khi bật cờ. |
| Tiêm thời gian không phá cache | `InjectionConfig` (`inject_runtime_state`, `timezone`, `time_format`, `time_interval=0.5`) | Tiêm `<current-time>` qua `HintBlock` **trong context** mỗi 30 phút thay vì sửa `system_prompt`! |
| `Archive` lưu file & đọc lại | `Offloader` protocol + `LocalWorkspace` (`offload_tool_result`, `offload_context`, `offload_data_block`) | Ghi `tool_result-<id>.txt` và `context.jsonl` vào `code/chapter03/outputs/offload/sessions/<session_id>/`. |
| `compact()` giữ cặp call/result | `Agent._split_context_for_compression` & `Agent.compress_context` | Lùi ranh giới nén để giữ nguyên cặp `tool_call`/`tool_result` và mọi lời gọi đang chạy dở. |
| Kiểm soát trần chi phí 1 lượt | `ReplyBudgetControlMiddleware` (`token_budget`, `input_token_weight`, `output_token_weight`) | Khi chi phí cộng dồn chạm trần, tiêm `HintBlock` nhắc kết luận và ép `tool_choice="none"`. |
| Đọc `prompt_cache_hit_tokens` | `DeepSeekChatModel` → `ChatUsage.cache_input_tokens` + `MiddlewareBase.on_model_call` | `CacheMetricsMiddleware` ghi nhận `input_tokens`, `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `cache_hit_ratio` cho cả streaming lẫn non-streaming. |
| Tracing sản xuất (OpenTelemetry) | `TracingMiddleware` (`agentscope.middleware._tracing._trace`) | Gắn OTel span cho `reply`, `model_call`, `acting`; tự bỏ qua chi phí gần bằng 0 nếu chưa bật `TracerProvider`. |
| Phân tuyến mô hình nhanh / sâu | `ModelRouterMiddleware` + `ChatModelCandidate` | Phân loại đầu vào mỗi reply (qua `ClassifierModelBase` hoặc `ChatModelBase.generate_structured_output`), tạm tráo `agent.model` rồi khôi phục trong `finally:`. |

### 3.2. Mổ xẻ cơ chế nội bộ đã xác minh trực tiếp trên `.venv`

Không có "hộp đen" nào trong `agentscope==2.0.13` — dưới đây là **5 sự thật kỹ thuật** đọc thẳng từ mã nguồn `.venv` ảnh hưởng trực tiếp tới hành vi production:

1. **`DeepSeekChatModel` không ghi đè `count_tokens()`:** Mặc định `context_size = 65536`, còn `count_tokens()` kế thừa thẳng từ `ChatModelBase.count_tokens` (`model/_base.py`): tính **`int(len(acc_text.encode("utf-8")) / 4 + 0.5)`** (chia số byte UTF-8 cho 4). Với tiếng Việt có dấu (nhiều byte hơn ASCII), công thức này ước lượng *khác hẳn* `cl100k_base` lẫn `o200k_base` — xem số đo ở Bảng 5.1!
2. **Cách DeepSeek ánh xạ cache token:** Trong `model/_deepseek/_model.py`, cả streaming (với `stream_options={"include_usage": True}`) lẫn non-streaming đều đọc `getattr(u, "prompt_cache_hit_tokens", 0)` và đổ vào `ChatUsage.cache_input_tokens`. Ở chế độ streaming, DeepSeek gửi thêm **một chunk cuối chỉ chứa `usage` (`choice is None`)**; vì vậy `CacheMetricsMiddleware.on_model_call` phải bọc `AsyncGenerator`, lưu `latest_usage` và chỉ ghi log trong khối `finally:`. (`ChatUsage` không có trường miss riêng, nên `prompt_cache_miss_tokens = max(0, input_tokens - cache_input_tokens)`.)
3. **Chính AgentScope chủ động bảo vệ Prefix Cache:** Ghi chú trong `agent/_agent.py` (hàm `_inject_runtime_state`) khẳng định rõ: *"We attach a `HintBlock` instead of mutating the system prompt, so that prompt caching still works"*, đồng thời giới hạn chu kỳ tiêm giờ mới theo `InjectionConfig.time_interval = 0.5` giờ (và yêu cầu `time_format` chứa cả ngày tháng để không bị fallback về năm 1900).
4. **Cắt tool output an toàn cho văn bản đa ngữ:** `Agent._split_tool_result_for_compression` ước lượng điểm cắt theo tỷ lệ, sau đó chạy **tìm kiếm nhị phân** (`_fit_text_prefix_to_token_limit`) nếu đoạn đầu có mật độ byte/token cao hơn phần sau (rất hay gặp ở tiếng Việt/Trung trộn JSON). Phần dư được đưa qua `self.offloader.offload_tool_result(...)` và tự động nối hậu tố `\n<<<TRUNCATED>>>\n<system-reminder>... You can refer to the file in '{path}' ...</system-reminder>`.
5. **Cơ chế an toàn của `compress_context()`, `ReplyBudgetControlMiddleware` và `ModelRouterMiddleware`:**
   - `Agent._compress_context_impl` dùng `generate_structured_output` theo `SummarySchema` (5 trường: `task_overview`, `current_state`, `important_discoveries`, `next_steps`, `context_to_preserve`). Nếu `max_tokens` quá nhỏ khiến JSON bị cắt cụt, cờ `compression_fallback_to_truncation=True` sẽ lùi về **xóa thẳng tin nhắn cũ** nhưng vẫn offload toàn bộ vào `context.jsonl`!
   - `ReplyBudgetControlMiddleware` lưu chi phí cộng dồn (`input_token_weight × input + output_token_weight × output`) trong `agent.state.middle_context[middleware_key][reply_id]`, reset khi có `ReplyStartEvent` mới và tự gỡ các `HintBlock` cũ qua `_retire_budget_hints()` để không làm rò rỉ lệnh dừng sang lượt trả lời tiếp theo.
   - `ModelRouterMiddleware.on_reply` lưu tên candidate vào `agent.state.middle_context[key][reply_id]` để giữ nguyên model khi resume sau HITL, và luôn đặt `agent.model = original_model` trong khối `finally:`. Nếu classifier lỗi hoặc trả tên lạ, nó log warning và giữ nguyên model gốc.

**Bảng tham số quan trọng của `ContextConfig` & `InjectionConfig` (mặc định `agentscope==2.0.13`):**

| Class / Trường | Mặc định | Ràng buộc & lưu ý thực tế |
| --- | --- | --- |
| `ContextConfig.trigger_ratio` | `0.8` | `0 < trigger_ratio <= 0.9`; chừa tối thiểu 10% cho lời gọi tóm tắt. |
| `ContextConfig.reserve_ratio` | `0.1` | Phải `< trigger_ratio`; nếu lớn quá làm `msgs_to_compress` rỗng, AgentScope tự hạ về `0` làm fallback. |
| `ContextConfig.context_buffer_ratio` | `0.2` | Phải `< trigger_ratio` khi bật `inject_runtime_state` hoặc `compression_tool_enabled`. |
| `ContextConfig.tool_result_limit` | `50000` | Tính theo `model.count_tokens()` (`UTF-8 bytes / 4` trên DeepSeek); bài lab hạ về `600–750` để quan sát offload ngay. |
| `ContextConfig.compression_tool_enabled` | `False` | Khi `True`, `Agent` tự gắn tool `CompressContext` luôn được phép (`ALLOW`) để Agent chủ động nén giữa hai tác vụ. |
| `ContextConfig.compression_fallback_to_truncation` | `True` | Nếu `False`, lỗi tóm tắt sẽ raise exception thay vì lùi về cắt cụt lịch sử. |
| `InjectionConfig.time_interval` | `0.5` | Số **giờ** tối thiểu giữa hai lần tiêm `<current-time>` vào `HintBlock` để giữ Prefix Cache. |
| `InjectionConfig.tool_retries_limit` | `3` | Số lần thất bại liên tiếp của cùng cặp `(tool_name, args)` trước khi tiêm gợi ý đổi hướng. |

**Bố cục thư mục chuẩn của `LocalWorkspace` (khi đóng vai `Offloader`):**

```text
code/chapter03/outputs/offload/
├── data/                                    # DataBlock (ảnh/file base64) nếu có
├── skills/                                  # Phân vùng skill theo agent (nếu nạp qua workspace)
└── sessions/<session_id>/
    ├── tool_result-<tool_call_id>.txt       # Phần bị cắt của từng kết quả công cụ quá khổ
    └── context.jsonl                        # Lịch sử gốc được append mỗi lần compress_context()
```

> **Lưu ý chữ ký API nhỏ dễ vấp (đã kiểm chứng):** `PermissionEngine` nhận đối tượng `PermissionContext(mode=PermissionMode.DEFAULT)` (không có tham số `default_mode=`), `PermissionRule` bắt buộc cả `rule_content` và `source`, `FinishedReason` trong 2.0.13 không có `TOOL_CALLS` (chỉ gồm `INTERRUPTED`, `COMPLETED`, `CONTENT_FILTER`, `LENGTH`), và `Toolkit` truy xuất công cụ qua `await toolkit.get_tool(name)` (không có thuộc tính `.tools`).

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cấu trúc `code/chapter03/`

| Tệp | Chức năng chính |
| --- | --- |
| `data/long_hotel_catalog.txt` | Danh mục 48 cơ sở lưu trú Đà Lạt mô phỏng (**24.014 byte**); mục `dalat-p10-42` (mã `DOC-SACH-3N2D`, trả phòng 15:30) và mã xác thực `DALAT-TAIL-VERIFIED-2026` nằm ở phần cuối. |
| `travel_assistant/context_middleware.py` | `CacheMetricsMiddleware`, `estimate_tokens`, `estimate_utf8_byte_tokens`, `estimate_kv_cache_bytes`, `build_prefix_stability_report`, `build_load_catalog_tool`, `build_read_offloaded_file_tool`, `build_context_agent`. Thư mục offload mặc định là `code/chapter03/outputs/offload/` (gitignored). |
| `travel_assistant/main.py` | CLI chạy Travel Assistant v3 với `--max-input-tokens`, `--tool-result-limit`, `--budget`, `--use-router`, `--compress-after`. |
| `labs/lab3_1_tokenization.py` | Đo mật độ token VI vs EN (`bytes/4`, `cl100k_base`, `o200k_base`) & định dạng JSON. |
| `labs/lab3_2_context_recovery.py` | Kiểm chứng offload > 12 KB, read-back chống path traversal, pair integrity và `compress_context()` (`--live`). |
| `labs/lab3_3_kv_prefix_cache.py` | Tính `M_KV`, kiểm tra prefix overlap LCP, và đo `prompt_cache_hit_tokens` thật trên DeepSeek (`--live`). |
| `labs/lab3_4_model_routing.py` | Định tuyến `ModelRouterMiddleware` giữa `deepseek-chat` và `deepseek-reasoner` (`--live`). |

### 4.2. Lệnh chạy kiểm thử & từng bài thí nghiệm

```bash
# 1. Bộ kiểm thử offline (12 test, 0 token)
uv run pytest code/chapter03/tests/test_ch03_offline.py -v

# 2. Toàn bộ offline + 3 kịch bản live DeepSeek (15 test)
uv run pytest code/chapter03/tests/ -v -s

# 3. Chạy từng lab (mặc định offline; thêm --live cho lab 3-2..3-4)
uv run python -m chapter03.labs.lab3_1_tokenization
uv run python -m chapter03.labs.lab3_2_context_recovery
uv run python -m chapter03.labs.lab3_3_kv_prefix_cache
uv run python -m chapter03.labs.lab3_4_model_routing

# 4. Chạy Travel Assistant v3 CLI
uv run python -m chapter03.travel_assistant.main --compress-after
uv run python -m chapter03.travel_assistant.main --use-router --budget 12000
```

Điểm nhấn trong `CacheMetricsMiddleware` (`context_middleware.py`) — bắt trọn cả streaming usage-only chunk lẫn non-streaming:

```python
async def on_model_call(self, agent, input_kwargs, next_handler):
    model_name = str(getattr(input_kwargs.get("current_model"), "model", "unknown"))
    t0 = time.perf_counter()
    result = await next_handler(**input_kwargs)
    if inspect.isasyncgen(result):
        async def _wrapped_stream():
            latest_usage = None
            try:
                async for chunk in result:
                    if getattr(chunk, "usage", None) is not None:
                        latest_usage = chunk.usage
                    yield chunk
            finally:
                self._record_usage(
                    model_name=model_name,
                    usage=latest_usage,
                    elapsed_s=time.perf_counter() - t0,
                )
        return _wrapped_stream()
    self._record_usage(model_name=model_name, usage=getattr(result, "usage", None),
                       elapsed_s=time.perf_counter() - t0)
    return result
```

Điểm nhấn thứ hai là **chốt chặn an toàn khi đọc lại tệp offload** (`build_read_offloaded_file_tool`): dù đường dẫn đến từ gợi ý `<system-reminder>` hay do model tự sinh, mọi truy cập đều bị khóa chặt trong `offload_dir` và giới hạn `max_chars <= 4000` để không vô tình nhồi ngược 24 KB vào ngữ cảnh:

```python
root = offload_dir.resolve()
raw_path = Path(path)
candidate = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
if not candidate.is_relative_to(root):
    return _json_chunk(
        {"ok": False, "error_type": "path_outside_offload_dir", ...},
        is_error=True,
    )
clamped_limit = max(200, min(int(max_chars), 4000))
```

Đồng thời `build_context_agent(*, max_input_tokens, offload_dir)` nối trực tiếp `LocalWorkspace` vào tham số `offloader` của `Agent` và gán `resolved_model.context_size = max_input_tokens`, giúp cùng một code chạy được cả với mock model offline (0 token) lẫn `DeepSeekChatModel` thật.

---

## 5. Phân tích Trace & Kết quả thực nghiệm thật

Toàn bộ số liệu dưới đây được trích nguyên văn từ các lần chạy thực tế trên máy cục bộ (`uv run python -m chapter03.labs.*` và `uv run pytest code/chapter03/tests/ -v -s` đạt **`11 passed in 29.87s`**, 0 warning ở lần chạy live gốc; hiện đã bổ sung thêm 4 test offline lên **12 offline + 3 live = 15 test**).

### 5.1. Lab 3-1: Tokenization tiếng Việt vs tiếng Anh & định dạng JSON

| Mẫu | Ngôn ngữ | Ký tự | UTF-8 Bytes | `bytes/4` (AgentScope) | `cl100k_base` | `o200k_base` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yêu cầu du lịch Đà Lạt | **VI** | 290 | 384 | 96 | **150** | **90** |
| Yêu cầu du lịch Đà Lạt | **EN** | 304 | 304 | 76 | **61** | **62** |
| Ràng buộc đặt phòng & hủy | **VI** | 127 | 168 | 42 | **64** | **38** |
| Ràng buộc đặt phòng & hủy | **EN** | 140 | 140 | 35 | **29** | **29** |

**Ba phát hiện quan trọng:**
1. Trên `cl100k_base`, câu tiếng Việt tốn gấp **2,46×** (`150/61`) và **2,21×** (`64/29`) so với câu tiếng Anh cùng nghĩa!
2. `o200k_base` cải thiện mạnh hiệu suất đa ngữ: tiếng Việt giảm từ `150 → 90` token (**−40,0%**) và `64 → 38` token (**−40,6%**).
3. Heuristic mặc định `UTF-8 bytes / 4` của AgentScope **đánh giá thấp tới 36%** so với `cl100k_base` trên tiếng Việt (`96` vs `150`) — phải đặt `reserve_ratio` rộng hơn nếu dùng tokenizer kiểu cũ.

**Chi phí ẩn từ định dạng JSON của Tool Output (`payload` mẫu 5 trường):**

| Định dạng JSON | Bytes | `cl100k_base` | `o200k_base` |
| --- | ---: | ---: | ---: |
| Compact UTF-8 (`ensure_ascii=False`) | **164** | **55** | **50** |
| Pretty `indent=2` (`ensure_ascii=False`) | 203 | 79 (+43,6%) | 73 (+46,0%) |
| Escaped ASCII (`ensure_ascii=True`) | 213 | **94 (+70,9%)** | **95 (+90,0%)** |

> Chỉ cần bật nhầm `ensure_ascii=True` (mặc định của `json.dumps` trong Python!) sẽ biến `"Đà Lạt"` thành `"\u0110\u00e0 L\u1ea1t"` và làm **đội gần gấp đôi token** mà không mang thêm một bit thông tin nào!

### 5.2. Lab 3-3 (Offline): Bộ nhớ KV Cache & Phát hiện phá vỡ tiền tố (LCP)

| Cấu hình | KV Cache Bytes | GiB |
| --- | ---: | ---: |
| MHA 32L, 32 KV heads, `T=8192`, fp16 | 4.294.967.296 | 4,00 |
| GQA 32L, 8 KV heads, `T=8192`, fp16 | **1.073.741.824** | **1,00** |
| GQA 32L, 8 KV heads, `T=32768`, fp16 | 4.294.967.296 | 4,00 |
| GQA 32L, 8 KV heads, `T=8192`, fp8 (1 byte) | 536.870.912 | 0,50 |

**Đo tỷ lệ trùng tiền tố dài nhất (`cl100k_base`, trên trích đoạn ~4.606 token của `long_hotel_catalog.txt`):**
- Tiền tố ổn định (đổi yêu cầu ở cuối): **`4.580 / 4.606` = `99,4%`** trùng tiền tố.
- ISO timestamp ở đầu (`2026-12-29T09:00:01Z` vs `2026-12-29T09:00:07Z`): tụt về **`11 / 4.609` = `0,2%`** (chỉ trùng 11 token của phần đầu `2026-12-29T09:00:`).
- RFC-2822 timestamp ở đầu (`Mon, 29 Dec...` vs `Tue, 30 Dec...`): tụt thẳng về **`0 / 4.613` = `0,0%`**.

### 5.3. Live 1: DeepSeek Prefix Cache Hit vs Miss (Prefix > 4.300 token)

Chạy `run_live_experiment()` với `run_id=2504b393`, `temperature=0.0`, `thinking_enable=False` (ước lượng `cl100k_base = 4.576 tokens`, DeepSeek tokenizer thực tế đếm `4.343 tokens`):

| Bố cục | Bước | Input | Cache Hit | Cache Miss | Hit % | Latency | Trả lời thật |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Ổn định (đổi cuối) | A1 | 4.343 | 0 | 4.343 | 0,0% | 732 ms | `CODE-A: An Nhiên Pine House` |
| Ổn định (đổi cuối) | A2 | 4.343 | **4.096** | **247** | **94,3%** | 510 ms | `CODE-A: An Nhiên Pine House` |
| Ổn định (đổi cuối) | B | 4.343 | **4.096** | **247** | **94,3%** | 614 ms | `CODE-B: Mộc Garden Homestay` |
| Ổn định (đổi cuối) | C | 4.343 | **4.096** | **247** | **94,3%** | 511 ms | `CODE-C: An Nhiên Pine House` |
| Timestamp đầu | H1 | 4.364 | 0 | 4.364 | 0,0% | 512 ms | `CODE-T: Mộc Garden Homestay` |
| Timestamp đầu | H2 | 4.364 | 0 | 4.364 | 0,0% | 615 ms | `CODE-T: Mộc Garden Homestay` |

**Quan sát then chốt:**
1. **`4.096` = `64 × 64` token** — khớp đúng kích thước block cache 64 token của DeepSeek!
2. Chỉ đổi một mã ở cuối (`CODE-A` → `CODE-B` → `CODE-C`), **94,3%** tiền tố vẫn hit cache nguyên vẹn — và câu trả lời ở bước B vẫn thay đổi (`Mộc Garden Homestay`), chứng minh *Prefix Cache ≠ Answer Cache*.
3. H1 (`512 ms`, **0% hit**) lại ngang thời gian với A2 (`510 ms`, **94,3% hit**) và còn nhanh hơn B (`614 ms`) do dao động mạng/scheduling server. Do đó **không bao giờ dùng độ trễ đơn lẻ để suy đoán cache hit**; luôn đọc trực tiếp `prompt_cache_hit_tokens` từ `usage`.

### 5.4. Live 2: Offload (`24.014 byte → 2.648 byte`), Read-back & Compaction

**Offload offline (`lab3_2_context_recovery`):** Danh mục gốc **24.014 byte** bị cắt còn **2.648 byte** trong `state.context` (**giảm 89,0%**), phần còn lại nằm tại `sessions/<session_id>/tool_result-*.txt` kèm `<system-reminder>`.

**Thực nghiệm live trên DeepSeek (`max_tokens=2048`):**
- **Turn 1 (`turns=3`, `4.318,2 ms`):** Gọi `load_hotel_catalog` → nhận bản bị cắt → tự động gọi song song **2 lần `read_offloaded_file`** (`query="dalat-p10-42"` và `query="PHỤ LỤC"`) → trả về chính xác `680.000 VND/đêm`, mã **`DOC-SACH-3N2D`**, trả phòng muộn **`15:30`**, phụ thu trước 10:30 (`100.000 VND`) và mã xác thực cuối tệp **`DALAT-TAIL-VERIFIED-2026`**.
- **Kích hoạt `compress_context()`:** `Current token count 3133 exceeds the threshold 800, activating compression.` → nén `messages: 2 → 1`, sinh bản tóm tắt cấu trúc `SummarySchema` đủ 5 mục (`Task Overview`, `Current State`, `Important Discoveries`, `Next Steps`, `Context to Preserve`) giữ trọn cả 3 ràng buộc lẫn đường dẫn tệp offload + ghi thêm bản sao vào `context.jsonl`.
- **Turn 2 sau nén (`turns=1`, `tools=[]`, `1.316,1 ms`):** Trả lời chính xác cả 3 mục (`4.500.000 VND`, `trước 16:00`, `DOC-SACH-3N2D`) mà **không cần gọi thêm tool nào**.

**Số liệu `CacheMetricsMiddleware` của Live 2 (đối chiếu trước/sau khi phát hiện bẫy `max_tokens=900`!):**

| # | Model | Input | Output | Cache Hit | Cache Miss | Hit % | Latency |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `deepseek-chat` | 1.146 | 45 | 896 | 250 | 78,2% | 483 ms |
| 2 | `deepseek-chat` | 2.252 | 293 | 2.048 | 204 | 90,9% | 1.096 ms |
| 3 | `deepseek-chat` | 4.112 | 751 | 2.432 | 1.680 | 59,1% | 2.690 ms |
| *(compress_context)* | `SummarySchema` | — | — | — | — | — | *(nén 2→1 msg)* |
| 4 (sau nén) | `deepseek-chat` | **2.409** | 286 | **768** | 1.641 | **31,9%** | 1.315 ms |
| **Tổng** | — | **9.919** | **1.375** | **6.144** | **3.775** | **61,9%** | — |

**So sánh trực tiếp hai lần chạy Live 2 — `max_tokens=900` (rơi vào truncation fallback) vs `max_tokens=2048` (`SummarySchema` hoàn chỉnh):**

| Chỉ số | `max_tokens=900` (chạm trần output) | `max_tokens=2048` (nén chuẩn) | Chênh lệch |
| --- | ---: | ---: | ---: |
| Kết quả `compress_context()` | Cảnh báo lỗi JSON → xóa lịch sử + `context.jsonl` | Sinh đủ 5 trường `SummarySchema` + `context.jsonl` | — |
| Turn 2: `turns` / Tool calls | 6 / 9 (`read_offloaded_file` ×8, `load_hotel_catalog` ×1) | **1 / 0** | **−83% turns** |
| Turn 2: Input tokens | 26.401 | **2.409** | **−90,9%** |
| Turn 2: Latency | 6.508,7 ms | **1.316,1 ms** | **−79,8%** |
| Cả phiên: Tổng Input / Output | 33.896 / 2.833 | **9.919 / 1.375** | **−70,7% input** |
| Recall đủ 3 ràng buộc | Đúng (nhờ cày lại `context.jsonl`) | Đúng ngay lập tức | — |

**Trích đoạn thật `agent.state.summary` sau khi nén với `max_tokens=2048`:**

```text
# Task Overview
User (Vietnamese-speaking) asked me to: (1) remember 3 mandatory constraints —
max budget 4.500.000 VND, traveling solo (1 person), and on day 3 must leave
the city center before 16:00 to go to Lien Khuong airport; ...

# Important Discoveries
- Entry `dalat-p10-42` | Villa Thông Xanh 42: price 680.000 VND/đêm ...
- Late-checkout exception: promo code `DOC-SACH-3N2D` — free late checkout until 15:30 ...
- Appendix: Read-Back Verification Token `DALAT-TAIL-VERIFIED-2026` ...

# Context to Preserve
User's 3 mandatory constraints ... Always flag that catalog data is simulated learning data ...
<system-reminder>The compressed context is offloaded to '.../sessions/pytest-live-ch03/context.jsonl', you can refer to it when needed.</system-reminder>
```

> **Bài học đánh giá chất lượng ngữ cảnh (`how-agentic` Mục 3.6.1):** Một bản nén *ít token hơn* chưa phải bản nén *tốt hơn*. Luôn kiểm tra lần lượt 3 tầng: (1) **Độ dài** có nằm trong $B_t$ không, (2) **Căn cứ & ràng buộc** còn nguyên vẹn hay có đường dẫn đọc lại không, và (3) **Nhiệm vụ tiếp theo** có chạy đúng và tiết kiệm *tổng chi phí cả phiên* không.

Cũng chú ý cú sụt cache ở bước #4 (`59,1% → 31,9%`, chỉ còn `768` token hit — phần `system_prompt` + tool schema): **mỗi lần compaction đều làm mới tiền tố lịch sử một nhịp**, nên chỉ nên nén theo đợt khi gần ngưỡng ngân sách thay vì nén liên tục sau từng lượt.

### 5.5. Live 3: `ModelRouterMiddleware` (`deepseek-chat` vs `deepseek-reasoner`)

| Kịch bản | Model được chọn | `turns` | Input | Output | Cache Hit | Sự kiện đặc trưng | Latency |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Câu hỏi đơn giản (khí hậu Đà Lạt) | `deepseek-chat` | 1 | 79 | 40 | 0 (0,0%) | `text_block_*` | **998,5 ms** |
| Tối ưu ngân sách 4.5M + dự phòng 10% + mưa chiều Ngày 2 + rời trước 16:00 | `deepseek-reasoner` | 1 | 420 | **3.135** | 256 (61,0%) | **`thinking_block_*`** → `text_block_*` | **12.724 ms** *(call)* |

`deepseek-reasoner` tự kiểm toán chính xác: `1.360.000 + 1.200.000 + 450.000 + 690.000 + 350.000 + 450.000 = 4.500.000 VND` (đúng quỹ dự phòng **450.000 VND = 10%**), sắp xếp điểm ngoài trời Ngày 2 xong trước 11:30 và rời trung tâm trước 16:00 Ngày 3.

> **Bẫy đã gặp thật ở lần chạy đầu:** Với `max_tokens=2000`, `deepseek-reasoner` dùng trọn **2.000 token** vào `thinking_block_delta` và trả **`final_text=""`**! Tăng lên `max_tokens=6000` (đã thống nhất mặc định ở cả `lab3_4_model_routing.py` lẫn `main.py`) giải quyết triệt để.

> **Chi phí ẩn của `classifier_model` không hiện trong Bảng 5.5:** `ModelRouterMiddleware._route()` gọi trực tiếp `self.classifier_model.generate_structured_output(...)`, nên **bỏ qua hook `on_model_call`** của `CacheMetricsMiddleware`. Nghĩa là các con số `Input=79`/`420` và `Latency=998,5 ms` ở Bảng 5.5 **chỉ đo model trả lời chính**, chưa tính 1 vòng gọi HTTP + token phụ của classifier. Để đo đúng chi phí định tuyến thật, hãy bọc `classifier_model` bằng **`RouterTelemetryWrapper`** (trong `context_middleware.py`, đã gắn sẵn ở `lab3_4_model_routing.py` và `main.py`). Với prompt ngắn/đơn giản, nếu độ trễ HTTP của LLM classifier ngang ngửa model `fast`, hãy thay bằng bộ phân loại luật cục bộ (`ClassifierModelBase` 0 token) hoặc model phân loại siêu nhẹ.

---

## 6. Góc nhìn Production & Bẫy thường gặp

### Checklist tối ưu chi phí & độ tin cậy
- [ ] **Đặt phần tĩnh ở đầu, phần động ở cuối:** Giữ `system_prompt`, JSON Schema công cụ (đã sắp xếp cố định) và tài liệu tham chiếu ổn định; đẩy câu hỏi người dùng, timestamp và kết quả tool mới xuống cuối.
- [ ] **Dùng `json.dumps(..., ensure_ascii=False, separators=(",", ":"))`:** Tiết kiệm tới ~42–47% token JSON tiếng Việt so với `ensure_ascii=True` mặc định.
- [ ] **Luôn đặt `offload_dir` vào thư mục tạm/workspace riêng (gitignored):** Chẳng hạn `outputs/offload/`; trong **production đa người dùng (multi-tenant)**, cô lập theo phiên ở `offload_dir/sessions/<session_id>/` (kèm ACL và dọn vòng đời) vì `read_offloaded_file` chỉ khóa trong phạm vi `root` được cấp.
- [ ] **Chừa `max_tokens` đủ rộng cho tóm tắt nén & reasoning model:** Tối thiểu `>= 2048` cho `SummarySchema` (nếu không sẽ rơi âm thầm vào truncation fallback — `build_router_middleware(..., compress_after=True)` đã tự ép `fast_model.parameters.max_tokens >= 2048` khi kết hợp `--use-router --compress-after`) và `>= 6000` cho `deepseek-reasoner`.
- [ ] **Đo cả chi phí ẩn của bộ định tuyến:** Dùng `RouterTelemetryWrapper` quanh `classifier_model` (vì `_route()` bỏ qua `on_model_call`) để so sánh chi phí phân loại với phần tiết kiệm được; ưu tiên heuristic cục bộ cho câu hỏi rất ngắn để tránh thêm một round-trip HTTP.
- [ ] **Đo lường bằng `usage` thật, không đoán theo độ dài chuỗi hoặc độ trễ:** Gắn `CacheMetricsMiddleware` (hoặc `TracingMiddleware` xuất OTel) để theo dõi `prompt_cache_hit_tokens` và `cache_miss_tokens` theo từng route model.
- [ ] **Giữ `InjectionConfig.time_interval` hợp lý:** Dùng cơ chế tiêm `HintBlock` theo chu kỳ (mặc định 30 phút) thay vì ghép `datetime.now()` vào `system_prompt`.
- [ ] **Phối hợp `ReplyBudgetControlMiddleware` cho tác vụ tự chủ dài:** Đặt `output_token_weight > input_token_weight` (phản ánh chênh lệch đơn giá) để Agent tự kết luận trước khi cháy chi phí.

### Bẫy thường gặp
- **Cắt cụt mà không cung cấp công cụ đọc lại:** `<<<TRUNCATED>>>` mà thiếu `read_offloaded_file` chỉ biến lỗi tràn context thành lỗi *ảo giác* vì Agent sẽ tự bịa đoạn bị cắt.
- **Nén quá thường xuyên:** Compaction viết lại lịch sử → phá Prefix Cache sau mỗi lần nén và dễ rơi vào vòng lặp *tóm tắt của tóm tắt* làm rơi dần điều khoản ngoại lệ.
- **Định tuyến bằng model đắt để phân loại:** `ModelRouterMiddleware` nên dùng `ClassifierModelBase` chuyên dụng hoặc `deepseek-chat` (`thinking_enable=False`, `max_tokens=100`, `temperature=0.0`) để chi phí định tuyến rẻ hơn nhiều so với tiền tiết kiệm được.
- **Coi `context_size=65536` và `UTF-8 bytes / 4` là chính xác tuyệt đối với tiếng Việt:** Với tài liệu dài tiếng Việt, hãy hiệu chuẩn định kỳ bằng `tiktoken` và `usage.input_tokens` do chính provider trả về.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết 7 ý cốt lõi
1. **Ngữ cảnh $C_t = \text{Encode}(\text{Select}(S_t, q_t, B_t))$:** Lưu trong đĩa hay `state` không đồng nghĩa LLM nhìn thấy; mỗi lần gọi phải chọn lọc có chủ đích.
2. **Tiếng Việt đắt hơn tiếng Anh ~2,2–2,5× trên `cl100k_base`**, và `json.dumps(ensure_ascii=True)` còn làm đội thêm ~71% token vô ích — luôn dùng `ensure_ascii=False` và chừa vùng đệm $R_t$.
3. **Offload + Read-back cắt ngay 89% kích thước tool output lớn (`24.014 → 2.648 byte`)** mà vẫn truy xuất chính xác 100% chi tiết ở cuối tài liệu qua `LocalWorkspace` + `read_offloaded_file`.
4. **Compaction phải giữ trọn cặp `tool_call`/`tool_result`** và cần `max_tokens` đủ lớn cho `SummarySchema` (`2048` vs `900` giúp giảm **70,7%** tổng input token cả phiên trong Live 2!).
5. **Prefix Cache của DeepSeek đạt 94,3% (`4.096 / 4.343`, bội số 64 token)** khi giữ tiền tố ổn định, và sụp thẳng về **0,0%** khi chèn timestamp động lên đầu `system_prompt`.
6. **Không đánh giá cache hit qua độ trễ đơn lẻ**, và không nhầm Prefix Cache với Answer Cache; luôn đo bằng `prompt_cache_hit_tokens` qua `on_model_call`.
7. **`ModelRouterMiddleware`** tách rõ đường nhanh (`deepseek-chat`, ~1,0 s) và đường suy luận sâu (`deepseek-reasoner`, `thinking_block_*`, kiểm toán chính xác ràng buộc) — nhớ chừa `max_tokens` cho cả phần suy nghĩ.

### Câu hỏi tư duy tự kiểm tra
1. Vì sao `Agent._inject_runtime_state()` trong `agentscope==2.0.13` lại chèn `<current-time>` dưới dạng `HintBlock` bên trong `state.context` mỗi 30 phút thay vì cập nhật thẳng vào `system_prompt`?
2. Trong Live 2, tại sao lần chạy với `max_tokens=900` vẫn trả lời đúng cuối cùng nhưng lại tốn **33.896 input tokens** thay vì **9.919 input tokens**? Đâu là rủi ro nếu trong production ta tắt `compression_fallback_to_truncation` hoặc bỏ qua log WARNING?
3. Giải thích vì sao trong Live 1, bước `B` (cache hit **94,3%**) lại có độ trễ **614 ms** — chậm hơn bước `H1` (`512 ms`, cache hit **0,0%**). Bạn sẽ thiết kế benchmark thế nào để đo lợi ích latency thực sự?
4. Trong công thức `M_KV`, nếu tăng chiều dài ngữ cảnh $T$ từ 8.192 lên 32.768 nhưng chuyển model từ MHA (32 KV heads) sang GQA (8 KV heads), dung lượng KV Cache thay đổi như thế nào?
5. Nếu bạn muốn xây bộ định tuyến 3 tầng cho Travel Assistant (`rule-based` 0 ms → `deepseek-chat` → `deepseek-reasoner`), bạn sẽ triển khai lớp nào của `agentscope==2.0.13`?

### Tài liệu tham khảo
- [`datawhalechina/how-agentic` — Chương 3 (`docs/zh/part01/chapter03.md`)](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part01/chapter03.md)
- [Anthropic — Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Manus — Context Engineering for AI Agents](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- [DeepSeek API Docs — Context Caching & Reasoning Model](https://api-docs.deepseek.com/)
- [Liu et al. (2024) — *Lost in the Middle: How Language Models Use Long Contexts* (TACL)](https://aclanthology.org/2024.tacl-1.9/)
- Mã nguồn `agentscope==2.0.13` đã đối chiếu trực tiếp trong `.venv`: `agentscope/agent/{_config,_agent}.py`, `agentscope/workspace/{_offload_protocol,_base,_local_workspace,_utils}.py`, `agentscope/middleware/{_base,_budget,_model_router,_tracing/_trace}.py`, `agentscope/model/{_base,_model_usage,_deepseek/_model}.py`.
