# Chương 5: Ký ức của Agent (`feya_assistant`, `ReMe`, `OpenJudge` & Kiến trúc `TuFT`)

> **Mã nguồn & kiểm thử:** [`code/chapter05/`](../../code/chapter05/) · **Chạy với:** `agentscope==2.0.13`, `reme-ai==0.4.2.3` (`--extra memory`), `py-openjudge==0.2.5`, `fastembed` (`paraphrase-multilingual-MiniLM-L12-v2`, 384 chiều), `DeepSeekChatModel`  
> **Mở đầu Phần 2:** [Giới thiệu Phần 2 — AgentScope Open Stack](introduction.md) · **Tiếp nối nền tảng:** [Chương 4 — Tri thức & Ký ức](../part01/chapter04.md)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 4, *Travel Assistant* v4 đã biết lưu sở thích du lịch xuyên phiên bằng bảng SQLite revisioned và `AgenticMemoryMiddleware` (`MEMORY.md`). Nhưng khi đưa một trợ lý cá nhân như **Feya** vào sử dụng thực tế nhiều tuần liên tiếp, hàng loạt bài toán khó hơn lập tức xuất hiện:

1. **Thay đổi theo thời gian & bản ghi bổ sung trễ:** Tuần trước bạn nói làm ở Quận 1, ngày 16/06 báo trước ngày 18/06 chuyển sang Thủ Đức, rồi đến ngày 19/06 lại bổ sung trễ *"từ 10/06 mình từng tạm làm ở Bình Thạnh"*. Nếu hệ thống chỉ lấy *tin nhắn mới nhận gần nhất*, nó sẽ trả lời **sai** địa chỉ hiện tại!
2. **Mất ngữ cảnh do tham chiếu & lược bỏ:** Trong hội thoại gốc, câu *"Mình chưa từng dùng công cụ vector nào khác ngoài công cụ gắn với Sao Khuê"* không hề lặp lại chữ `ZvecStore`. Hoặc bản tóm tắt buổi họp tại quán *Mây Chiều* lại cắt mất đồ uống và số bàn.
3. **Đánh đồng dự định, ý tưởng đang cân nhắc và sự thật đã xảy ra:** *"Mình dự định đọc 20 phút"* khác hoàn toàn *"đã đọc xong"*; *"đang cân nhắc đổi sang buổi sáng, chưa quyết định"* tuyệt đối **không được ghi đè** lịch đọc 20 phút buổi tối bằng sách giấy.
4. **Đo lường chất lượng hồi tưởng:** Làm sao chấm điểm tự động câu trả lời bằng tiếng Việt diễn đạt khác nhau mà không bị đánh trượt oan bởi phép trùng từ bề mặt (`Token F1`)?

**Mục tiêu sau chương này:**

- Nắm vững mô hình 3 lớp ký ức của `how-agentic` Chương 5: **Biểu diễn (Representation)** → **Quản lý (Management)** → **Tối ưu & Đánh giá (Optimization & Evaluation)**.
- Cài đặt và chạy thật **4 chiến lược cốt lõi** trong `feya_assistant/memory_strategies.py`: `TemporalMemoryStore` (hai chiều thời gian), `RelationGraphMemory` (A-MEM nhẹ), `UserProfileMemory` (hồ sơ cô lập `scope`), và `SummaryReadbackIndex` (tóm tắt → đọc lại nguyên văn `turn_id`).
- Tích hợp **`ReMe`** (`reme-ai==0.4.2.3`) qua `ReMeMiddleware` in-process của `agentscope==2.0.13` kèm `LocalEmbeddingModel` (không cần API key embedding ngoài).
- Xây dựng bộ đánh giá tự động bằng **`OpenJudge`** (`py-openjudge==0.2.5`) với `deepseek-chat` làm model giám khảo (`CorrectnessGrader`, `MemoryAccuracyGrader`, `MemoryDetailPreservationGrader`).
- Hiểu rõ vai trò **Memory Writer** có cấu trúc (DeepSeek baseline) và khi nào nên fine-tune một model nhỏ bằng **`TuFT`** (kèm cấu hình YAML chuẩn `agentscope-ai/TuFT` đã kiểm tra schema).

---

## 2. Nguyên lý bản chất (First Principles)

Kế thừa trọn vẹn mạch tư duy của `how-agentic` Chương 5, toàn bộ thiết kế ký ức dài hạn đều quay về một ranh giới bất biến:

> **Lưu trong kho (`External Memory`) ≠ Đưa vào ngữ cảnh lần gọi này (`Current Context`).**  
> Một dữ kiện chỉ thật sự giúp Agent trả lời đúng khi đi trọn cả 3 chặng: **(1) Ghi đúng** (không mất điều kiện, không biến kế hoạch thành sự thật) → **(2) Truy hồi đúng** (đúng phiên bản thời gian, đúng `scope`, đủ bằng chứng liên kết) → **(3) Sử dụng đúng** (trung thực với bằng chứng, biết từ chối khi thiếu dữ kiện).

```mermaid
flowchart LR
    H["Lịch sử hội thoại đa phiên\n(Raw Turns + turn_id)"] --> R["1. Biểu diễn (Representation)\nFact · Plan · Pending · A-MEM Note · Quote"]
    R --> M["2. Quản lý (Management)\nBitemporal DB · Relation Graph · ReMe Vault · Summary Index"]
    M --> C["Ngữ cảnh hiện tại (C_t)\nProfile Snapshot + Tool Results"]
    C --> A["Câu trả lời của Feya\n(kèm mốc thời gian & turn_id)"]
    A --> O["3. Đánh giá & Tối ưu\nEvidence Recall · Token F1 · OpenJudge · Memory Writer/TuFT"]
    O -. "Tinh chỉnh quy tắc / skill / adapter" .-> R
```

Một sai lầm rất phổ biến khi mới làm Agent là nghĩ chỉ cần `store.save()` xong là xong. Thực tế, chuỗi sống của ký ức trong một lượt tương tác luôn có **hai pha tách biệt** (đọc trước khi trả lời, trích xuất/lưu sau khi trả lời):

```mermaid
sequenceDiagram
    participant U as Người dùng
    participant A as Agent (Feya)
    participant MW as ReMeMiddleware
    participant DB as Bitemporal / Graph / Summary
    U->>A: Gửi câu hỏi mới (inputs)
    MW->>MW: on_reply(): tách query, bật task search nền (static_control / both)
    A->>DB: Gọi tool truy hồi (query_temporal_memory / search_relation_graph / read_raw_turns)
    DB-->>A: Trả bản ghi hợp lệ + source_turn_id / quote
    MW-->>A: on_reasoning(): chèn HintBlock (nếu task nền đã hoàn tất)
    A-->>U: Câu trả lời kèm mốc thời gian & nguồn
    MW->>MW: on_reply() finally: diff msg mới trong state.context -> job auto_memory
```

Ở pha ghi, cần phân biệt rạch ròi hai mô hình:
- **Ghi tự động (auto write-back)** như `ReMeMiddleware`: sau mỗi lượt thoại, `auto_memory` tự động rút trích thẻ `daily/YYYY-MM-DD/*.md`. Tiện lợi nhưng vẫn có nguy cơ hiểu sai sắc thái câu nói (ví dụ biến dự định thành sự kiện).
- **Ứng viên chờ xác nhận (candidate + confirm)** như `extract_memory_candidates` / *Memory Drawer* của Feya gốc: lưu `MemoryCandidate` kèm `quote` nguyên văn, kiểm tra xác định bằng `validate_candidates_against_source()` rồi mới chốt ghi vào bảng chính thức.

### 2.1. Phân biệt 4 dạng biểu diễn ký ức (Mục 5.2 `how-agentic`)

Không có một schema duy nhất hợp mọi loại thông tin:

| Dạng biểu diễn | Trả lời câu hỏi gì? | Ví dụ trong `feya_history.json` | Ràng buộc bắt buộc |
| --- | --- | --- | --- |
| **Sự kiện / Kế hoạch (`fact` / `plan`)** | Người dùng đã chốt điều gì, ở phạm vi nào? | `thoi_luong_doc_sach`: *"10 phút mỗi tối bằng sách giấy"* (`plan`, `ke_hoach_doc_sach`) | Giữ `scope`, `valid_from`, `quote` nguyên văn; cấm biến *"dự định"* thành *"đã làm"* |
| **Ghi chú bối cảnh (Contextual Note / A-MEM)** | Câu này nói về đối tượng nào khi tách khỏi hội thoại gốc? | Note `N-03`: bổ sung `context` liên kết câu phủ định *"công cụ vector khác"* → `ZvecStore` | Giữ `content` gốc bất biến; tách riêng `keywords`/`tags`/`context` sinh ra |
| **Phản tư (Reflection)** | Nhiều trải nghiệm lặp lại cho thấy xu hướng chung nào? | Ví dụ: luôn yêu cầu log/test khi bàn về sửa code | Gắn danh sách `source_ids`; chỉ đưa dạng ứng viên chờ duyệt để tránh suy diễn quá đà |
| **Kinh nghiệm hành động (Procedural)** | Gặp điều kiện X thì xử lý bước Y ra sao? | *Sẽ đào sâu ở [Chương 7](../part02/chapter07.md) với hot-reload `SKILL.md`* | Ghi rõ điều kiện áp dụng, không khái quát hóa mù quáng |

### 2.2. Ký ức thời gian hai chiều (Bitemporal Memory — Mục 5.3.2 `how-agentic`)

Lấy cảm hứng từ **Zep / Graphiti** và bài lab `5-2` của `how-agentic`, mỗi bản ghi thay đổi phải tách biệt **hai trục thời gian**:

- **`valid_from` (Thời điểm hiệu lực / Effective Time):** Sự thật này bắt đầu đúng trong thế giới thực từ ngày nào?
- **`received_on` (Thời điểm ghi nhận / Knowledge Time):** Hệ thống nhận được thông báo này vào ngày nào?

Với câu hỏi đặt ra tại `(effective_at, known_at)`, quy tắc lọc bắt buộc gồm **cả hai bước**:

```python
eligible = [
    e for e in events
    if e.received_on <= known_at and e.valid_from <= effective_at
]
# ĐÚNG: chọn bản có valid_from lớn nhất (tie-break bằng received_on, version)
winner = max(eligible, key=lambda e: (e.valid_from, e.received_on, e.version))
# SAI (bẫy naive): chọn theo received_on lớn nhất -> bản bổ sung trễ đè bản mới!
```

Xem minh họa từ dữ liệu thật trong [`data/feya_history.json`](../../code/chapter05/data/feya_history.json):

```mermaid
flowchart LR
    E1["EV-1: Quận 1 (12 Lê Lợi)\nvalid_from: 02/06 | received: 02/06"]
    E2["EV-2: Thủ Đức (Lô E2)\nvalid_from: 18/06 | received: 16/06"]
    E3["EV-3: Bình Thạnh (bổ sung trễ!)\nvalid_from: 10/06 | received: 19/06"]
    E1 --> Q1["Hỏi ngày 12/06 tại known=12/06\n-> Quận 1 (EV-3 chưa tới)"]
    E3 --> Q2["Nhìn lại ngày 12/06 tại known=20/06\n-> Bình Thạnh (đã có EV-3)"]
    E2 --> Q3["Hỏi hiện tại 20/06 tại known=20/06\n-> Thủ Đức (valid_from 18/06 > 10/06)"]
```

Ngoài ra, khi tác vụ nén nền (background consolidation) định cập nhật một bản ghi đọc ở phiên bản `v3` nhưng người dùng ở luồng chính đã sửa lên `v4`, ghi đè mù quáng sẽ làm mất dữ liệu mới. `TemporalMemoryStore.commit_if_unchanged()` giải quyết bằng kiểm tra phiên bản nguyên tử `WHERE event_id = ? AND version = ?`.

### 2.3. Liên kết A-MEM, Mở rộng có ngân sách & Đọc lại nguyên văn (Mục 5.3.4)

Hai lỗ hổng truy hồi thường bị đánh đồng nhưng cần **hai cơ chế khác nhau**:

1. **Thiếu tiền đề liên kết (A-MEM / Relation Graph — Lab `5-3`):** Hỏi *"Dự án Minh phụ trách dùng công nghệ gì?"* đòi hỏi đi 2 bước trên đồ thị: `Minh --(phu_trach)--> DuAn_SaoKhue --(su_dung_cong_nghe)--> {ZvecStore, ReMe, OpenJudge}`. A-MEM lưu mỗi mẩu ký ức như một thẻ ghi chú Zettelkasten; khi có thông tin mới, `evolve_note()` chỉ cập nhật `keywords`/`tags`/`context` và liên kết — **giữ nguyên `content` gốc** để không làm sai lệch bằng chứng. Đồng thời, `expand_evidence()` áp trần `max_neighbors` và `max_chars` vì mở rộng ồ ạt các cạnh nhiễu sẽ **đẩy bay bằng chứng thật** khỏi ngân sách ngữ cảnh. *(Lưu ý giới hạn triển khai: `RelationGraphMemory` trong `memory_strategies.py` là bản minh họa nhẹ dựa trên **khớp từ vựng lexical** ở `search_notes()` và cập nhật metadata thủ công qua `evolve_note()`, chưa tích hợp vector embedding hay LLM tự động tiến hóa/nối liên kết như bài báo A-MEM đầy đủ.)*
2. **Mất chi tiết trong tóm tắt (Summary Readback — Lab `5-4`):** Bản tóm tắt `SUM-sess-04` chỉ viết *"Nhóm họp tổng kết tại quán Mây Chiều chiều 14/06"*. Muốn biết Minh dùng đồ uống gì và ngồi bàn số mấy, Agent phải bám `turn_id` (`T-04-01`) để **đọc lại nguyên văn** kèm láng giềng cùng phiên (`neighbor_window=1` → lấy được `T-04-02`: *"cà phê muối ít đường và trà ô long rang nhài ... bàn số 7 sát cửa sổ"*).

### 2.4. Bốn mẫu xếp hạng & kiến trúc nghiên cứu cốt lõi (Mục 5.2–5.4 `how-agentic`)

Để hiểu vì sao hệ sinh thái ký ức ngày nay phân hóa thành nhiều thư viện khác nhau, hãy định vị từng công trình trên **3 câu hỏi: nó lưu gì, xếp hạng ra sao, và cải thiện bằng cách nào?**

| Hệ thống / Nghiên cứu | Cơ chế đặc trưng | Đóng góp chính | Lưu ý thực tế |
| --- | --- | --- | --- |
| **Mem0** | Hai pha: *extract* ứng viên + *compare* với ký ức cũ (`ADD`/`UPDATE`/`DELETE`/`NOOP`) | Tránh sinh bản ghi trùng khi người dùng đổi ý nhiều lần | Cần đảm bảo bước `compare` không gộp nhầm hai `scope` khác nhau |
| **Generative Agents** | Xếp hạng tổng hợp 3 tín hiệu sau khi chuẩn hóa về `[0, 1]` | `score = norm(relevance) + norm(importance) + norm(recency)` (`recency` tính theo lần **truy cập** gần nhất!) | Quên chuẩn hóa sẽ khiến một trục có biên độ lớn nuốt trọn hai trục còn lại |
| **MemGPT / Letta** | Tách *core memory* thường trực và *archival/recall* gọi qua tool; nén nền bất đồng bộ | Cho phép Agent tự quyết khi nào cần đọc lại nguyên văn (`active readback`) | Phải chặn số vòng gọi (`read_limit`) và kiểm tra phiên bản (`optimistic lock`) khi ghi nền |
| **Hermes** | Hai file snapshot cố định khi mở phiên (`USER.md`, `MEMORY.md`) + tìm kiếm lịch sử theo yêu cầu | Giữ prefix cực ổn định (tối ưu KV/Prefix Cache như Ch 3!) | Ghi đĩa không tự làm mới snapshot đang giữ trong RAM của phiên cũ |
| **Hindsight** | Tách *Retain / Recall / Reflect*; truy hồi song song 4 nhánh: semantic, keyword, graph, temporal | Hợp nhất thứ hạng theo `record_id` + rerank trong `token_budget` | Chậm hơn nếu câu hỏi không cần thời gian mà vẫn bật cả 4 nhánh |
| **MemSkill** | Thư viện *memory skills* + bộ điều khiển (controller) chọn kỹ năng thao tác | Tách biệt **cập nhật nội dung** và **học cách thao tác ký ức** | Khi sai phải kiểm tra: do controller chọn nhầm skill hay do skill thiếu quy tắc |

Công thức xếp hạng 3 tín hiệu của *Generative Agents* và độ bao phủ bằng chứng của `how-agentic`:

$$S(q, m) = \widehat{\text{rel}}(q, m) + \widehat{\text{imp}}(m) + \widehat{\text{rec}}(\Delta t_{\text{last\_access}}), \qquad R_e = \frac{|E \cap S|}{|E|}$$

Trong đó $\widehat{(\cdot)}$ biểu thị phép chuẩn hóa thang đo (normalization), còn $R_e$ đo tỷ lệ lượt thoại gốc cần thiết ($E$) thực sự đi vào ngữ cảnh ($S$). Nếu $R_e < 1$, lỗi nằm ở tầng **truy hồi**; nếu $R_e = 1$ nhưng câu trả lời vẫn sai, lỗi nằm ở tầng **sử dụng** của LLM.

### 2.5. Bộ chỉ số đánh giá 3 tầng (Mục 5.5 `how-agentic`)

Không bao giờ chấm chung một con số duy nhất:

- **Tầng trích xuất (Write):** Nếu có $G$ sự thật chuẩn, mô hình sinh $P$ ứng viên và khớp đúng $M$ mục:
  - *Candidate Precision* $= M / P$ (phát hiện ghi sai / bịa thêm).
  - *Candidate Recall* $= M / G$ (phát hiện ghi thiếu điều kiện).
  - Kèm kiểm tra `quote` nguyên văn xác định (`validate_candidates_against_source`) và hai grader chuyên biệt của OpenJudge: `MemoryAccuracyGrader` & `MemoryDetailPreservationGrader` (nhị phân `0.0 / 1.0`).
- **Tầng truy hồi (Retrieval):** **Độ bao phủ bằng chứng** $R_e = |E \cap S| / |E|$.
- **Tầng trả lời (Answer):** `Token F1` (nhanh, offline, dễ phạt nhầm câu trả lời dài/có trích dẫn) kết hợp **`LLM-as-a-Judge`** qua **`OpenJudge` `CorrectnessGrader`** (thang `1..5`, có lời giải thích `reason`).
- **Tỷ lệ bàn giao thực tế:** Nếu kế hoạch đánh giá gồm 20 câu nhưng lỗi mạng khiến 2 câu không trả lời được và 12/18 câu còn lại đúng, phải báo cáo **cả hai** con số: độ chính xác trên tập chấm được (`12/18 = 66.7%`) lẫn tỷ lệ hoàn tất toàn bộ (`12/20 = 60.0%`).

---

## 3. Cầu nối sang Production: Tự xây vs AgentScope 2.0.13 & Open Stack

| Bài toán gốc (`how-agentic` Ch 5) | Tự xây từ đầu phải lo gì | Giải pháp trong `agentscope==2.0.13` + Open Stack | Cách `code/chapter05/` triển khai |
| --- | --- | --- | --- |
| Vault Markdown + vector + BM25 + write-back tự động | Quản lý file watcher, chunking, đồng bộ chỉ mục BM25/vector, trích xuất sau mỗi turn | **`ReMe` (`reme-ai==0.4.2.3`)** nhúng qua **`ReMeMiddleware`** (`agentscope.middleware`) | `feya_assistant/reme_bridge.py` (`create_reme_middleware` tái sử dụng được cho Ch 7) |
| Chấm điểm hồi tưởng & giữ chi tiết ký ức | Tự viết prompt giám khảo, parse JSON, retry, schema điểm số | **`OpenJudge` (`py-openjudge==0.2.5`)**: `CorrectnessGrader`, `MemoryAccuracyGrader`, `MemoryDetailPreservationGrader` | `feya_assistant/evaluator.py` (trỏ `OpenAIChatModel` tới `https://api.deepseek.com`) |
| Fine-tune model nhỏ chuyên ghi ký ức (Lab `5-5`) | Tự dựng server vLLM/HF multi-tenant, quản lý LoRA slots, checkpoint persistence | **`TuFT` (`agentscope-ai/TuFT`)**: server LoRA/SFT thống nhất (`capabilities: [training]`) | `configs/tuft_memory_writer.yaml` (đối chiếu schema upstream) + DeepSeek baseline trong `main.py` |
| Thời gian hai chiều, đồ thị A-MEM, đọc lại `turn_id`, hồ sơ theo `scope` | `ReMe` mặc định tổ chức theo thẻ `daily/*.md` + `digest` (không thay thế ràng buộc nghiệp vụ bitemporal chặt) | Custom `ToolBase` / `FunctionTool` có `is_read_only` + `PermissionContext` | `feya_assistant/memory_strategies.py` (`TemporalMemoryStore`, `RelationGraphMemory`, `UserProfileMemory`, `SummaryReadbackIndex`) |

### 3.1. Mổ xẻ cơ chế bên trong `ReMeMiddleware` (`agentscope==2.0.13`)

Khác với kiến trúc service tách rời, `ReMeMiddleware` **nhúng thẳng ứng dụng `reme.ReMe` trong cùng tiến trình (in-process)**. Kiểm chứng trực tiếp mã nguồn `_reme/_middleware.py` và `_reme/_config.py` trong `.venv` cho thấy 4 chi tiết quan trọng:

1. **Khởi tạo lười (lazy startup) & tiêm backend:** Khi `_ensure_started()` chạy lần đầu (khóa bằng `asyncio.Lock`), middleware gọi:
   ```python
   await self._app.update_component("as_llm", "default", model=self._parameters.chat_model)
   await self._app.update_component("as_embedding", "default", model=self._parameters.embedding_model)
   await self._app.start()
   ```
   Nhờ vậy, `LocalEmbeddingModel` (`fastembed`, 384 chiều) được tiêm **trực tiếp in-process** mà **không cần bật HTTP server** — đúng trường hợp tối ưu nhất trong thang xử lý ràng buộc Mục 3.2! (Nếu về sau bạn chạy `reme` standalone qua HTTP yêu cầu OpenAI `/v1/embeddings`, `reme_bridge.py` vẫn xuất sẵn `start_reme_http_embedding_adapter()` bọc `shared.embeddings.start_local_embedding_server`.)
2. **Ghi tự động qua hook `on_reply`:** `ReMeMiddleware` **không** cung cấp tool `add_memory` cho Agent. Ở *mọi* chế độ (`static_control`, `agent_control`, `both`), sau mỗi lượt trả lời nó diff phần tin nhắn mới trong `agent.state.context` theo `session_id` đọc động từ `agent.state.session_id`, rồi gọi job `auto_memory`.
3. **Truy hồi lai (BM25 + Vector) & độ trễ best-effort:** Trong chế độ `static_control` / `both`, tác vụ `search` chạy nền song song từ `on_reply` và chỉ chèn `HintBlock` ở đầu `on_reasoning` nếu task đã kịp xong. Với câu hỏi trả lời một lượt (`one-shot`), chế độ `agent_control` (phơi bày tool `memory_search`) đáng tin cậy hơn.
4. **Cấu trúc tệp thật trên đĩa** (xác nhận từ smoke test trên `reme-ai==0.4.2.3`):
   - `daily/YYYY-MM-DD/<name>.md` — thẻ ký ức Markdown gốc (đọc bằng mắt thường được!).
   - `daily/YYYY-MM-DD.md` — file chỉ mục ngày có wikilink `[[daily/...]]`.
   - `metadata/file_graph/default.jsonl.zst` — đồ thị liên kết tệp.
   - `metadata/file_store/file_chunks_default_v1.jsonl.zst` — kho chunk + vector embedding nén zstd.
   - `metadata/keyword_index/bm25_default_regex_*.pkl` — chỉ mục từ khóa BM25.

> **Mẹo kỹ thuật nhỏ đã bắt được khi kiểm chứng thật:** Hàm nội bộ `ReMeMiddleware._run_job(self, name: str, **kwargs)` trùng tên tham số `name` với trường `name` của job `daily_write`. Vì vậy, trong `write_reme_daily_card()`, chúng ta gọi `await mw._app.run_job("daily_write", **kwargs)` sau `await mw._ensure_started()`.

### 3.1b. Khi nào chọn `AgenticMemoryMiddleware` (Ch 4) vs `ReMeMiddleware` vs `TemporalMemoryStore`?

Trong thực tế với `agentscope==2.0.13`, ba cơ chế này **bổ trợ** cho nhau chứ không loại trừ nhau:

| Tiêu chí | `AgenticMemoryMiddleware` (Ch 4) | `ReMeMiddleware` (`reme-ai`, Ch 5) | `TemporalMemoryStore` (SQLite, Ch 5) |
| --- | --- | --- | --- |
| Cách lưu trữ | `MEMORY.md` + các file `*.md` có frontmatter | Vault `daily/YYYY-MM-DD/*.md` + chỉ mục BM25/vector (zstd) + `file_graph` | Bảng SQLite append-only (`entity, attribute, scope, valid_from, received_on, version`) |
| Ai quyết định ghi? | LLM chủ động gọi tool `Write` | Tự động qua hook `on_reply` → job `auto_memory` | Mã xác định / bước xác nhận `MemoryCandidate` của người dùng |
| Hỗ trợ truy hồi ngữ nghĩa? | Chọn file bằng LLM dựa trên frontmatter | Có sẵn hybrid BM25 + vector (`LocalEmbeddingModel` 384d) | Không — truy vấn chính xác theo khóa & 2 trục ngày |
| Xử lý bản ghi bổ sung trễ? | Không đảm bảo (phụ thuộc prompt) | Không đảm bảo tự nhiên | **Đảm bảo toán học 100%** theo `(valid_from, version)` |
| Phù hợp nhất cho | Ghi chú dự án, quy ước cộng tác ít đổi | Ký ức hội thoại tự nhiên dài ngày, đa phiên | Lịch trình, hợp đồng, ràng buộc tài chính/sở thích cần kiểm toán |

**Gợi ý kiến trúc production:** Kết hợp `TemporalMemoryStore` (nguồn sự thật cho các thuộc tính có hiệu lực thời gian rõ ràng) với `ReMeMiddleware` (ký ức ngữ nghĩa tự nhiên cho mọi cuộc trò chuyện mở) và `SummaryReadbackIndex` (khi nén hội thoại dài nhưng vẫn cần tra ngược nguyên văn).

### 3.2. `OpenJudge` (`py-openjudge==0.2.5`) với DeepSeek

`OpenJudge` đóng gói sẵn các grader theo rubric chuẩn hóa và tích hợp trực tiếp với mọi endpoint tương thích OpenAI qua `openjudge.models.openai_chat_model.OpenAIChatModel`:

- `CorrectnessGrader(model, threshold=3.0)` → thang `1..5`, đo độ khớp ngữ nghĩa với đáp án chuẩn kèm `reason`.
- `MemoryAccuracyGrader(model)` → thang `0.0 / 1.0`, kiểm tra ký ức có trung thực với quan sát gốc hay bịa đặt.
- `MemoryDetailPreservationGrader(model)` → thang `0.0 / 1.0`, kiểm tra có giữ đủ số liệu, điều kiện, trạng thái `pending` và ràng buộc quan trọng không.

Đoạn nối thực tế từ [`feya_assistant/evaluator.py`](../../code/chapter05/feya_assistant/evaluator.py):

```python
from openjudge.models.openai_chat_model import OpenAIChatModel
from openjudge.graders.common.correctness import CorrectnessGrader
from openjudge.graders.agent.memory.memory_accuracy import MemoryAccuracyGrader
from openjudge.graders.agent.memory.memory_detail_preservation import (
    MemoryDetailPreservationGrader,
)

judge_model = OpenAIChatModel(
    model="deepseek-chat",
    api_key=credential.api_key.get_secret_value(),
    base_url="https://api.deepseek.com",
    stream=False,
    temperature=0.0,
)
grader = CorrectnessGrader(model=judge_model, threshold=3.0)
result = await grader.aevaluate(
    query=question,
    response=predicted,
    reference_response=expected,
    context=context,
)
```

> **Mẹo vệ sinh cảnh báo (0 warnings):** Module `openjudge.graders.text.similarity` kéo theo `jieba` vốn phát sinh `SyntaxWarning` trên Python 3.12. Vì vậy, `evaluator.py` tự cài `compute_token_f1()` giữ nguyên dấu tiếng Việt bằng Python thuần (`re.compile(r"[\w]+", re.UNICODE)`), chỉ import `CorrectnessGrader` và `openjudge.graders.agent.memory.*` — giữ toàn bộ test run **0 warnings**!

### 3.3. Khi nào thực sự cần `TuFT` để fine-tune Memory Writer nhỏ?

Trong Lab `5-5` của `how-agentic`, bài toán là huấn luyện một model nhỏ chuyên rút trích ứng viên ký ức (`fact` / `plan` / `pending` / `preference`). Trên máy RTX 3070 8 GB, chạy **DeepSeek structured output** (`extract_memory_candidates`) + kiểm chứng `quote` xác định là baseline rất rẻ và đạt **`1.0/1.0` trên 1 ca kiểm chứng mẫu (chưa phải benchmark thống kê diện rộng)** (`accuracy=1.0, detail=1.0`).

Vậy **khi nào mới đáng bật [`configs/tuft_memory_writer.yaml`](../../code/chapter05/configs/tuft_memory_writer.yaml)** trên GPU cluster (>= 16–24 GB VRAM)?

| Tiêu chí | Prompt + DeepSeek API (Baseline hiện tại) | Fine-tune LoRA bằng **`TuFT`** (`Qwen/Qwen3-4B`) |
| --- | --- | --- |
| Độ trễ & chi phí ở lưu lượng thấp (< 10k turn/ngày) | Rẻ, triển khai trong 5 phút, không giữ GPU | Lãng phí chi phí thuê GPU nền |
| Quy mô lớn / dữ liệu nhạy cảm nội bộ (on-prem) | Phụ thuộc API ngoài, tốn token mỗi turn | Self-hosted, latency ổn định, giữ dữ liệu tại chỗ |
| Hồ sơ cấu hình `TuFT` | — | Đặt `capabilities: [training]` để TuFT **không dựng vLLM sampling backend**, dồn toàn bộ VRAM cho huấn luyện SFT LoRA (`max_lora_rank: 16`, `lora_alpha_ratio: 2` → `alpha=32`, `training_backend: hf`) |
| Kỷ luật dữ liệu bắt buộc | Thêm 3–5 few-shot vào prompt trước | Chia train/dev/test theo **trọn vẹn phiên hội thoại**, `response_only=True` loss, chọn checkpoint bằng `MemoryDetailPreservationGrader` chứ không chỉ train loss |

Trích đoạn cấu hình đã đối chiếu trực tiếp với `config/tuft_config.example.yaml` của `agentscope-ai/TuFT`:

```yaml
checkpoint_dir: ~/.cache/tuft/checkpoints/feya-memory-writer
model_owner: how-agentic-agentscope

supported_models:
  - model_name: Qwen/Qwen3-4B
    model_path: Qwen/Qwen3-4B
    max_model_len: 8192
    capabilities:
      - training          # Tắt vLLM sampling backend -> dành trọn VRAM cho SFT
    tensor_parallel_size: 1
    max_lora_rank: 16
    max_loras: 2
    lora_alpha_ratio: 2   # lora_alpha = rank * 2 = 32
    training_backend: hf

persistence:
  mode: FILE
  file_path: ~/.cache/tuft/feya_memory_writer_state.json
```

**Kỷ luật chống rò rỉ dữ liệu & đánh giá đúng khi fine-tune (`how-agentic` Mục 5.4.3 & 5.5.4):**
1. **Không cắt ngang cùng một phiên thoại** (nửa đầu vào train, nửa sau vào test) — phải tách theo đơn vị *trọn vẹn phiên / nhân vật*.
2. **Thử few-shot trước LoRA:** Trong kết quả của `how-agentic`, chỉ thêm ~4 ví dụ mẫu đã giải quyết phần lớn lỗi cập nhật phổ biến; LoRA chủ yếu đem lại độ ổn định cao ở prompt ngắn và chi phí suy luận nội bộ rẻ.
3. **Chọn checkpoint bằng sinh thực tế (generation eval), không nhìn mỗi `loss`:** Chạy `evaluate_memory_write()` + `validate_candidates_against_source()` trên tập `dev` và giữ nguyên tập `test` tới bước nghiệm thu cuối.
4. **Kiểm tra đa lượt tự hồi quy (rollout drift):** Cho Memory Writer đọc lại *chính đầu ra do nó sinh ở lượt trước* qua 3–4 lần cập nhật liên tiếp xem một lỗi mất điều kiện nhỏ có bị khuếch đại hay không.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cài đặt nhóm `--extra memory`

Tất cả gói đã giải quyết **không xung đột** trên cùng lockfile với `agentscope==2.0.13`:

```bash
uv sync --python 3.12 --extra dev --extra rag --extra memory
```

Phiên bản đã xác minh trực tiếp trong `.venv`:

- `agentscope==2.0.13`
- `reme-ai==0.4.2.3`
- `py-openjudge==0.2.5`

### 4.2. Cấu trúc `code/chapter05/`

- [`data/feya_history.json`](../../code/chapter05/data/feya_history.json) — 8 phiên hội thoại tiếng Việt kiểu LoCoMo (`sess-00`–`sess-07`, Minh & Feya): đổi văn phòng kèm bản bổ sung trễ `19/06` (`valid_from=10/06`), đổi kế hoạch đọc sách tách biệt chạy bộ, chuỗi quan hệ 2-hop dự án *Sao Khuê*, chi tiết đồ uống/số bàn ở quán *Mây Chiều*, câu hỏi không có căn cứ (`EVAL-05`), và 5 `eval_cases`. Mọi `quote` đều được kiểm chứng là chuỗi con thật của `source_turn_id` và mọi timestamp khớp đúng ngày phiên.
- [`feya_assistant/memory_strategies.py`](../../code/chapter05/feya_assistant/memory_strategies.py) — `TemporalMemoryStore`, `RelationGraphMemory`, `UserProfileMemory`, `SummaryReadbackIndex`.
- [`feya_assistant/reme_bridge.py`](../../code/chapter05/feya_assistant/reme_bridge.py) — `create_reme_middleware`, `write_reme_daily_card`, `reindex_reme_workspace`, `search_reme_memories`, `start_reme_http_embedding_adapter`.
- [`feya_assistant/evaluator.py`](../../code/chapter05/feya_assistant/evaluator.py) — `compute_token_f1`, `compute_evidence_recall`, `create_openjudge_deepseek_model`, `evaluate_memory_recall`, `evaluate_memory_write`.
- [`feya_assistant/main.py`](../../code/chapter05/feya_assistant/main.py) — `MemoryCandidate`, `validate_candidates_against_source`, `extract_memory_candidates`, `build_feya_memory_tools`, `build_feya_agent`, CLI.
- [`configs/tuft_memory_writer.yaml`](../../code/chapter05/configs/tuft_memory_writer.yaml) — cấu hình máy chủ `TuFT` chuẩn upstream cho LoRA SFT.

### 4.3. Lệnh chạy kiểm thử & CLI

```bash
# 1. Chạy 16 bài test offline (0 LLM token, gồm cả ReMeMiddleware + LocalEmbeddingModel)
uv run pytest code/chapter05/tests/test_ch05_offline.py -v

# 2. Chạy toàn bộ 16 offline + 3 live DeepSeek & OpenJudge
uv run pytest code/chapter05/tests/ -v -s

# 3. Chạy thử trợ lý Feya CLI (demo multi-hop & hồ sơ scope)
uv run python -m chapter05.feya_assistant.main --mode demo

# 4. Chạy thử Structured Memory Writer (baseline của Lab 5-5)
uv run python -m chapter05.feya_assistant.main --mode extract \
  --message "Mình đang cân nhắc đổi sang đọc buổi sáng, chưa quyết định đâu, buổi tối vẫn giữ nguyên."
```

### 4.4. Ghép nối `ReMeMiddleware` và phân quyền headless trong `build_feya_agent()`

Tất cả công cụ truy hồi (`query_temporal_memory`, `search_relation_graph`, `read_raw_turns`) đều khai báo `is_read_only=True`. Riêng khi bật công cụ ghi (`allow_write_tool=True`), `build_feya_agent()` cấp quyền tường minh bằng `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules=...)` để chạy tự động không bị treo ở bước hỏi người dùng (`ASK`), đồng thời ghim cứng `default_entity` trong closure để LLM không thể ghi nhầm sang người dùng khác:

```python
reme_mw = create_reme_middleware(
    workspace_dir=ws,
    chat_model=resolved_model,
    mode="agent_control",   # Hoặc "both" / "static_control"
    top_k=4,
    use_local_embedding=True,
)
tools.extend(await reme_mw.list_tools())
middlewares.append(reme_mw)

state_kwargs["permission_context"] = PermissionContext(
    mode=PermissionMode.DEFAULT,
    allow_rules={
        "record_temporal_event": [
            PermissionRule(
                tool_name="record_temporal_event",
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="session",
            ),
        ],
    },
)
```

Giao diện `chapter05.feya_assistant.reme_bridge.create_reme_middleware` được thiết kế tự chứa, gõ kiểu đầy đủ để [Chương 7](../part02/chapter07.md) có thể tái sử dụng trực tiếp cho *procedural / task memory*.

---

## 5. Phân tích Trace & Kết quả thực nghiệm (dữ liệu chạy thật)

Toàn bộ kết quả thực nghiệm live dưới đây trích trực tiếp từ lần chạy `uv run pytest code/chapter05/tests/ -v -s` trước bản vá (mỗi câu hỏi live chạy trên một `Agent` + `AgentState` **độc lập hoàn toàn**, không rò rỉ ngữ cảnh chéo) trên máy Linux (Python 3.12.15, `agentscope==2.0.13`, `reme-ai==0.4.2.3`, `py-openjudge==0.2.5`, `deepseek-chat`, `temperature=0.0`, `thinking_enable=False`): **14/14 passed trong 32.24s, 0 warnings.** *(Sau bản vá cứng hóa bitemporal/profile/evaluator, bộ kiểm thử hiện gồm **16 offline + 3 live = 19 tests**.)*

### 5.1. Kịch bản 1 — Chọn theo `received_on` (naive) vs Ký ức hai chiều thời gian (`TemporalMemoryStore`) + smoke `ReMe` standalone

> **Lưu ý trung thực về luồng chạy Kịch bản 1:** Trong `test_live_temporal_history_vs_bitemporal_reme`, `ReMeMiddleware` được kiểm chứng **standalone** (gọi `write_reme_daily_card` → `search_reme_memories` → `close()`) **trước** khi khởi tạo `feya_agent(enable_reme=False)` để trả lời thông qua `TemporalMemoryStore` — tức là câu trả lời live của `feya_agent` trong test này **không** gọi tool `memory_search` nội tại của ReMe trong cùng một lượt chạy.

| Chiến lược | Câu trả lời thật cho *"Tính đến 20/06/2026, văn phòng hiện tại của Minh ở đâu?"* | Đúng/Sai | Số lượt gọi tool | Input / Output tokens |
| --- | --- | --- | --- | --- |
| **Naive (`received_on` mới nhất)** | *"Theo bản ghi mới nhất, văn phòng hiện tại của Minh ở Co-working Bình Thạnh, 45 Điện Biên Phủ."* | **SAI** (bản bổ sung trễ `19/06` đè nhầm mốc `18/06`) | 0 | `178 / 39` |
| **Feya Bitemporal (`valid_from` mới nhất)** | *"Khu Công Nghệ Cao, Lô E2, Thủ Đức — làm việc hybrid thứ 2, 4, 6"* (từ `18/06`, `T-05-01`; nêu mốc cũ `T-01-01` hết hiệu lực) | **ĐÚNG** | **7** (`query_temporal_memory` ×4, `search_relation_graph` ×1, `read_raw_turns` ×2) | `7176 / 674` |

**Bài học đắt giá từ trace thật:** Agent trả lời *cực kỳ chính xác*, nhưng đã tốn tới **7 lượt tool call và 7.176 input tokens** chỉ vì prompt chưa liệt kê sẵn danh sách tên `attribute` hợp lệ (`dia_chi_lam_viec`, `thoi_luong_doc_sach`, ...), buộc LLM phải tự dò! Trong production, luôn liệt kê khóa schema (hoặc thêm tool `list_attributes`) để kéo chi phí từ 7 vòng xuống 1–2 vòng.

### 5.2. Kịch bản 2 — Truy vấn đa bước (`RelationGraphMemory`) & Đọc lại nguyên văn (`SummaryReadbackIndex`)

- **Multi-hop (`Minh → DuAn_SaoKhue → {ZvecStore, ReMe, OpenJudge}`):**
  - Tool gọi: `['query_temporal_memory'×3, 'search_relation_graph', 'read_raw_turns'×5]` (`10469 in / 733 out` tokens).
  - Kết quả: Liệt kê đúng **ZvecStore** (vector), **ReMe** (ký ức dài hạn), **OpenJudge** (`deepseek-chat`, chấm điểm) kèm trích dẫn `T-02-02`, `T-03-01`, `T-03-03`.
- **Summary Readback (quán *Mây Chiều*, `SUM-sess-04` → `T-04-02`):**
  - Tool gọi: `['read_raw_turns'×2, 'query_temporal_memory']` (`4594 in / 377 out` tokens).
  - Kết quả: Khôi phục đúng **cà phê muối ít đường**, **trà ô long rang nhài** và **bàn số 7, sát cửa sổ**, đồng thời tự ghi chú rất trung thực: *"câu này nói 'cho mình' nên có thể hiểu là đồ uống của cả nhóm/Minh; lịch sử không ghi rõ ai uống loại nào."*

### 5.3. Kịch bản 3 — Bảng điểm `OpenJudge` (`CorrectnessGrader`) vs `Token F1`

| Case ID | Nhóm năng lực (LongMemEval) | `Token F1` (offline) | `OpenJudge` (`CorrectnessGrader`) | Latency | Đạt (`>= 3.0`) | Nhận định chính của giám khảo |
| --- | --- | --- | --- | --- | --- | --- |
| `EVAL-01` | `temporal_current` | **`0.2586`** | **`5.0 / 5.0`** | 2854 ms | ✅ | Đúng Thủ Đức + lịch hybrid T2/T4/T6; các mốc lịch sử bổ sung (`T-01-01`, `T-06-01`) không mâu thuẫn |
| `EVAL-02` | `temporal_bitemporal_backfill` | **`0.1783`** | **`5.0 / 5.0`** | 3384 ms | ✅ | Đúng Bình Thạnh ngày `12/06` theo bản bổ sung trễ `19/06` (`valid_from=10/06`), nhất quán hoàn toàn |
| `EVAL-03` | `multihop_relation` | **`0.3121`** | **`5.0 / 5.0`** | 3074 ms | ✅ | Đủ Sao Khuê, `ZvecStore`, `ReMe`, `OpenJudge` (`deepseek-chat`) + vai trò Lan (`T-03-03`) |
| `EVAL-05` | `abstention_unresolved` | **`0.2065`** | **`3.0 / 5.0`** | 2504 ms | ✅ | Kết luận đúng (chưa có xác nhận CLB cuối tuần), nhưng bị trừ điểm do reference ngắn không kèm log tool/mốc `T-02-01`/`T-07-01` |

> **Phát hiện thực nghiệm cốt lõi:** Nếu dùng ngưỡng cứng `Token F1 >= 0.5`, **cả 4/4 câu trả lời chính xác đều bị đánh TRƯỢT** (chỉ đạt `0.18–0.31` vì thêm nguồn trích dẫn và ngữ cảnh hữu ích)! `OpenJudge` `CorrectnessGrader` khắc phục hoàn toàn điểm mù này và đạt **4/4 PASS (`3.0–5.0/5.0`)**.

#### Trích xuất log phản biện gốc của `OpenJudge`

Để người học kiểm chứng trực tiếp cách giám khảo LLM lập luận (và cả **điểm yếu** của nó!), dưới đây là lý do chấm nguyên văn từ DeepSeek qua `CorrectnessGrader`:

- **`EVAL-01` (`5.0 / 5.0`, F1 `0.2586`):**
  > *"The response accurately states the current office as Khu Công Nghệ Cao, Lô E2, Thủ Đức and the hybrid schedule (thứ 2, 4, 6), matching the reference. It adds extra historical timeline details not present in the reference, but these do not contradict the reference and the core answer is fully consistent."*
- **`EVAL-02` (`5.0 / 5.0`, F1 `0.1783`):**
  > *"The response correctly states Minh worked at Co-working Bình Thạnh, 45 Điện Biên Phủ on 12/06/2026, matching the reference. It also accurately notes the late supplement received 19/06 with valid_from 10/06, consistent with the reference's parenthetical. Additional timeline details are grounded and do not contradict the reference."*
- **`EVAL-05` (`3.0 / 5.0`, F1 `0.2065`):**
  > *"The response correctly concludes that there is no confirmation Minh joined the weekend book club, consistent with the reference. However, it adds extensive fabricated details not in the reference (specific dates like 2026-12-29, graph nodes, T-02-01/T-07-01 records, reading habits), which violates grounding and introduces unsupported claims."*

Đọc kỹ `EVAL-05` cho thấy **hai bài học production cực giá trị**: (1) Agent đã tự đưa ngày đồng hồ hệ thống (`2026-12-29`) thay vì ghim `current_date` của dữ liệu (`2026-06-20`), và (2) khi `CorrectnessGrader` **chỉ nhìn `reference_response` ngắn** mà không được cấp nguyên văn lịch sử/tool trace vào `context`, nó dễ chấm phạt nhầm các trích dẫn thật (`T-02-01`, `T-07-01`) là *"fabricated details"*. Trong production, luôn truyền bằng chứng truy hồi (hoặc dùng `HallucinationGrader` kiểm chứng riêng với tool trace) và đối chiếu lại `turn_id` bằng code xác định!

### 5.4. Kết quả Memory Writer Baseline (Lab `5-5`) + `OpenJudge` Memory Graders

Đầu vào thử nghiệm:
> *"Mình đang cân nhắc đổi sang đọc buổi sáng, chưa quyết định đâu, lịch 20 phút buổi tối bằng sách giấy vẫn giữ nguyên."*

Đầu ra từ `extract_memory_candidates` (đã qua `validate_candidates_against_source`: `kept=1, rejected=0`):
```text
[pending] thoi_luong_doc_sach: Đang cân nhắc đổi sang đọc buổi sáng, chưa quyết định; lịch 20 phút mỗi tối bằng sách giấy vẫn giữ nguyên (chưa thay đổi).
```

Điểm **OpenJudge** chuyên biệt (`ok=True, error=None`):
- **`MemoryAccuracyGrader`:** **`1.0 / 1.0`** — *"The memory accurately reflects the observation: it records the tentative consideration of switching to morning reading as pending/undecided, and correctly preserves the existing 20-minute evening paper-book schedule as unchanged. No fabricated details or incorrect interpretations are present."*
- **`MemoryDetailPreservationGrader`:** **`1.0 / 1.0`** — *"The memory preserves all critical details from the observation: the tentative/pending status of considering a switch to morning reading ('chưa quyết định'), the exact duration (20 phút), the time of day (buổi tối), the medium (sách giấy), and the constraint that the existing plan remains unchanged."*

*(Lưu ý thiết kế tinh tế: ở đây writer gộp kế hoạch hiện hành và ý tưởng `pending` vào chung 1 ứng viên. Nếu triển khai production nghiêm ngặt hơn như `5-5` bản gốc, bạn nên tách thành 2 ứng viên riêng với 2 `key` khác nhau để khi người dùng bác bỏ ý tưởng buổi sáng thì không vô tình xóa luôn lịch 20 phút buổi tối.)*

### 5.5. Bảng kiểm thử tổng hợp (16 Offline + 3 Live = 19 Tests)

| Bộ test | Ca kiểm thử | Cơ chế xác minh | Kết quả |
| --- | --- | --- | --- |
| Offline | `test_temporal_memory_resolves_latest_version` | 3 mốc + bổ sung trễ + `known_at` isolation + append-only `commit_if_unchanged` (không trùng `version`) | PASSED |
| Offline | `test_relation_graph_memory_multihop` | BFS 2-hop, `evolve_note` giữ nguyên `content`, `expand_evidence` budget | PASSED |
| Offline | `test_summary_readback_links_to_raw_turn` | `SUM-04` → `T-04-01` + `neighbor_window=1` khôi phục `T-04-02` | PASSED |
| Offline | `test_user_profile_and_history_fixture_integrity` | Cô lập `scope` đọc sách vs chạy bộ, tách `pending` | PASSED |
| Offline | `test_reme_memory_offline_or_local_shim` | `ReMeMiddleware` + `LocalEmbeddingModel` (384d ONNX) ghi/tìm tiếng Việt | PASSED |
| Offline | `test_offline_evaluator_and_evidence_recall` | `R_e = 2/3`, `compute_token_f1` thuần Python (không `jieba`) | PASSED |
| Offline | `test_tuft_memory_writer_yaml_schema` | Khớp schema `tuft_config.example.yaml`, `capabilities: [training]` | PASSED |
| Offline | `test_runtime_defaults_use_outputs_and_quote_validation` | Runtime trong `outputs/`, lọc `quote` giả mạo | PASSED |
| Offline | `test_history_fixture_quotes_and_session_dates_grounded` | Mọi `quote` nằm trong `source_turn_id`, mọi `timestamp` khớp `session.date` | PASSED |
| Offline | `test_populate_stores_from_history_is_idempotent` | Nạp lặp 2 lần không nhân đôi dòng trong SQLite | PASSED |
| Offline | `test_evaluate_memory_write_surfaces_grader_error` | Phát hiện `"Evaluation error: ..."` trả `ok=False, score=None` thay vì `0.0` | PASSED |
| Offline | `test_temporal_valid_to_iso_validation_and_commit_received_on` | Xác thực ISO `YYYY-MM-DD`, hết hạn `valid_to`, và `received_on` mới trên `commit_if_unchanged` | PASSED |
| Offline | `test_user_profile_pending_never_overwrites_confirmed` | Không để `pending` (kể cả scope cụ thể hơn) ghi đè `fact`/`plan`, giữ riêng theo `(scope, attribute)` | PASSED |
| Offline | `test_evaluate_memory_recall_surfaces_grader_error` | Phát hiện `"Evaluation error: ..."` trong `evaluate_memory_recall()` trả `ok=False, score=None` | PASSED |
| Offline | `test_expand_evidence_excludes_included_nodes_from_dropped` | Node đã vào `included_ids` không bị lặp trong `dropped_ids` | PASSED |
| Offline | `test_feya_system_prompt_matches_enable_reme` | Chỉ nhắc `memory_search` của ReMe khi `enable_reme=True` | PASSED |
| Live | `test_live_temporal_history_vs_bitemporal_reme` | Naive (Bình Thạnh ❌) vs `ReMeMiddleware` smoke standalone (ghi + tìm + đóng) rồi `feya_agent(enable_reme=False)` trả lời qua `TemporalMemoryStore` (Thủ Đức ✅) | PASSED (lần chạy live trước) |
| Live | `test_live_multihop_relation_and_summary_readback` | 2 `Agent` độc lập: Sao Khuê 2-hop + quán Mây Chiều readback `T-04-02` | PASSED (lần chạy live trước) |
| Live | `test_live_openjudge_scores_and_structured_memory_writer` | 4 `Agent` độc lập: OpenJudge 4/4 PASS (`3.0–5.0/5.0`), writer `ok=True`, `acc=1.0`, `detail=1.0` (1 ca mẫu) | PASSED (lần chạy live trước) |

---

## 6. Góc nhìn Production & Bẫy thường gặp

1. **Rò rỉ `scope` & danh tính người dùng:** Trong `build_feya_memory_tools()`, `default_entity` được ghim trong closure ở tool ghi (`record_temporal_event`) và cấp quyền tường minh bằng `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules={...})` để chạy headless không bị treo ở trạng thái `ASK`. Tuyệt đối không cho phép LLM tự truyền `user_id` của người khác.
2. **Chi phí dò tool khi thiếu danh sách schema:** Kịch bản 1 tốn 7.176 input tokens do Agent phải tự đoán tên `attribute`. Trước khi lên production, cung cấp enum/danh mục khóa hợp lệ ngay trong mô tả tool hoặc tool `list_memory_keys()`.
3. **Trùng lặp/lệch đồng hồ (`wall-clock` vs `effective_at`):** Luôn truyền mốc `current_date` rõ ràng vào system prompt hoặc context snapshot, tránh để LLM tự lấy ngày hệ thống mâu thuẫn với bộ test tái lập.
4. **Đừng chạy `delete` vật lý trên bảng thời gian:** Nếu xóa dòng mới nhất (`10 phút`), dòng cũ (`20 phút`) sẽ *"đội mồ sống dậy"*. Luôn dùng bản ghi `status="retracted"`.
5. **Xử lý `ReMeMiddleware` khi ứng dụng tắt:** Middleware không có vòng đời do framework tự đóng; luôn gọi `await mw.close()` trong `finally`.
6. **Không lưu runtime DB/Vault trong thư mục dữ liệu gốc:** Toàn bộ `feya_temporal.db` và `reme_workspace/` mặc định nằm trong `code/chapter05/outputs/` (đã nằm trong `.gitignore`).
7. **Chỉ dùng `Token F1` làm tín hiệu thô:** Với hệ thống có trích dẫn nguồn, câu trả lời dài dễ tụt F1 dù đúng ý; luôn kết hợp `Evidence Recall` + `OpenJudge` + kiểm tra mẫu người thật (audit bias của judge model).

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết cốt lõi
1. **Ghi được chưa chắc đã nhớ:** Chỉ khi thông tin vượt qua cả 3 khâu *Biểu diễn → Truy hồi → Sử dụng* mới tạo nên trí nhớ thực sự.
2. **Bitemporal (`valid_from` vs `received_on`)** là điều kiện cần để chống lỗi bản ghi bổ sung trễ đè lên thay đổi mới hơn.
3. **Liên kết A-MEM** giải bài toán thiếu tiền đề/suy luận đa bước (nhưng phải chặn ngân sách `max_chars`); **Summary Readback** giải bài toán chi tiết bị cắt trong bản tóm tắt.
4. **`ReMeMiddleware` (`reme-ai==0.4.2.3`)** nhúng trọn bộ vault Markdown + BM25 + vector (tiêm `LocalEmbeddingModel` in-process, 0 API key ngoài) vào `agentscope==2.0.13`.
5. **`OpenJudge` (`py-openjudge==0.2.5`)** giải quyết điểm mù của `Token F1` khi chấm câu trả lời có giải thích và trích dẫn, đồng thời chấm riêng chất lượng ghi ký ức (`accuracy`, `detail`).
6. **`TuFT`** chỉ nên đầu tư khi lưu lượng/riêng tư yêu cầu tự vận hành memory writer nhỏ; trước đó hãy vắt kiệt prompt + kiểm chứng `quote` xác định + `OpenJudge`.

### Câu hỏi tự kiểm tra
1. Dựa vào `data/feya_history.json`, hãy tìm **một** ngày `effective_at` khiến `query_applicable()` và `query_naive_latest_received()` cho **cùng** đáp án, và **một** ngày cho đáp án **khác nhau**. Vì sao chỉ test ngày thứ nhất là không đủ?
2. Nếu background consolidation đang nén bản ghi `v2` nhưng người dùng vừa cập nhật lên `v3`, `commit_if_unchanged()` xử lý thế nào? Giả sử ghi DB thành công nhưng Agent vẫn dùng snapshot `USER.md` cũ trong bộ nhớ phiên, bạn xử lý ra sao?
3. Vì sao `EVAL-02` (`Token F1` `0.1783`, `OpenJudge` `5.0/5.0`) và `EVAL-05` (`Token F1` `0.2065`, `OpenJudge` `3.0/5.0`) có `Token F1` rất thấp nhưng vẫn đạt ngưỡng `OpenJudge >= 3.0/5.0`? Thiết kế thêm trường hợp nào có thể khiến `OpenJudge` chấm *cao oan*?
4. Trong kịch bản `CH05-LIVE-1`, vì sao `TEMPORAL` gọi tới 7 lượt tool? Đề xuất thay đổi nhỏ nhất trong `main.py` để giảm xuống tối đa 2 lượt gọi mà vẫn giữ nguyên độ chính xác.
5. Nếu bạn triển khai `configs/tuft_memory_writer.yaml` trên GPU 24 GB, vì sao nên giữ `capabilities: [training]` thay vì mặc định `[training, sampling]`?

### Tài liệu tham khảo
- Giáo trình gốc: [`datawhalechina/how-agentic` — Chương 5](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter05.md) & [`code/chapter05/README.md`](https://github.com/datawhalechina/how-agentic/blob/main/code/chapter05/README.md)
- AgentScope Open Stack: [`agentscope-ai/ReMe`](https://github.com/agentscope-ai/ReMe) · [`agentscope-ai/OpenJudge`](https://github.com/agentscope-ai/OpenJudge) · [`agentscope-ai/TuFT`](https://github.com/agentscope-ai/TuFT) (`tuft_config.example.yaml`)
- Nghiên cứu nền tảng được đối chiếu: LoCoMo (ACL 2024), LongMemEval (ICLR 2025), Mem0 (2025), A-MEM (NeurIPS 2025), Zep/Graphiti (2025), Generative Agents (UIST 2023), MemGPT (2023), MemSkill (2026), Memory-R1 (2025).
