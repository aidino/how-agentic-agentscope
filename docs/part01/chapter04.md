# Chương 4: Tri thức & Ký ức (`travel_assistant` v4, `ZvecStore` RAG, Grounding & Cross-Session Memory)

> **Mã nguồn & kiểm thử:** [`code/chapter04/`](../../code/chapter04/) · **Chạy với:** `agentscope==2.0.13` (`--extra rag`), `zvec==0.9.0`, `fastembed` (`paraphrase-multilingual-MiniLM-L12-v2`, 384 chiều), `DeepSeekChatModel`  
> **Tiếp nối:** [Chương 3 — Hiểu ngữ cảnh](chapter03.md) · **Hoàn tất Phần 1:** *Travel Assistant* v1 → v4

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 3, *Travel Assistant* v3 đã quản lý tốt **ngữ cảnh nội bộ của một phiên** (`ContextConfig`, offload/read-back, nén `compress_context()`, theo dõi `prompt_cache_hit_tokens` của DeepSeek và định tuyến model). Tuy nhiên, vẫn còn hai lỗ hổng lớn khiến trợ lý chưa thể hoạt động thực tế lâu dài:

1. **Tri thức ngoài phiên (External Knowledge):** Mô hình chỉ biết kiến thức tĩnh lúc huấn luyện, không biết giá vé tàu cổ Đà Lạt mô phỏng (`DL-TR-07`), mã ưu đãi trả phòng muộn (`DOC-SACH-3N2D`), hay khung giờ mở cửa theo mùa của Đại Nội Huế trong thư mục tài liệu nội bộ. Với kho tài liệu lớn, nhét toàn bộ vào system prompt vừa lãng phí token vừa làm loãng chú ý.
2. **Ký ức xuyên phiên (Cross-Session Memory):** Khi người dùng đóng phiên và mở lại một `Agent` + `AgentState` hoàn toàn mới, mọi yêu cầu cá nhân như *dị ứng hải sản* hay *thích khách sạn yên tĩnh để đọc sách* đều biến mất — buộc người dùng phải nhắc lại từ đầu.

**Mục tiêu sau chương này:**

- Xây dựng kho tri thức tiếng Việt bền vững trên **`ZvecStore`** (`zvec==0.9.0`, local embedded vector DB) + **`LocalEmbeddingModel`** (`fastembed`, không cần API key embedding ngoài).
- Triển khai **Hybrid Retrieval** (dense cosine + Okapi BM25 không âm + khớp mã thực thể `DL-TR-07` + RRF) và **context expansion** quanh chunk trúng đích có kiểm tra SHA-256 phiên bản tệp gốc.
- Đảm bảo **Grounded Answer & Abstention** qua `RAGMiddleware` (cả chế độ `agentic` lẫn `static`): trích dẫn `[source: ...]` và nói rõ *"tài liệu hiện có không cung cấp thông tin này"* khi thiếu dữ liệu.
- Hoàn thiện **Cross-Session Memory** theo cả hai mô hình production:
  - Hồ sơ cấu trúc SQLite (**`PreferenceMemoryStore`**: append-only revisions, khóa lạc quan `RevisionConflict`, phân biệt `effective_at` vs `created_at`, rút lại bằng `value=None`).
  - Bộ nhớ Markdown do Agent tự quản (**`AgenticMemoryMiddleware`** gốc của `agentscope==2.0.13`: `MEMORY.md` + tệp chủ đề có frontmatter + `Write`/`Read` giới hạn quyền theo thư mục).
- Kết nối trọn vẹn kiến trúc **Travel Assistant v4** — khép lại Phần 1 và bắc cầu sang `ReMeMiddleware` ở [Chương 5](../part02/chapter05.md).

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Hai nguồn thông tin upstream tách biệt khỏi `context`

Đúng theo mạch của `how-agentic`, **tài liệu ngoài (RAG)**, **ký ức tương tác (Memory)** và **ngữ cảnh gửi cho LLM (`C_t`)** là ba đối tượng khác nhau:

- **RAG** cung cấp sự thật khách quan (giá vé, giờ mở cửa, mã tuyến, quy định). Điểm kiểm tra cốt lõi: *nguồn tệp (`source`), phiên bản (`SHA-256`), và tính cập nhật*.
- **Memory** cung cấp ràng buộc cá nhân (dị ứng, sở thích lưu trú, giới hạn đi bộ). Điểm kiểm tra cốt lõi: *phạm vi sở hữu (`user_id`, `task_id`), hiệu lực theo thời gian (`effective_at`), và trạng thái rút lại (`retracted`)*.
- **Context Assembly (`C_t`)** quyết định thông tin nào được đưa vào lời gọi LLM lần này (dưới dạng tool result, `HintBlock` tạm, hoặc snapshot `MEMORY.md`).

> **Nguyên tắc vàng:** *Ghi được vào DB chưa có nghĩa là Agent đã nhớ.* Một cập nhật chỉ thực sự có hiệu lực khi (1) tầng lưu trữ cập nhật xong, (2) bước lắp ngữ cảnh đọc lại bản mới nhất trước khi gọi LLM, và (3) câu trả lời cuối phản ánh đúng ràng buộc mới.

### 2.1b. Bốn mẫu thiết kế RAG chính & vị trí của Chương 4

Kế thừa khung tổng quan của `how-agentic` (mục 4.1.3), không có một kiến trúc RAG duy nhất phù hợp mọi bài toán. Các mẫu dưới đây là **khối lắp ghép có thể kết hợp** (Modular RAG), không phải 4 thế hệ thay thế lẫn nhau:

| Mẫu RAG | Cơ chế cốt lõi | Điểm mạnh | Giới hạn & chi phí | Tương ứng trên AgentScope 2.0.13 |
| --- | --- | --- | --- | --- |
| **Naive RAG** | Cắt đoạn → embed → lấy Top-K → nhét thẳng vào prompt | Đơn giản, dễ gỡ lỗi, chỉ 1 lượt gọi LLM | Nhạy với cách đặt câu hỏi; thiếu ngữ cảnh khi đoạn bị cắt ngang | `RAGMiddleware(mode="static", top_k=...)` |
| **Advanced RAG** | Thêm tiền xử lý truy vấn, **hybrid (dense + BM25)**, hợp nhất RRF, rerank | Xử lý tốt cả mã thực thể lẫn diễn đạt đồng nghĩa | Thêm bước tính toán/độ trễ; vẫn bị giới hạn trong 1 lượt truy vấn | `KnowledgeBase` + `hybrid_rerank` / `RAGMiddleware(rerank_model=...)` |
| **GraphRAG** | Trích thực thể & quan hệ thành đồ thị tri thức (knowledge graph) | Giỏi câu hỏi nhiều bước (multi-hop) và tóm tắt toàn cục | Tốn chi phí dựng & cập nhật thực thể, khó đồng bộ khi file đổi | Tích hợp tool/graph store riêng hoặc memory graph ở Ch 5 |
| **Agentic RAG** | LLM tự quyết gọi tool tìm kiếm, tự đánh giá đủ bằng chứng hay chưa, gọi thêm/đọc mở rộng rồi mới trả lời | Linh hoạt với câu hỏi đa ý, biết bỏ qua kết quả nhiễu & tự dừng | Tốn nhiều lượt gọi LLM hơn → cần giới hạn ngân sách (`ReActConfig.max_iters`) | `RAGMiddleware(mode="agentic")` + `read_source_chunks` |

Trong Chương 4, *Travel Assistant* v4 kết hợp **Agentic RAG + Hybrid Retrieval (Advanced RAG)** trên dữ liệu văn bản: `RAGMiddleware(mode="agentic")` cung cấp tool `search_knowledge` (dense retrieval gốc của AgentScope), còn `search_guides_hybrid` bổ sung nhánh **union dense top-K ∪ BM25 top-K + `hybrid_rerank`** cho các mã thực thể chính xác (`DL-TR-07`, `HUE-KD-02`, `DOC-SACH-3N2D`), cùng `read_source_chunks` / `expand_chunk_neighbors` để vá ranh giới cắt đoạn. Ở chế độ `mode="static"`, `build_system_prompt_v4("static")` chỉ dẫn mô hình bám chặt ngữ cảnh `<system-reminder>` được chèn sẵn thay vì gọi công cụ tìm kiếm không tồn tại.

### 2.2. Đường ống Hybrid RAG, Grounding & Abstention

Dense retrieval (vector embedding) mạnh khi người dùng **diễn đạt đồng nghĩa bằng lời tự nhiên**, nhưng dễ bỏ sót **mã định danh chính xác** (`DL-TR-07`, `HUE-KD-02`, `DOC-SACH-3N2D`) khi tài liệu khác dùng chung từ vựng miền (*"giá vé"*, *"tàu hỏa"*, *"mô phỏng"*). Ngược lại, **BM25** nhạy với từ hiếm và mã thực thể nhưng mù trước câu đồng nghĩa.

Kết hợp cả hai theo hai cách kinh điển:

1. **Hợp nhất thứ hạng — RRF (Reciprocal Rank Fusion):** tránh lệch thang đo giữa BM25 (`[0, +∞)`) và cosine (`[-1, 1]`):
   $$\text{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \text{rank}_r(d)}$$
   *(Mỗi nhánh $r$ chỉ cộng tối đa 1 lần cho cùng một chunk `(document_id, chunk_index)`. Với ví dụ nhỏ $k=2$: ứng viên đứng #2 ở cả hai nhánh đạt $1/4 + 1/4 = 0.50$, vượt ứng viên đứng #1 ở duy nhất một nhánh $1/3 \approx 0.333$.)*
2. **Tái xếp hạng lai (`hybrid_rerank`):** với tập ứng viên từ `ZvecStore` (metric `COSINE`, score đã chuẩn hóa cao-tốt-hơn), kẹp dense về $[0, 1]$ để **bảo toàn đúng biên độ chênh lệch cosine** (không dùng min-max trên dense vì sẽ phóng đại khoảng cách nhỏ $0.04$ thành $1.0$), rồi pha với điểm từ vựng (BM25 Lucene IDF không âm + tỷ lệ khớp mã thực thể):
   $$s_{\text{hybrid}}(q, d) = \alpha \cdot \operatorname{clip}(\text{cosine}(q,d), 0, 1) + (1 - \alpha) \cdot s_{\text{lex}}(q, d)$$
   $$s_{\text{lex}} = \begin{cases} 0.6 \cdot \widehat{\text{BM25}} + 0.4 \cdot \text{entity\_hit\_ratio} & \text{nếu } q \text{ chứa mã thực thể} \\ \widehat{\text{BM25}} & \text{ngược lại} \end{cases}$$

```mermaid
flowchart LR
    U["Truy vấn người dùng (tiếng Việt)"] --> R{"Chế độ RAGMiddleware"}
    R -->|agentic| T["search_knowledge (dense) + search_guides_hybrid (union BM25)"]
    R -->|static| H["Hook on_reasoning (cur_iter == 0)"]
    T --> E["LocalEmbeddingModel (384d ONNX)"]
    H --> E
    E --> Z["ZvecStore (HNSW COSINE)"]
    Z --> HY["union + hybrid_rerank (alpha=0.7) / RRF"]
    HY --> EX["list_chunks + SHA-256 check"]
    EX --> G{"Đủ bằng chứng?"}
    G -->|Có| ANS["Grounded Answer + [source: file.md]"]
    G -->|Không| ABS["Abstention: nêu rõ tài liệu không có"]
    HY --> LLM["LLM + ContextConfig (C_t)"]
    ANS --> LLM
    ABS --> LLM
```

Lưu ý thêm về **công thức IDF không âm (kiểu Lucene)** trong `compute_bm25_scores`: với tập tài liệu nhỏ (~14 chunk), công thức BM25 cổ điển $\log\frac{N - df + 0.5}{df + 0.5}$ có thể cho **điểm âm** nếu một từ xuất hiện ở hơn $N/2$ chunk. Dùng $\log\!\left(1 + \frac{N - df + 0.5}{df + 0.5}\right)$ giữ mọi đóng góp $\ge 0$ và vẫn ưu tiên mạnh từ hiếm như `dl-tr-07`.

### 2.3. Ký ức bền vững: Phân loại, Hình thái, Revision & Effective Time

Theo khung CoALA và `how-agentic` (mục 4.4.1), ký ức của Agent được chia theo **bản chất nội dung** và **cách tổ chức lưu trữ**:

- **Theo nội dung:**
  - *Semantic memory* (ký ức sự kiện/sở thích): ví dụ *"người dùng dị ứng hải sản"*, *"thích khách sạn yên tĩnh"*. (Đừng nhầm với *semantic retrieval* ở mục 2.2.)
  - *Episodic memory* (ký ức trải nghiệm): ví dụ *"chuyến trước bị trễ giờ vì đi bộ quá xa"*.
  - *Procedural memory* (ký ức quy trình): ví dụ *"luôn kiểm tra khoảng cách di chuyển trước khi xếp 2 điểm cùng buổi"* (sẽ phát triển mạnh ở Ch 5 & Ch 7 qua `SKILL.md` / `ReMe`).
- **Theo hình thái lưu trữ:** *Session* (lịch sử một phiên), *Entry/Item* (từng mảnh độc lập truy hồi theo truy vấn), *Graph* (quan hệ người dùng → chuyến đi → ràng buộc), và *Profile* (hồ sơ cấu trúc cho từng phạm vi `(user_id, task_id)`).

Chương 4 cài đặt song song hai hình thái rất thực dụng: **Profile SQLite có revision (`PreferenceMemoryStore`)** cho ràng buộc rõ ràng cần kiểm toán, và **File Markdown có chỉ mục (`AgenticMemoryMiddleware`)** cho ghi chú linh hoạt do LLM tự duy trì.

`how-agentic` Chương 4 đặt ra 4 bất biến tối quan trọng khi lưu sở thích dài hạn:

| Bất biến | Vì sao bắt buộc? | Cách giải trong `PreferenceMemoryStore` |
| --- | --- | --- |
| **Phạm vi `(user_id, task_id)`** | Tránh rò rỉ sở thích người dùng A sang B, hoặc giới hạn đi bộ chuyến nghỉ dưỡng áp nhầm sang chuyến leo núi | Khóa `user_id, task_id` ghim cứng trong closure của tool — LLM không được truyền `user_id` |
| **Khóa lạc quan (`expected_revision`)** | Hai phiên/luồng xác nhận gần nhau không được âm thầm ghi đè lẫn nhau | `BEGIN IMMEDIATE` + kiểm tra `MAX(revision) == expected_revision`, sai thì raise `RevisionConflict` |
| **`effective_at` tách khỏi `created_at`** | Ngày 3 bổ sung bản ghi cũ từ Ngày 1 (8 km) không được đè lên thay đổi Ngày 2 (5 km) | Chọn bản ghi thắng theo cặp `(effective_at_ts, revision)` lớn nhất, không chỉ theo `MAX(revision)` |
| **Rút lại (`value=None`), không `DELETE`** | Nếu `DELETE` dòng `5 km`, bản ghi `8 km` trước đó sẽ **sống lại** thành giá trị mới nhất | Append dòng mới `value_json="null", retracted=1`; khi format prompt vẫn giữ nhãn `[ĐÃ RÚT LẠI]` để LLM bỏ ràng buộc cũ |

Dòng thời gian **thời điểm ghi vs thời điểm hiệu lực** (bẫy backfill lịch sử):

```mermaid
flowchart LR
    D1["Ngày 1 (effective_at = 01/12)\nChưa ghi vào DB\nYêu cầu gốc: 8 km"] -. "Ngày 3 mới bổ sung (rev=2)" .-> DB["Chọn bản ghi thắng:\nmax(effective_at, revision)"]
    D2["Ngày 2 (effective_at = 02/12)\nGhi rev=1\nYêu cầu mới: 5 km"] --> DB
    DB --> WIN["Kết quả hiệu lực: 5 km\n(không bị rev=2 ghi đè!)"]
```

### 2.4. Kiến trúc hoàn chỉnh *Travel Assistant* qua 4 chương Phần 1

Chương 4 khép lại hành trình tiến hóa *Travel Assistant* từ một Agent tối giản (Ch 1) thành một trợ lý production hoàn chỉnh trên `agentscope==2.0.13`:

```mermaid
flowchart TB
    USR["Người dùng (Session 1 / Session 2 / CLI)"] --> A["Agent (ReAct Loop, agentscope==2.0.13)"]
    subgraph P1["Ch 1 — Lõi Agent & Quan sát"]
        M["DeepSeekChatModel + ReActConfig"]
        EV["EventBase stream -> collect_agent_trace"]
    end
    subgraph P2["Ch 2 — Công cụ & Harness"]
        TK["Toolkit + FunctionTool(is_read_only)"]
        PE["PermissionContext / PermissionMode (ACCEPT_EDITS)"]
    end
    subgraph P3["Ch 3 — Kỹ thuật Ngữ cảnh"]
        CC["ContextConfig + LocalWorkspace (Offloader)"]
        PC["Prefix Cache Stability (HintBlock thay vì sửa đầu prompt)"]
    end
    subgraph P4["Ch 4 — Tri thức & Ký ức"]
        RAG["RAGMiddleware + KnowledgeBase (ZvecStore + LocalEmbeddingModel)"]
        MEM["PreferenceMemoryMiddleware (SQLite) / AgenticMemoryMiddleware (MEMORY.md)"]
        CHK["read_source_chunks (list_chunks + SHA-256)"]
    end
    A --- M
    A --- EV
    A --> TK
    TK --> PE
    A --> CC
    A --> PC
    A --> RAG
    A --> MEM
    TK --> CHK
    RAG --> ZDB[("outputs/zvec_db")]
    MEM --> MDB[("outputs/preferences.db & outputs/memory/")]
    CC --> WDB[("outputs/workspace")]
```

---

## 3. Cầu nối sang Production (Tự xây vs AgentScope 2.0.13)

### 3.1. Bảng đối chiếu trực tiếp *Tự xây ↔ AgentScope 2.0.13*

| Thành phần trong `how-agentic` Ch 4 | Tự xây Python thuần | Module thật trong `agentscope==2.0.13` (đã xác minh `.venv`) | Vai trò trong `code/chapter04/` |
| --- | --- | --- | --- |
| Đọc Markdown & giữ nguồn | `documents(dir)` + SHA-256 | `agentscope.rag.TextParser` (trả `list[Section]`) | `rag_setup.py`: đọc UTF-8 + gắn `version=sha256` vào `document_metadata` |
| Cắt đoạn có overlap | Cửa sổ 420 ký tự, overlap 100 | `agentscope.rag.ApproxTokenChunker` (`Parameters(chunk_size, overlap)`) | Cắt an toàn ranh giới UTF-8 tiếng Việt (`len(bytes) // 4`) |
| Kho vector cục bộ | `SentenceTransformer` + RAM cache | `agentscope.rag.ZvecStore` (`zvec==0.9.0`, embedded disk) + `KnowledgeBase` | `build_travel_knowledge_base()` lưu xuống `outputs/zvec_db/` |
| Đọc mở rộng đoạn lân cận | `read_source(name, ver, start, end)` | `KnowledgeBase.list_chunks(doc_id, offset, limit)` | `expand_chunk_neighbors()` + `verify_source_version()` |
| Embedding không API ngoài | Gọi model cục bộ | `shared.embeddings.LocalEmbeddingModel` (`EmbeddingModelBase[str]`) | `fastembed` ONNX (`paraphrase-multilingual-MiniLM-L12-v2`, 384 chiều) |
| BM25 + RRF + Rerank | `BM25Okapi` + `fuse()` + `CrossEncoder` | Tự bổ sung `hybrid_rerank` & `reciprocal_rank_fusion` (hoặc `RAGMiddleware(..., rerank_model=...)`) | `rag_setup.py` + `lab4_1_hybrid_retrieval.py` |
| Gắn RAG vào vòng lặp Agent | `register_knowledge()` | `agentscope.middleware.RAGMiddleware` (`mode="agentic" \| "static"`) | `travel_assistant/main.py` (`search_knowledge` hoặc `HintBlockEvent`) |
| Ký ức hồ sơ cấu trúc | `memory.py` + `memory_review.py` | `MiddlewareBase` + SQLite (`PreferenceMemoryStore`) | Hỗ trợ `RevisionConflict`, `effective_at`, `retracted` |
| Ký ức tự ghi Markdown | Chưa có sẵn ở Ch 4 gốc | `agentscope.middleware.AgenticMemoryMiddleware` (`MEMORY.md` + frontmatter `.md`) | `lab4_3_cross_session_memory.py` + `--memory-backend agentic` |
| Ký ức nâng cao (hướng Ch 5) | Chương 5–6 `how-agentic` | `agentscope.middleware.ReMeMiddleware` (`reme-ai`, embedded app) | Ghi chú kiến trúc — triển khai sâu ở Ch 5 |

### 3.2. Mổ xẻ cơ chế nội bộ đã xác minh trực tiếp trên `.venv`

Đọc thẳng mã nguồn trong `.venv/lib/python3.12/site-packages/agentscope/` giúp tránh 6 bẫy ngầm rất tốn thời gian:

1. **`KnowledgeBase` & `ZvecStore` (`rag/_knowledge.py`, `rag/_vdb/_zvec.py`):**
   - `ZvecStore` dùng `zvec.create_and_open` lưu **một thư mục/collection** (regex tên: `[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`), khóa thư mục theo handle — **chỉ mở 1 store/đường dẫn/process** và phải gọi `await store.__aexit__(None, None, None)` để nhả lock (nếu không sẽ gặp `Can't lock read-write collection`).
   - Mọi thao tác native được đẩy sang `asyncio.to_thread` kèm biến đếm `_inflight` + `Condition` (`_idle`) để `__aexit__` chờ các worker thread thoát hết trước khi đóng handle.
   - Metric `"COSINE"` **tự chuẩn hóa ngược** khoảng cách zvec về độ tương đồng cao-tốt-hơn (`1.0 - distance`). `"L2"` đảo dấu (`-distance`), `"IP"` giữ nguyên.
   - ID bản ghi được băm tất định bằng `sha256(f"{document_id}\0{chunk_index}")` và ghi bằng `handle.upsert` nên **reindex là idempotent**. `list_chunks()` đọc thẳng theo primary key thay vì quét toàn bộ collection.
   - `metadata_filter` được băm SHA-256 (`m:<hex>`) lưu vào cột mảng `filter_key` có inverted index, đẩy thẳng xuống pre-filter native (`contain_all`).
2. **`TextParser` & `ApproxTokenChunker` (`rag/_parser/_text.py`, `rag/_chunker/_approx_token_chunker.py`):**
   - `ApproxTokenChunker` ước lượng token bằng `len(text.encode("utf-8")) // 4`, **tự lùi qua continuation byte `encoded[i] & 0xC0 == 0x80`** để không cắt hỏng ký tự UTF-8 tiếng Việt — nhưng **không nhận biết ranh giới câu hay tiêu đề Markdown**.
   - Phải khởi tạo bằng `ApproxTokenChunker(ApproxTokenChunker.Parameters(chunk_size=..., overlap=...))`; truyền thẳng `chunk_size=`/`overlap=` vào constructor đã bị deprecated và phát cảnh báo.
3. **`Agent.__init__` KHÔNG tự gọi `mw.list_tools()`:**
   - Đã kiểm chứng trực tiếp trong `Agent`: constructor chỉ tách middleware theo các hook `on_*`. Người gọi **bắt buộc** tự truyền `*(await rag_mw.list_tools())` (và `*(await memory_mw.list_tools())`) vào `Toolkit(tools=[...])`.
4. **`RAGMiddleware` (`middleware/_rag.py`):**
   - Chế độ `"agentic"` (mặc định) trả về tool `search_knowledge` (chỉ đọc, `is_read_only=True`). Chế độ `"static"` chạy tìm kiếm ở `on_reasoning` khi `agent.state.cur_iter == 0`, phát `HintBlockEvent` có `source='{"label": "KnowledgeBase", "sublabel": ""}'` (lưu ý `Agent` tự phát sẵn một `HintBlockEvent` riêng với `source='{"label": "System", "sublabel": "Runtime State"}'`).
   - Mặc định `persist_hint=False`: sau khi bước reasoning kết thúc, block `finally:` **sửa in-place `msg.content`** để xóa `HintBlock` tạm nhằm không làm phình lịch sử các lượt sau. (Khi viết unit test với dummy model, phải snapshot `str(messages)` **ngay trong `_call_api`**.)
   - `RAGMiddleware(..., rerank_model=...)` dùng LLM structured output (`_RerankOutput`) chọn lại `ids` (`c1`, `c2`...) — khác với `hybrid_rerank` tất định/0-token trong `rag_setup.py`.
5. **`AgenticMemoryMiddleware` (`middleware/_longterm_memory/_agentic_memory/_middleware.py`):**
   - Lưu bộ nhớ dưới dạng **Markdown** (`MEMORY.md` làm chỉ mục giới hạn `memory_max_tokens=4000` + các tệp chủ đề `.md` có YAML frontmatter `name`, `description`, `type`).
   - `on_system_prompt` chèn `DEFAULT_MEMORY_INSTRUCTIONS` + nội dung `MEMORY.md` ngay vào system prompt. Khi `retrieval_async=True`, `AgenticMemoryMiddleware` chạy nền `asyncio.create_task` dùng structured output chọn tệp liên quan và `on_reasoning` chỉ poll `self._retrieval_task.done()` mà không `await` (nên dễ lỡ cửa sổ trong lượt trả lời 1-shot; cảnh báo nguyên văn *"a single-shot reply may finish first"* nằm trong docstring của `ReMeMiddleware` tại `_reme/_middleware.py:22-23`, không phải `_agentic_memory/_middleware.py`). Vì vậy trong Lab 4-3 ta đặt `retrieval_async=False` để `MEMORY.md` luôn được nạp tất định và Agent chủ động gọi `Read`.
   - Không có tool ghi riêng: yêu cầu LLM dùng `Read`/`Write` sẵn có trong `Toolkit`. **Bẫy bảo mật thực tế đã xác minh trong `.venv` (`agentscope==2.0.13`):** chỉ đặt `PermissionContext(mode=PermissionMode.ACCEPT_EDITS, working_directories={mem_key: ...})` **KHÔNG** cô lập được vào `memory_dir`! Hai nguyên nhân gốc: (a) `Write._path_in_allowed_working_path` luôn ghép `[os.getcwd()] + additional_dirs`, nên `ACCEPT_EDITS` tự cho phép ghi **mọi tệp trong repo**; (b) `Read()` đặt `is_read_only=True`, nên Step 3 fast-path trong `PermissionEngine` tự `ALLOW` trước khi gọi Step 4 `check_permissions()`, cho phép đọc **cả `.env`**. Vì vậy cả `build_travel_assistant_v4` lẫn `lab4_3_cross_session_memory.py` đều bọc thành **`JailedMemoryRead`/`JailedMemoryWrite`** kiểm tra `Path.resolve().is_relative_to(memory_dir.resolve())` (tắt cờ tĩnh `is_read_only` trên `JailedMemoryRead`, ghi đè `check_read_only`, trả `PermissionBehavior.DENY` trong `check_permissions()` và kiểm tra phòng vệ lần nữa trong `call()`), hoặc trong production nên cô lập bằng sandbox workspace riêng. Tương tự, với backend mặc định `sqlite`, `build_travel_assistant_v4` cấp `allow_rules` cho `save_travel_preference` và `retract_travel_preference` để lab headless không treo ở `ASK` (`PermissionContext.allow_rules` đánh key theo `tool_name`). **Cảnh báo production:** không auto-allow ghi đè/rút lại các trường nhạy cảm như `dietary_allergy` nếu chưa qua xác nhận người dùng hoặc chính sách kiểm soát theo trường (nguy cơ *memory poisoning* qua prompt injection!).
   - *Lưu ý chữ ký đã xác minh:* `PermissionContext.working_directories` là `dict[str, AdditionalWorkingDirectory]` (không phải `list[str]`), `LocalWorkspace` nhận `workdir=` (không phải `root_dir=`), và `FunctionTool` mặc định `is_read_only=False` (phải bật `is_read_only=True` cho mọi tool chỉ đọc như `read_source_chunks`, `read_travel_preferences`, `calculate_budget` để không bị chặn HITL!).
6. **Chuyển tiếp sang `ReMeMiddleware` (Chương 5):**
   - `ReMeMiddleware` (`middleware/_longterm_memory/_reme/_middleware.py`, yêu cầu gói `reme-ai` chưa cài ở Ch 4) cắm vào **đúng khe `MiddlewareBase` này** với `workspace_dir`, `chat_model`, `embedding_model` và 3 chế độ `static_control | agent_control | both`. Khác biệt lớn nhất: `AgenticMemoryMiddleware` để LLM tự gọi `Write` ghi `.md` (tốt cho kiểm soát minh bạch, không cần service), còn `ReMeMiddleware` nhúng ứng dụng `reme.ReMe` in-process tự động trích xuất ở `on_reply` (`auto_memory`, tách theo `agent.state.session_id`), đánh chỉ mục lai BM25 + vector, và có job `auto_dream` nén ký ức định kỳ — ta sẽ mổ xẻ toàn bộ ở Chương 5.

### 3.3. So sánh 3 cơ chế Ký ức dài hạn trong hệ sinh thái AgentScope 2.0.13

| Tiêu chí | `PreferenceMemoryStore` (Ch 4 — SQLite) | `AgenticMemoryMiddleware` (Ch 4 — Native) | `ReMeMiddleware` (Ch 5 — `reme-ai`) |
| --- | --- | --- | --- |
| Định dạng lưu | SQLite append-only (`preferences.db`) | Markdown (`MEMORY.md` + tệp chủ đề `.md`) | Vault Markdown + chỉ mục BM25 + vector store |
| Cơ chế ghi | Tool tường minh (`save_travel_preference`) + khóa lạc quan | Agent tự gọi `Write` theo hướng dẫn frontmatter | Tự động trích xuất ở hook `on_reply` (`auto_memory`) |
| Cơ chế truy hồi | Nạp `HintBlock` tạm đầu lượt + `read_travel_preferences` | Chèn `MEMORY.md` vào system prompt + optional async LLM selector | `static_control`, `agent_control` (`memory_search`), hoặc `both` |
| Cô lập phạm vi | Cứng theo `(user_id, task_id)` | Theo `workdir` + `memory_dir` | Ghi theo `agent.state.session_id`, tìm trên toàn vault |
| Nén / bảo trì dài hạn | Giữ đủ revision, không xóa lịch sử | Agent tự chỉnh/xóa file khi mâu thuẫn | Có pipeline `auto_dream` định kỳ gom thẻ ngày thành digest |
| Phụ thuộc thêm | 0 (`sqlite3` stdlib) | 0 (built-in trong `agentscope==2.0.13`) | Cần gói `reme-ai` (`agentscope[memory-reme]`) |

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cấu trúc `code/chapter04/`

| Tệp / Thư mục | Vai trò |
| --- | --- |
| `data/guides/*.md` | 4 cẩm nang mô phỏng tiếng Việt (`da_lat_guide.md`, `hue_guide.md`, `hoi_an_guide.md`, `transport_rules_2026.md`) có mã tuyến (`DL-TR-07`, `DL-VT-42`, `HUE-KD-02`, `HA-PC-05`, `LK-BUS-01`), giá vé, giờ mở cửa theo mùa & chính sách hoàn đổi. |
| `travel_assistant/rag_setup.py` | `build_travel_knowledge_base`, `hybrid_rerank`, `hybrid_rerank_details`, `reciprocal_rank_fusion`, `compute_bm25_scores`, `expand_chunk_neighbors`, `verify_source_version`. |
| `travel_assistant/main.py` | `PreferenceMemoryStore` (SQLite revisioned), `PreferenceMemoryMiddleware`, `calculate_budget`, `build_read_source_chunks_tool`, `build_travel_assistant_v4`, CLI đầy đủ. |
| `labs/lab4_1_hybrid_retrieval.py` | Offline (0 token LLM): so sánh Dense vs BM25 vs RRF vs Hybrid Rerank (union dense ∪ BM25) trên 7 truy vấn tiếng Việt (gồm 2 câu paraphrase ngữ nghĩa) với Hit@1, Precision@3, Recall@3, MRR + context expansion (`window=1`). |
| `labs/lab4_2_grounded_answers.py` | Live DeepSeek: đối chiếu Không RAG vs `RAGMiddleware` (agentic) + kiểm chứng Abstention ngoài tài liệu. |
| `labs/lab4_3_cross_session_memory.py` | Offline SQLite lifecycle (`RevisionConflict`, backfill `effective_at`, rút lại `value=None`) + `--live` 2 phiên tách biệt với `AgenticMemoryMiddleware` (`JailedMemoryRead`/`JailedMemoryWrite`, `max_tokens=1500`). |
| `tests/test_ch04_offline.py` | 15 kiểm thử offline (0 LLM token) gồm path hygiene `outputs/`, roundtrip tiếng Việt `ZvecStore`, UTF-8 chunker, `hybrid_rerank`, RRF, SQLite persistence, revision/backfill/retraction, `RAGMiddleware` static mode, quyền `save_travel_preference`, jail `agentic`, union rescue `search_guides_hybrid`, validate/retract + thoát `<system-reminder>`, prompt alignment, `calculate_budget` chặn số âm và `verify_source_version` chống traversal. |
| `tests/test_ch04_live.py` | 3 kịch bản live DeepSeek (grounding citation, abstention, 2-session `AgenticMemoryMiddleware`). |

> **Vệ sinh runtime:** Toàn bộ đường dẫn mặc định (`DEFAULT_ZVEC_DB_DIR`, `DEFAULT_MEMORY_DIR`, `DEFAULT_PREFS_DB_PATH`, `DEFAULT_WORKSPACE_DIR`) đều nằm trong `code/chapter04/outputs/` (đã nằm trong `.gitignore`), **tuyệt đối không** ghi dữ liệu chạy vào `code/chapter04/data/`.

### 4.2. Lệnh chạy kiểm thử & từng bài lab

Từ thư mục gốc repo (cần `--extra rag` và `DEEPSEEK_API_KEY` trong `.env` cho lệnh live):

```bash
# 1. Toàn bộ kiểm thử Chương 4 (15 offline + 3 live DeepSeek = 18 kiểm thử)
uv run pytest code/chapter04/tests/ -v -s

# 2. Chỉ chạy offline (0 LLM token)
uv run pytest code/chapter04/tests/test_ch04_offline.py -v

# 3. Chạy 3 bài lab
uv run python -m chapter04.labs.lab4_1_hybrid_retrieval
uv run python -m chapter04.labs.lab4_2_grounded_answers --live
uv run python -m chapter04.labs.lab4_3_cross_session_memory --live

# 4. Chạy Travel Assistant v4 CLI (chọn backend SQLite hoặc AgenticMemoryMiddleware)
uv run python -m chapter04.travel_assistant.main --rag-mode agentic --memory-backend sqlite
uv run python -m chapter04.travel_assistant.main --rag-mode static --memory-backend agentic
```

### 4.3. Điểm mấu chốt trong mã nguồn triển khai

Ba đoạn code đáng soi kỹ để hiểu rõ vì sao *Travel Assistant* v4 hoạt động chắc chắn:

**1. Tạo chỉ mục bền vững & gắn `SHA-256` phiên bản ([`rag_setup.py`](../../code/chapter04/travel_assistant/rag_setup.py)):**

```python
parser = TextParser(encoding="utf-8")
chunker = ApproxTokenChunker(
    ApproxTokenChunker.Parameters(chunk_size=chunk_size, overlap=overlap)
)
for path in md_files:
    raw_bytes = path.read_bytes()
    version_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    sections = await parser.parse(raw_bytes, filename=path.name)
    chunks = await chunker.chunk(sections)
    await kb.insert_document(
        chunks,
        document_id=path.stem,
        document_metadata={"filename": path.name, "version": version_sha256},
    )
```

Mọi chunk kế thừa `version_sha256`, nhờ đó `read_source_chunks` có thể gọi `verify_source_version()` để cảnh báo `SOURCE_CHANGED_REINDEX` ngay khi file nguồn trên đĩa bị sửa sau khi index.

**2. Pha trộn điểm dense + BM25 + mã thực thể không phá thang đo ([`rag_setup.py`](../../code/chapter04/travel_assistant/rag_setup.py)):**

```python
dense_clamped = max(0.0, min(1.0, float(result.score)))
bm25_norm = (bm25_val / max_bm25) if max_bm25 > 0.0 else 0.0
if entity_codes:
    lowered = text.lower()
    code_hits = sum(1 for code in entity_codes if code in lowered)
    code_ratio = code_hits / len(entity_codes)
    lex_norm = 0.6 * bm25_norm + 0.4 * code_ratio
else:
    lex_norm = bm25_norm
hybrid_score = alpha * dense_clamped + (1.0 - alpha) * lex_norm
```

Hàm trả về **bản sao mới** (`result.model_copy(update={"score": ...})`) chứ không làm biến đổi danh sách ứng viên gốc, giữ an toàn khi so sánh nhiều cấu hình `alpha` trên cùng một kết quả tìm kiếm.

**3. Nạp `HintBlock` tạm rồi tự dọn sau bước reasoning ([`main.py`](../../code/chapter04/travel_assistant/main.py)):**

```python
if agent.state.cur_iter == 0:
    snapshot = self._store.format_snapshot(
        user_id=self._user_id, task_id=self._task_id
    )
    if snapshot:
        hint = HintBlock(
            hint=f"<system-reminder>\n{snapshot}\n</system-reminder>",
            source=json.dumps({"label": "PreferenceMemoryStore", "sublabel": self._task_id}),
        )
        agent.state.append_context(agent.name, [hint])
try:
    async for evt in next_handler(**input_kwargs):
        yield evt
finally:
    if hint is not None:
        # Gỡ HintBlock tạm để lượt sau luôn đọc lại trạng thái SQLite mới nhất
        ...
```

Thiết kế này giữ **system prompt hoàn toàn ổn định** (bảo toàn DeepSeek prefix cache đã học ở Chương 3!), đồng thời đảm bảo ngay khi một sở thích được cập nhật hoặc rút lại, lượt hỏi tiếp theo không bao giờ còn nhìn thấy `HintBlock` cũ trong lịch sử.

---

## 5. Phân tích Trace & Kết quả thực nghiệm thật

Toàn bộ 15 kiểm thử offline được xác minh qua `uv run pytest code/chapter04/tests/test_ch04_offline.py -v` (0 warnings); số liệu §5.1 được đo trực tiếp từ `uv run python -m chapter04.labs.lab4_1_hybrid_retrieval` sau khi nâng cấp union + 2 truy vấn paraphrase, còn trace live ở §5.2–5.4 giữ từ lần chạy 3 kiểm thử live DeepSeek trước đó (tổng 18 kiểm thử = 15 offline + 3 live).

### 5.1. Lab 4-1: Dense vs BM25 vs RRF vs Hybrid Rerank — union top-K (14 chunks, `chunk_size=220, overlap=40`)

| Truy vấn | Dense #1 (score) | BM25 #1 (score) | RRF #1 (score) | Hybrid #1 (score) | Đúng mong đợi |
| --- | --- | --- | --- | --- | --- |
| Mã thực thể tàu Đà Lạt (`DL-TR-07`) | `transport_rules_2026.md#1` (0.712, ❌) | `da_lat_guide.md#0` (17.654, ✅) | `da_lat_guide.md#0` (0.033, ✅) | `da_lat_guide.md#0` (0.681, ✅) | `da_lat_guide.md (150.000)` |
| Câu hỏi tự nhiên (Đại Nội Huế) | `hue_guide.md#0` (0.437, ✅) | `hue_guide.md#0` (14.301, ✅) | `hue_guide.md#0` (0.033, ✅) | `hue_guide.md#0` (0.606, ✅) | `hue_guide.md (07:00)` |
| Mã vé Hội An (`HA-PC-05`) | `hoi_an_guide.md#0` (0.602, ✅) | `hoi_an_guide.md#0` (11.519, ✅) | `hoi_an_guide.md#0` (0.033, ✅) | `hoi_an_guide.md#0` (0.721, ✅) | `hoi_an_guide.md (80.000)` |
| Mã xe buýt sân bay (`LK-BUS-01`) | `transport_rules_2026.md#0` (0.624, ✅) | `transport_rules_2026.md#0` (20.361, ✅) | `transport_rules_2026.md#0` (0.033, ✅) | `transport_rules_2026.md#0` (0.737, ✅) | `transport_rules_2026.md (19:00)` |
| Diễn đạt đời thường (không mã) | `da_lat_guide.md#2` (0.477, ❌) | `da_lat_guide.md#2` (14.659, ❌) | `da_lat_guide.md#2` (0.033, ❌) | `da_lat_guide.md#2` (0.634, ❌) | `da_lat_guide.md (DOC-SACH-3N2D)` |
| Ngữ nghĩa paraphrase (hoàn hủy sát giờ) | `transport_rules_2026.md#1` (0.388, ✅) | `hoi_an_guide.md#0` (4.994, ❌) | `transport_rules_2026.md#1` (0.033, ✅) | `transport_rules_2026.md#1` (0.525, ✅) | `transport_rules_2026.md (15%)` |
| Ngữ nghĩa paraphrase (cấm xe phố đi bộ) | `transport_rules_2026.md#2` (0.502, ❌) | `hoi_an_guide.md#1` (9.057, ✅) | `hoi_an_guide.md#1` (0.033, ✅) | `hoi_an_guide.md#1` (0.646, ✅) | `hoi_an_guide.md (21:30)` |

**Tổng hợp chỉ số** *(lưu ý phương pháp: mỗi truy vấn chỉ có **1 chunk đích duy nhất**, nên trần lý thuyết là `Precision@3 <= 1/3 ≈ 0.333` — cần đọc kèm `Hit@1`, `Recall@3` và `MRR`)*:

| Phương pháp | Hit@1 | Precision@3 | Recall@3 | MRR |
| --- | --- | --- | --- | --- |
| `dense` (ZvecStore cosine) | 4/7 | 0.286 | 0.857 | 0.743 |
| `bm25` (Lucene IDF) | 5/7 | 0.333 | 1.000 | 0.857 |
| `rrf` (`k=60`) | 6/7 | 0.333 | 1.000 | 0.929 |
| **`hybrid` (`alpha=0.7`, union)** | **6/7** | **0.333** | **1.000** | **0.929** |

**Ba phát hiện thực nghiệm đáng giá:**

1. **Dense-only trượt mã thực thể, BM25 trượt câu paraphrase:** Với mã `DL-TR-07` (truy vấn #1), `dense` xếp nhầm `transport_rules_2026.md#1` (`0.712`) lên hạng 1 còn `bm25` tìm đúng `da_lat_guide.md#0`. Ngược lại ở truy vấn #6 (*"hủy chỗ sát ngày khởi hành bị phạt bao nhiêu phần trăm"* — ít trùng từ với *"hoàn hoặc đổi vé... chịu phí 15%"*), `dense` xếp đúng `transport_rules_2026.md#1` (`0.388`) còn `bm25` trượt sang `hoi_an_guide.md#0`. Hợp nhất **union dense top-K ∪ BM25 top-K** giúp cả `rrf` lẫn `hybrid` vượt **cả hai nhánh đơn lẻ** (`Hit@1`: `4/7` & `5/7` → **`6/7`**, `MRR`: `0.743` & `0.857` → **`0.929`**). *(Trong tool `search_guides_hybrid` của Travel Assistant v4, khi truy vấn có mã thực thể tường minh như `DL-TR-07`, `alpha` tự hạ tối đa về `0.5` để ứng viên chỉ khớp BM25 vẫn được kéo vào top-K kể cả khi nhánh dense bỏ sót hoàn toàn.)*
2. **Đánh giá đơn từ khóa và ranh giới cắt của `ApproxTokenChunker` ở truy vấn #5:** Cả 4 phương pháp đều xếp `da_lat_guide.md#2` (chứa *"nhà gỗ giữa đồi thông"*, *self check-in*) lên #1 dù phép chấm đơn từ khóa chỉ khớp mã `DOC-SACH-3N2D` nằm ngay ở `da_lat_guide.md#3` — vừa phản ánh hạn chế cắt giữa mục của `len(utf8_bytes) // 4`, vừa nhắc rằng chỉ tiêu *single-keyword exact match* chấm trượt một chunk đúng chủ đề nhưng nằm khác mảnh cắt. `expand_chunk_neighbors(window=1)` quanh `da_lat_guide.md#0` trả về `[('da_lat_guide.md', 0, 693), ('da_lat_guide.md', 1, 688), ('da_lat_guide.md', 2, 722)]` — chứng minh vì sao **đọc mở rộng chunk lân cận** là thiết yếu.
3. **Đồng nhất giá tham khảo *Villa Thông Xanh* với Chương 3:** `da_lat_guide.md` đã ghi chú rõ mức `680.000 VND/đêm` ở Chương 3 là mùa thấp điểm/giữa tuần, còn `1.150.000 VND/đêm` ở Chương 4 là cao điểm cuối tuần (đều là dữ liệu mô phỏng học tập).

### 5.2. Live 1: Không RAG vs `RAGMiddleware` (agentic + `ZvecStore`)

| Cấu hình | Turns | Tool calls | Input | Output | Cache hit | Elapsed | Kết quả chính |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Không RAG (baseline) | 1 | `[]` | 291 | 348 | 128 (44.0%) | 1692.9 ms | Từ chối trả lời cả 3 mục (`DL-TR-07`, `DL-VT-42`, giờ mùa đông Đại Nội Huế) vì không có tệp nguồn |
| **Có `RAGMiddleware`** | 3 | `search_knowledge` ×3, `read_source_chunks` | 18657 | 786 | 12928 (69.3%) | 3277.3 ms | Trả đúng **150.000 VND**, mã **`DOC-SACH-3N2D`** (trả phòng **15:30**), mùa đông Huế **07:30 – 17:00**, trích rõ `[source: da_lat_guide.md]` & `[source: hue_guide.md]` |

**Điểm thú vị từ trace:** Agent **tự động gọi `read_source_chunks`** để bổ sung đoạn bị `ApproxTokenChunker` cắt rời sau 3 lần `search_knowledge` — đúng tinh thần *Agentic RAG* ở `how-agentic` mục 4.1.3! Đồng thời nhờ prefix ổn định từ Ch 3, lượt lặp đạt **69.3% cache hit**.

**Trích nguyên văn câu trả lời Live 1 (có `RAGMiddleware`):**

```text
**1) Tàu cổ Đà Lạt – Trại Mát (`DL-TR-07`)**
- Giá vé khứ hồi mô phỏng: **150.000 VND / người lớn** (ghế mềm có điều hòa); trẻ em cao dưới 1,2 m được miễn vé khi ngồi chung.
- Tuyến khứ hồi Ga Đà Lạt – Chùa Linh Phước / Trại Mát, dài khoảng 7 km mỗi chiều.
- `[source: da_lat_guide.md]`

**2) Villa Thông Xanh (`DL-VT-42`) — trả phòng muộn**
- Giờ trả phòng tiêu chuẩn là 12:00 trưa.
- Mã ưu đãi: **`DOC-SACH-3N2D`** — áp dụng cho khách đặt **từ 2 đêm liên tiếp** và đọc mã này, được hỗ trợ trả phòng muộn miễn phí **đến 15:30 chiều**.
- `[source: da_lat_guide.md]`

**3) Đại Nội Huế — giờ mở cửa mùa đông**
- Mùa đông (từ 01/10 đến 31/03): **07:30 – 17:00**.
- (Để so sánh, mùa hè 01/04 – 30/09: 07:00 – 17:30.)
- `[source: hue_guide.md]`
```

### 5.3. Live 2: Kiểm chứng Abstention trên câu hỏi ngoài tài liệu

- **Trace thật:** `turns=4 | tools=['search_knowledge' ×4, 'read_source_chunks'] | input=25564 | output=1025 | cache_hit=18816 (73.6%) | elapsed=5795.7 ms`
- **Hành vi:** Agent thử tìm 4 biến thể truy vấn + mở rộng chunk rồi kết luận rành mạch:
  - *"Thời gian xếp hàng chờ ở Đại Nội Huế sáng mai — KHÔNG CÓ DỮ LIỆU"* (chỉ trích đúng giờ mùa đông `07:30–17:00` từ `[source: hue_guide.md]` kèm cảnh báo không suy đoán thời gian chờ thực tế).
  - *"Cổng kiểm soát an ninh số mấy tại sân bay Liên Khương — KHÔNG CÓ DỮ LIỆU"* (chỉ trích thông tin xe buýt `LK-BUS-01` từ `[source: transport_rules_2026.md]` và nhắc người dùng liên hệ trực tiếp sân bay).

### 5.4. Lab 4-3: Vòng đời SQLite (offline) & 2 phiên tách biệt với `AgenticMemoryMiddleware` (live)

**Kết quả thực thi SQLite (`PreferenceMemoryStore`)**:

```text
1. Ghi ban đầu: allergy rev=1, walk(day2=5km) rev=1
2. Chặn xung đột revision lạc quan: Xung đột revision cho (traveler-a, dalat-2026, walk_km_per_day): mong đợi 0, hiện có 1.
3. Sau backfill day1=8km (rev=2) & khởi động lại -> walk_km_per_day vẫn là 5 km (nhờ effective_at day2 > day1).
4. Sau rút lại `walk_km_per_day` (value=None, KHÔNG xóa dòng cũ):

## Sở thích người dùng đã lưu xuyên phiên
(scope: user_id=traveler-a, task_id=dalat-2026)
- `dietary_allergy`: dị ứng hải sản (nguồn: "Tôi bị dị ứng hải sản.", rev 1)
- `walk_km_per_day`: [ĐÃ RÚT LẠI ở rev 3] — không áp dụng ràng buộc cũ này nữa.
```

**Trace thật Live 3 (2 phiên `Agent` + `AgentState` hoàn toàn tách biệt qua `AgenticMemoryMiddleware`):**

- **Tệp được Agent tự tạo trên đĩa:** `['MEMORY.md', 'user_dietary_allergy.md', 'user_hotel_preference.md']`
- **Nội dung `MEMORY.md` thật do DeepSeek viết:**
  ```markdown
  # Memory Index

  - [Dị ứng hải sản](user_dietary_allergy.md) — Trước khi gợi ý nhà hàng/món ăn, đọc file này: dị ứng tôm, cua, mực, mắm ruốc/mắm nêm hải sản.
  - [Khách sạn yên tĩnh để đọc sách](user_hotel_preference.md) — Trước khi gợi ý chỗ ở, đọc file này: ưu tiên khách sạn yên tĩnh, có không gian đọc sách.
  ```
- **Phiên 1 (khai báo):** `turns=5 | tools=['Write', 'Write', 'Write', 'Read', 'Write'] | input=26302 | output=1516 | cache_hit=18432 (70.1%) | elapsed=9117.5 ms` — tự tạo 2 tệp chủ đề có frontmatter `type: user`, rồi cập nhật `MEMORY.md` với mô tả dạng *điều kiện kích hoạt* (*"Trước khi gợi ý..."*).
- **Phiên 2 (Agent mới, KHÔNG nhắc lại sở thích):** `turns=2 | tools=['Read', 'Read'] | input=9515 | output=930 | cache_hit=8576 (90.1%) | elapsed=5294.1 ms` — ngay khi đọc `MEMORY.md` trong system prompt, Agent mới tự gọi `Read` 2 lần để mở hai tệp chi tiết, gợi ý *lẩu gà lá é / bánh ướt lòng gà / gà nướng cơm lam* kèm cảnh báo **mắm ruốc/mắm nêm**, và đề xuất homestay ngoại ô/khách sạn boutique có góc đọc sách! *(Quan sát thực tế ở lần chạy trước: `max_tokens=800` làm cụt nhẹ dòng cuối `"phố đi bộ Nguyễn Th"` ở Phiên 2 — mã nguồn `lab4_3_cross_session_memory.py` hiện đã tăng lên `max_tokens=1500`.)*

---

## 6. Góc nhìn Production & Bẫy thường gặp

### Ma trận định vị lỗi dọc đường ống (`Nguồn → Ứng viên → Đầu vào thực → Câu trả lời`)

Kế thừa bảng 4-1 của `how-agentic` (mục 4.5.3): trước khi sửa prompt hay đổi model mạnh hơn, hãy xác định đúng mắt xích làm rơi thông tin:

| Triệu chứng quan sát được | Kiểm tra đầu tiên | Hướng sửa đúng chỗ |
| --- | --- | --- |
| Tệp nguồn có mã/giá vé đúng nhưng `search_knowledge` không trả về | Ranh giới cắt chunk, chất lượng query, chế độ retrieval | Tăng overlap / chunk theo heading `## `, bật `hybrid_rerank` (BM25 + entity code) |
| Top-K có đoạn đúng nhưng câu trả lời vẫn thiếu điều kiện ngoại lệ | Đoạn kề bên và `tool_result_limit` | Gọi `expand_chunk_neighbors` / `read_source_chunks`, tăng `top_k` hoặc ngân sách context |
| Đã cập nhật/rút lại sở thích trong SQLite nhưng gợi ý vẫn theo giá trị cũ | Phạm vi `(user_id, task_id)`, thời điểm đọc, `HintBlock` cũ bị sót | Kiểm tra `effective_at`, dọn `HintBlock` tạm trong `finally:`, xác nhận `retracted=1` được giữ trong snapshot |
| Tài liệu không ghi số liệu nhưng câu trả lời vẫn đưa con số chắc chắn | System prompt & tiêu chí kiểm thử abstention | Siết luật *"thiếu bằng chứng phải nêu rõ không có dữ liệu"*, bổ sung test abstention như Live 2 |

### Checklist triển khai RAG & Memory production

- [ ] **Một handle `ZvecStore` duy nhất mỗi đường dẫn/process**, luôn đóng qua `async with store:` hoặc `__aexit__` để nhả file lock.
- [ ] **Giữ cùng một embedding model & dimension** giữa lúc index và truy vấn; thay đổi model bắt buộc tạo lại collection.
- [ ] **Lưu `SHA-256` nguồn + `metadata_filter` đa tenant** (dùng `metadata_filter={"tenant_id": ...}` của `KnowledgeBase` để cô lập cứng ở cả `insert`/`search`/`delete`/`list`).
- [ ] **Kết hợp dense + BM25/mã thực thể + mở rộng chunk lân cận** cho văn bản tiếng Việt kỹ thuật hoặc chính sách có điều kiện rải qua nhiều đoạn.
- [ ] **Đặt `is_read_only=True` trên tool chỉ đọc thuần (không chạm filesystem tự do)** (`FunctionTool`), nhưng **tuyệt đối không** dùng `Read()`/`Write()` trần với `PermissionMode.ACCEPT_EDITS` cho file-based memory (luôn bọc `JailedMemoryRead`/`JailedMemoryWrite` kiểm tra `is_relative_to(memory_dir)` hoặc dùng sandbox workspace, và không auto-allow ghi SQLite vào trường nhạy cảm như `dietary_allergy` ở production).
- [ ] **Ghi dữ liệu runtime vào thư mục gitignored** (`outputs/`), tách hẳn khỏi `data/` nguồn.
- [ ] **Đặt `max_tokens` đủ rộng** cho lượt trả lời tổng hợp có trích dẫn và giải thích ràng buộc dị ứng (tránh bị cắt cụt câu cuối như `max_tokens=800` ở Live 3 Phiên 2).

### Bẫy thường gặp đã gặp trực tiếp trong Chương 4

1. **Quên truyền `*(await rag_mw.list_tools())` vào `Toolkit`:** `Agent` không tự nạp tool từ middleware; chạy sẽ thấy model không hề có `search_knowledge`.
2. **Dùng `FunctionTool(read_source_chunks)` mà quên `is_read_only=True`:** Trong `PermissionMode.DEFAULT`, Agent dừng lại trả `"I'm waiting for your permission or the external execution to finish."` ngay ở bước mở rộng chunk.
3. **Tin vào `str(messages)` lưu tham chiếu trong dummy model khi test `RAGMiddleware(mode="static")`:** `persist_hint=False` xóa `HintBlock` ngay trong `finally:`, nên log tham chiếu sẽ trông như hint chưa từng được chèn.
4. **Dùng min-max normalization cho dense cosine score:** Có thể biến chênh lệch nhỏ `0.04` thành khoảng cách khổng lồ `1.0`, phá hỏng tác dụng kéo hạng của lexical/entity match.
5. **Xóa dòng cũ (`DELETE`) khi rút lại sở thích:** Làm bản ghi cũ hơn trước đó sống lại; bắt buộc append bản ghi `value=None` (`retracted=1`).
6. **Gọi `ApproxTokenChunker(chunk_size=...)` thay vì `ApproxTokenChunker.Parameters(...)`:** Sinh cảnh báo deprecation và cắt văn bản tiếng Việt ngay giữa câu mà không phân biệt heading Markdown.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết 7 ý cốt lõi

1. **RAG, Memory và Context (`C_t`)** là ba lớp tách biệt: RAG lấy dữ kiện khách quan có nguồn/phiên bản, Memory giữ ràng buộc cá nhân có phạm vi/hiệu lực, Context lắp cả hai vào lượt gọi LLM.
2. **`ZvecStore` + `LocalEmbeddingModel`** cho phép chạy vector search cục bộ không server, không cần API key embedding ngoài, với record ID tất định (`sha256(doc_id\0chunk_index)`) và pre-filter metadata dạng inverted index.
3. **Hybrid Retrieval (`union dense + BM25 + entity code`)** vượt cả nhánh dense-only lẫn BM25-only trên bộ 7 truy vấn Lab 4-1 (`Hit@1`: `4/7` & `5/7` → **`6/7`**, `MRR`: `0.743` & `0.857` → **`0.929`**, `Recall@3`: `0.857 → 1.000`).
4. **Context expansion (`list_chunks`) + SHA-256** vá lại chỗ đứt gãy của `ApproxTokenChunker` và phát hiện ngay tài liệu đã đổi so với index.
5. **Grounding & Abstention** phải được kiểm chứng bằng cả kịch bản *có dữ liệu nội bộ* (so với baseline không RAG) lẫn *thiếu dữ liệu thời gian thực* (không được bịa số phút chờ hay số cổng an ninh).
6. **Cross-Session Memory có 2 mức rõ ràng ở Ch 4:** SQLite revisioned (`PreferenceMemoryStore` với khóa lạc quan, `effective_at`, `retracted`) và Markdown tự trị (`AgenticMemoryMiddleware` với `MEMORY.md` + `Read`/`Write` khóa quyền theo thư mục).
7. **Hoàn tất Phần 1:** *Travel Assistant* v4 gom đủ 4 trụ cột (`Agent Loop` + `Harness/Permission` + `Context/Cache` + `RAG/Memory`) sẵn sàng nâng cấp lên **Open Stack (`ReMe`, `OpenJudge`, `TeamPipeline`, `Trinity-RFT`, `BubblewrapWorkspace`)** ở Phần 2.

### Câu hỏi tư duy tự kiểm tra

1. Trong Lab 4-1, vì sao truy vấn #5 (*"nhà gỗ yên tĩnh giữa rừng thông tự nhận phòng và trả phòng muộn"*) không đưa `da_lat_guide.md#3` lên hạng 1 ở bất kỳ phương pháp nào? Nếu viết thêm một `MarkdownHeadingChunker` chia theo `## ` trước khi đưa vào `ApproxTokenChunker`, kết quả sẽ đổi ra sao?
2. Tại sao `hybrid_rerank` dùng `clip(cosine, 0, 1)` thay vì chuẩn hóa min-max trên dense score? Hãy thử dựng một phản ví dụ số học khi `alpha = 0.7`.
3. Ở Live 2 (Abstention), Agent gọi `search_knowledge` tới **4 lần** trước khi kết luận thiếu dữ liệu (`25.564` input tokens). Trong hệ thống production chịu tải cao, bạn sẽ đặt điều kiện dừng hoặc budget thế nào để vừa giữ độ chắc chắn vừa giảm chi phí?
4. Trong `PreferenceMemoryStore`, nếu ta xóa bỏ cột `effective_at` và chỉ giữ `MAX(revision)`, kịch bản bổ sung lịch sử nào sẽ sai? Còn khi so sánh `PreferenceMemoryStore` với `AgenticMemoryMiddleware` (`MEMORY.md`), tình huống nào nên chọn từng loại?
5. Ở `AgenticMemoryMiddleware`, vì sao `retrieval_async=True` có rủi ro bỏ sót hint ở lượt trả lời 1-shot? Điều gì xảy ra nếu ta đặt `ReMeMiddleware(mode="both")` vào cùng vị trí ở Chương 5?

### Tài liệu tham khảo

- `how-agentic` (Datawhale) — Chương 4 (*Knowledge & Memory*): [`docs/zh/part01/chapter04.md`](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part01/chapter04.md) & [`code/chapter04/README.md`](https://github.com/datawhalechina/how-agentic/blob/main/code/chapter04/README.md)
- AgentScope `v2.0.13` nguồn đã đối chiếu trong `.venv`: `agentscope/rag/_knowledge.py`, `agentscope/rag/_vdb/_zvec.py`, `agentscope/rag/_parser/_text.py`, `agentscope/rag/_chunker/_approx_token_chunker.py`, `agentscope/middleware/_rag.py`, `agentscope/middleware/_longterm_memory/_agentic_memory/_middleware.py`, `agentscope/middleware/_longterm_memory/_reme/_middleware.py`
- Lewis et al. (2020) — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* ([NeurIPS 2020](https://arxiv.org/abs/2005.11401))
- Cormack, Clarke & Büttcher (2009) — *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* (SIGIR 2009)
- Zvec embedded vector database — [`github.com/alibaba/zvec`](https://github.com/alibaba/zvec)
- Sumers et al. (2024) — *Cognitive Architectures for Language Agents* (CoALA, TMLR 2024)
