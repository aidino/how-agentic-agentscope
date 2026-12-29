# Chương 7: Agent Tự tiến hóa (*Thị trấn Đèn Lồng — Mini Town*, Hot-Reload `SKILL.md`, Program Self-Correction, `ReMe` & `OpenJudge` Archive)

> **Mã nguồn & kiểm thử:** [`code/chapter07/`](../../code/chapter07/) · **Chạy với:** `agentscope==2.0.13`, `reme-ai==0.4.2.3`, `py-openjudge==0.2.5`, `DeepSeekChatModel` (không cần Docker hay GPU)  
> **Tiếp nối Phần 2:** [Chương 6 — Cộng tác Đa Agent](chapter06.md) · **Bản gốc đối chiếu:** [`how-agentic` Chương 7](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter07.md)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 5, trợ lý *Feya* đã lưu và truy hồi ký ức xuyên phiên; ở Chương 6, đội *Tech Editorial & Code Studio* đã phân công nhiều vai trò để kiểm duyệt chéo và bàn giao sản phẩm đồng bộ. Nhưng sau khi một nhiệm vụ kết thúc — dù thất bại vì vi phạm ràng buộc hay thành công nhờ một chuỗi thao tác chuẩn xác — **nếu mọi bài học chỉ nằm lại trong lịch sử hội thoại cũ, hệ thống sẽ phải trả giá lặp đi lặp lại ở nhiệm vụ kế tiếp**.

**Agent Tự tiến hóa (Self-Evolving Agents)** giải quyết chính câu hỏi đó *khi giữ nguyên hoàn toàn trọng số mô hình nền* (phương pháp cập nhật trực tiếp tham số mô hình bằng học tăng cường được tách sang Chương 8 — Agentic RL):

> *Làm thế nào biến trải nghiệm thực thi và phản hồi kiểm chứng của nhiệm vụ trước thành kinh nghiệm, kỹ năng (`SKILL.md`) hoặc chương trình kiểm tra mà nhiệm vụ sau thực sự nạp lại, gọi dùng và cải thiện đáng kể mà không gây thoái hóa (regression)?*

Theo mạch *灯火小镇* trong `how-agentic` Chương 7, chúng ta triển khai môi trường tương tác text/CLI nhẹ ***Thị trấn Đèn Lồng (Mini Town)*** tại [`code/chapter07/town/`](../../code/chapter07/town/) với 4 màn chơi nối tiếp:

| Kịch bản | Địa điểm | Giới hạn điện / âm lượng | Ràng buộc tối thiểu & kho | Vai trò trong vòng lặp tiến hóa |
| --- | --- | --- | --- | --- |
| `plaza_trial` | Quảng trường Đồng Hồ | `50W`, `max_volume=3` | `≥3 đèn`, `≥3 ghế`, `1..3 loa`; kho `{6, 10, 3}` | Màn 1 (phát triển): ngoài trời, bắt buộc có loa |
| `riverbank_relay` | Bờ sông Đèn Hoa | **`40W`**, `max_volume=2` | **`≥5 đèn`**, `≥4 ghế`, `1..2 loa`; kho `{6, 8, 2}` | Màn 2 (chuyển giao): `5 đèn + 1 loa = 40W` đạt, `6 đèn = 42W` trượt |
| `library_quiet` | Thư viện Thị trấn | `20W`, **`max_volume=0`** | `≥4 đèn`, `≥6 ghế`, **`0 loa`**; kho `{6, 10, 1}` | Màn 3 (phạm vi mới): `scope: library`, `mode: quiet` |
| `workshop_boundary` | Xưởng Đèn Lồng | **`40W`**, `max_volume=2` | `≥5 đèn`, `≥5 ghế`, `1 loa`; kho `{5, 5, 1}` | Màn 4 (kiểm thử biên): `40W == 40W`, bắt lỗi `>=` |

**Mục tiêu sau chương này:**

- Phân biệt rạch ròi **3 tầng đối tượng tiến hóa**: *Kinh nghiệm (Experience)*, *Chỉ dẫn & Kỹ năng (`SKILL.md`)* và *Chương trình vận hành (Program / Harness)*.
- Thiết kế vòng lặp **Phản hồi → Đề xuất ứng viên → Kiểm chứng độc lập → Chốt chặn chống thoái hóa (`CandidateArchive`) → Nạp nóng (Hot-Reload) & Rollback**.
- Hiểu sâu cơ chế bên dưới `.venv`: cache theo `mtime` của `LocalSkillLoader`, điểm gắn skill vào `Toolkit`, `TracingMiddleware`, `PermissionEngine.check_permission()` bất đồng bộ, tái sử dụng `ReMeMiddleware` từ Chương 5 và tích hợp an toàn **`py-openjudge==0.2.5`**.
- Đọc hiểu **trung thực** kết quả thực nghiệm — kể cả trường hợp *nạp thêm `SKILL.md` làm tăng token khi baseline đã đạt `1.0`* và bẫy *`TrajectoryStepEfficiencyGrader` chấm `1.0` cho một bước nộp lỗi*.

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Ba tầng tiến hóa từ trải nghiệm nhiệm vụ

Một lần vấp lỗi ở Bờ sông — ví dụ đề xuất `6 đèn lồng × 2W + 1 loa × 30W = 42W > 40W` — có thể để lại cải tiến ở ba cấp độ sâu dần. Tách rõ ba tầng này giúp kỹ sư chọn đúng nơi cần sửa thay vì nhét mọi thứ vào system prompt:

| Tầng tiến hóa | Đối tượng lưu lại | Ví dụ trong *Thị trấn Đèn Lồng* | Cách nhiệm vụ sau tái sử dụng | Nghiên cứu nền tảng (`how-agentic`) |
| --- | --- | --- | --- | --- |
| **1. Kinh nghiệm (Experience)** | Bộ ba *điều kiện – hành động – kết quả* truy nguyên được về trace gốc | "Ở Bờ sông (`power_limit_w=40`), `6 đèn + 1 loa = 42W` bị từ chối; `5 đèn + 1 loa = 40W` đạt." | Truy hồi thẻ bài học liên quan khi gặp ràng buộc tương tự | **Reflexion** (phản tư bằng văn bản giữa các lần thử), **ACE** (cập nhật gia tăng từng mục) |
| **2. Chỉ dẫn & Kỹ năng (Skills)** | Quy trình thao tác tổng quát dạng Markdown (`SKILL.md`), không hard-code số liệu cũ | "Luôn gọi `inspect_venue` + `inspect_inventory` trước; cộng đủ watt đèn, loa và `overhead_w`; cô lập `scope: library`." | `LocalSkillLoader` nạp nóng vào `Toolkit` qua công cụ `Skill` | **SkillOpt** (chỉnh sửa có giới hạn trên dev/val), **GEPA** (bể ứng viên bổ trợ), **AutoSkill** |
| **3. Chương trình (Program / Harness)** | Hàm Python tất định, kiểm tra kiểu chặt và giữ nguyên thông tin lỗi | Hàm `check_town_plan(plan, venue, inventory)` bắt buộc đủ trường, kiểm tồn kho, `overhead_w`, dùng `>` thay vì `>=` | Agent tự gọi trước khi nộp hoặc Harness ép chạy làm cổng chặn | **Meta-Harness**, **Darwin Gödel Machine** (tìm kiếm nhánh từ kho lưu trữ), **RRSI** |

> **Phân biệt "sửa xong lần này" và "tự tiến hóa":** Nếu Tiểu Đăng giảm số đèn từ 6 xuống 5 ngay trong phiên Bờ sông rồi giao xong việc, đó chỉ là *khắc phục cục bộ*. Chỉ khi bài học được chưng cất thành thẻ `ReMe`, `SKILL.md` hoặc hàm kiểm tra đã qua kiểm chứng — **và một phiên Agent hoàn toàn mới nạp lại, gọi dùng thực sự** — hệ thống mới thật sự tiến hóa.

### 2.2. Hai ranh giới an toàn và vòng lặp có Anti-Regression Gate

Mọi bản cập nhật tự động do LLM đề xuất đều tiềm ẩn rủi ro: quá khớp vào bài tập phát triển, làm tụt điểm trên tác vụ cũ (regression), cắt mất thông tin lỗi trong output công cụ, hoặc rò rỉ quy tắc của địa điểm này sang địa điểm khác. Vì vậy kiến trúc phải giữ vững **hai ranh giới cứng**:

1. **Tách *đề xuất* và *nghiệm thu*:** `skill_evolver` / `CodeRepairAgent` chỉ có quyền ghi đúng tệp ứng viên (`SKILL.md` hoặc `town_checker.py`). Bộ chấm điểm trong `MiniTownEnv.evaluate()` và 7 test case biên nằm bên ngoài, bất khả xâm phạm.
2. **Tách *lưu trữ ứng viên* và *kích hoạt sản xuất*:** Mọi ứng viên (kể cả ứng viên kém) đều được ghi append-only để giữ lịch sử phân nhánh và chẩn đoán, nhưng `active_version_id` **chỉ tự động nâng cấp khi điểm mới cao hơn nghiêm ngặt** phiên bản đang kích hoạt.

```mermaid
flowchart TB
    T["Nhiệm vụ mới\n(MiniTownEnv sạch)"] --> A["Agent thực thi\n(LocalSkillLoader + Toolkit\n+ TracingMiddleware)"]
    A --> E["Nghiệm thu độc lập\nMiniTownEnv.evaluate() / 7 unit tests"]
    E --> R{"Đúc kết từ\nexecution trace"}
    R -- "Kinh nghiệm" --> RM["ReMe Workspace\n(Procedural Memory)"]
    R -- "Quy trình" --> SE["evolve_skill_from_failure()\n-> SKILL.md ứng viên"]
    R -- "Logic tất định" --> PE["CodeRepairAgent\n-> check_town_plan() ứng viên"]
    SE --> V["Chấm điểm kết hợp\nVerifier (60%) + OpenJudge (40%)\n+ AST top-level / env sạch + RLIMIT + python -I"]
    PE --> V
    V --> G{"Anti-Regression Gate\nscore mới > score active?"}
    G -- "Có: record_promoted" --> AC["CandidateArchive\nCập nhật active_version_id"]
    G -- "Không: record_retained" --> KE["Giữ nguyên bản active cũ\n(vẫn lưu ứng viên để phân tích)"]
    AC -- "Hot-reload qua mtime\n(không sửa code lõi)" --> A
    AC -. "rollback(version_id)" .-> A
```

### 2.3. Tầng Kinh nghiệm: Reflexion & cập nhật gia tăng ACE

Một ghi chú kiểu *"lần sau nhớ kiểm tra kỹ hơn"* không mang lại giá trị hành động. Theo `how-agentic` Mục 7.2, một bản ghi kinh nghiệm đạt chuẩn cần đủ 3 thành phần:

- **Điều kiện (Condition):** Bối cảnh áp dụng (ví dụ Bờ sông có `power_limit_w=40`, `min_lanterns=5`, không phải mọi địa điểm đều có thông số giống nhau).
- **Hành động (Action):** Bước cụ thể đã thực hiện (chỉ tính `1 loa = 30W` mà quên cộng `6 đèn × 2W = 12W`).
- **Kết quả & nguồn gốc (Outcome & Provenance):** Phản hồi thật từ bộ kiểm tra môi trường (`42W > 40W`), kèm phân biệt rạch ròi giữa *dữ kiện đã xác minh* và *giả thuyết sửa đổi chưa kiểm thử*.

Ở cấp độ thuật toán:
- **Reflexion** tách vòng lặp thành *Actor → Evaluator → Reflector*: lưu văn bản phản tư ngoài mô hình để lần thử tiếp theo đọc lại mà không đụng trọng số.
- **Agentic Context Engineering (ACE)** tránh viết lại toàn bộ sổ tay sau mỗi nhiệm vụ; thay vào đó nó giữ ID từng mục kinh nghiệm và áp dụng *incremental patch* (chỉ cập nhật mục liên quan, chuyển các chỉnh sửa chưa rõ phạm vi vào hàng chờ xác nhận):

```diff
- Chuẩn bị loa cho mọi đêm hội trong thị trấn.
+ Khi địa điểm yêu cầu khuếch âm (`min_speakers > 0`), chuẩn bị loa và đọc
+ `max_volume`, `power_limit_w` hiện tại; tại `scope: library` (`mode: quiet`),
+ cấm dùng loa (`speakers = 0`, `volume = 0`).
```

### 2.4. Tầng Kỹ năng: GEPA, chỉnh sửa có giới hạn (SkillOpt) & chia tập dữ liệu

Khi nhiều kinh nghiệm lặp lại ổn định, chúng được chuẩn hóa thành `SKILL.md`. Trong `how-agentic` Mục 7.3, hai nguyên lý quan trọng giúp tránh làm hỏng kỹ năng cũ:

1. **Chỉnh sửa có giới hạn (Bounded Edits — SkillOpt):** Thay vì để LLM viết mới 100% `SKILL.md` mỗi vòng (rất dễ đánh rơi các quy tắc vốn đang chạy tốt), chỉ cho phép tăng/giảm/sửa cục bộ một vài mục dựa trên bằng chứng từ trace.
2. **Chia 3 tập tác vụ (Dev / Validation / Held-out Test):**
   - *Development tasks:* Dùng để lộ lỗi và gợi ý bản chỉnh sửa `SKILL.md`.
   - *Validation tasks:* Dùng để chọn giữa bản hiện tại và ứng viên (chấp nhận nếu điểm tăng).
   - *Held-out Test tasks:* Chỉ chạy **sau khi đã khóa phiên bản** để đo hiệu quả thực sự và phát hiện quá khớp.
3. **Bể ứng viên bổ trợ (GEPA):** Một phiên bản có điểm trung bình chưa cao nhất vẫn có thể giỏi nhất ở nhóm ca biên khó (ví dụ xử lý `scope: library`). Giữ riêng *bể ứng viên* với *bản đang chạy production* cho phép kết hợp điểm mạnh mà không mạo hiểm triển khai sớm.

### 2.5. Tầng Chương trình: Meta-Harness & kho ứng viên phân nhánh

Chỉ dẫn Markdown vẫn phải đi qua suy luận xác suất của LLM, dễ quên cộng một hạng mục hoặc nhầm `>=` với `>`. Theo *Meta-Harness* (`how-agentic` Mục 7.4.1), không chỉ công thức tính toán mà **chính cách Harness giữ hay cắt phản hồi lỗi** cũng quyết định khả năng tự sửa của Agent:

```json
// Kém (chỉ báo thất bại, Agent phải đoán mò):
{"ok": false}

// Tốt (MiniTownEnv.step trả đầy đủ thông tin để định vị đúng chỗ sai):
{
  "ok": false,
  "errors": ["Tổng công suất vượt trần: 42W > 40W (đèn 6x2W + loa 1x30W)."],
  "total_power_w": 42,
  "power_limit_w": 40,
  "overhead_w": 0,
  "satisfied_checks": 7,
  "total_checks": 8,
  "plan_hash": "a1b2c3d4e5f6"
}
```

Khi kết hợp với **Darwin Gödel Machine**, kho lưu trữ ứng viên cho phép rẽ nhánh từ một phiên bản cha bất kỳ (`parent_id`) thay vì luôn vá đè lên phiên bản mới nhất:

```mermaid
flowchart LR
    V1["v1_weak (0.3412)\nĐoán số, default 0"] --> V2["v2_reference_baseline (0.9500)\nACTIVE & BEST (mốc đối chiếu)"]
    V2 --> V3["v3_regressed (0.2100)\nRút gọn làm mất inspect\n(RETAINED, không kích hoạt)"]
    V2 -. "nhánh thử nghiệm tương lai\n(parent_id=v2_reference_baseline)" .-> V4["v4_compact (?)\nTối ưu độ dài SKILL.md"]
```

### 2.6. Cô lập phạm vi & phương trình hòa vốn

Ở Màn 3 (`library_quiet`), Thư viện cấm dùng loa (`speakers = 0`, `max_volume = 0`), còn Quảng trường và Bờ sông bắt buộc có tối thiểu 1 loa. Khi thêm quy tắc mới, phải **gắn phạm vi tường minh** (`scope: library`) và chạy kiểm thử hồi quy trên *cả* tác vụ cũ (`plaza_trial` / `riverbank_relay`) lẫn tác vụ mới (`library_quiet`). Nếu cần `rollback("v1")`, thao tác quay lui chỉ đổi *bản hướng dẫn cho các tác vụ tương lai*; mọi bản ghi nghiệm thu và lịch sử `archive.history` đã diễn ra vẫn được bảo toàn nguyên vẹn.

Cuối cùng, tự tiến hóa **không miễn phí**. Nếu chi phí đầu tư một lần để sinh và kiểm chứng là $C_{\text{evolve}}$, chi phí trung bình một tác vụ trước cập nhật là $c_{\text{base}}$ và sau cập nhật là $c_{\text{new}}$ (với chất lượng tương đương), điểm hòa vốn chỉ đạt được khi:

$$C_{\text{evolve}} + n \cdot c_{\text{new}} \le n \cdot c_{\text{base}} \iff n \ge \frac{C_{\text{evolve}}}{c_{\text{base}} - c_{\text{new}}}$$

Nếu $c_{\text{new}} \ge c_{\text{base}}$ (chẳng hạn nạp một `SKILL.md` dài dòng cho bài toán mà baseline đã đạt `1.0`), cập nhật đó **không bao giờ hòa vốn theo chi phí token** — chỉ đáng giữ nếu nó giảm rõ rệt rủi ro vi phạm quy tắc ở các ca biên hiếm.

---

## 3. Cầu nối sang Production: Tự xây vs AgentScope 2.0.13 & Open Stack

| Cơ chế gốc (`how-agentic` Ch 7) | Nếu tự xây từ đầu phải lo gì | Giải pháp `agentscope==2.0.13` + Open Stack | Vị trí trong `code/chapter07/` |
| --- | --- | --- | --- |
| Môi trường tương tác có kiểm chứng độc lập | Quản lý state, validate kiểu nghiêm ngặt, hash phương án, tách quyền tool | `MiniTownEnv` + `FunctionTool(is_read_only=...)` + `PermissionContext(mode=DEFAULT)` | `town/scenarios.py`, `town/env.py` |
| Thu thập execution trajectory & telemetry | Gắn hook vòng lặp LLM/tool, gom token/cache, liên kết OTel span | `TracingMiddleware` (`agentscope.middleware`) + `collect_agent_trace()` | `evolution/skill_evolver.py` |
| Nạp nóng `SKILL.md` không sửa code lõi | Quét thư mục, parse YAML frontmatter, làm mới cache khi tệp đổi | **`LocalSkillLoader(scan_subdir=True)`** + `Toolkit(skills_or_loaders=[...])` + tool `Skill` | `evolution/skill_evolver.py` |
| Kho kinh nghiệm dài hạn (Experience layer) | Lưu thẻ Markdown, đánh chỉ mục BM25/vector, truy hồi theo ngữ cảnh | **`ReMe` (`reme-ai==0.4.2.3`)** qua `create_reme_middleware()` tái sử dụng từ Ch 5 | `evolution/skill_evolver.py` |
| Thẩm định ứng viên tự động & kiểm lỗi mã | Viết prompt giám khảo, parse điểm, phòng ngừa `GraderError` bị ẩn thành `0.0` | **`py-openjudge==0.2.5`**: `InstructionFollowingGrader`, `CorrectnessGrader`, `SyntaxCheckGrader`, `CodeStyleGrader`, `CodeBugDetectionGrader`, `TrajectoryStepEfficiencyGrader` | `evolution/program_evolver.py` |
| Tự sửa script có kiểm thử cách ly | Viết AST allowlist, chạy subprocess lọc secret/rlimit có timeout | `validate_candidate_ast()` (top-level) + `subprocess.run([sys.executable, "-I", "-c", ...], env=..., preexec_fn=...)` + `build_program_repair_tools()` | `evolution/program_evolver.py` |
| Kho phiên bản chống thoái hóa & rollback | Chống ghi đè, ghi nguyên tử, tách `active` khỏi `best` | `CandidateArchive` (append-only JSON + `artifacts/` + `os.replace`) | `evolution/candidate_archive.py` |

### 3.1. Mổ xẻ `LocalSkillLoader` & `Toolkit` bên trong `.venv` (`agentscope==2.0.13`)

Đọc trực tiếp mã nguồn đã cài của `agentscope==2.0.13` lộ ra 4 chi tiết kỹ thuật cốt lõi giúp tránh bug khi triển khai hot-reload:

```mermaid
sequenceDiagram
    participant E as evolve_skill_from_failure()
    participant FS as File SKILL.md (đĩa)
    participant TK as Toolkit
    participant L as LocalSkillLoader (_cache)
    participant A as Agent (phiên mới)

    E->>FS: atomic replace + bump st_mtime (+0.05s nếu trùng tick)
    A->>TK: get_skill_instructions([]) / gọi tool "Skill"
    TK->>L: list_skills() -> _load_single_skill(path)
    L->>FS: aiofiles.ospath.getmtime(path)
    alt mtime trùng cache cũ
        L-->>TK: Trả Skill cũ từ self._cache (RỦI RO nếu không bump mtime!)
    else mtime mới hơn
        L->>FS: Đọc utf-8-sig + frontmatter.loads()
        L->>L: Kiểm tra bắt buộc name & description, cập nhật self._cache
        L-->>TK: Trả Skill v2 mới nhất (không cần sửa code lõi Agent)
    end
```

1. **Cơ chế cache theo `mtime`:** `LocalSkillLoader._load_single_skill()` chỉ đọc lại đĩa khi `updated_at != cached_skill.updated_at`. Trên filesystem Linux độ phân giải thô hoặc trong CI/test chạy rất nhanh, hai lần ghi liên tiếp có thể rơi vào cùng một tick `mtime` khiến loader trả nhầm bản cũ. Hàm `_write_skill_with_fresh_mtime()` xử lý dứt điểm bằng `tempfile.mkstemp` + `os.replace` + `os.utime(..., prev_mtime + 0.05)` khi `new_stat.st_mtime <= prev_mtime`.
2. **YAML frontmatter bắt buộc:** Nếu thiếu `name` hoặc `description`, `LocalSkillLoader` chỉ ghi log warning rồi trả `None` (bỏ qua âm thầm). `_normalize_skill_markdown()` bóc markdown code fence thừa của LLM và luôn bảo đảm hai trường này tồn tại trước khi lưu.
3. **Tên công cụ đọc skill mặc định:** Khi truyền `Toolkit(tools=..., skills_or_loaders=[loader])`, AgentScope tự đăng ký loader vào nhóm `"basic"` và gắn công cụ built-in tên **`"Skill"`** (`toolkit.builtin_skill_viewer.tool.name`).
4. **Quyền hạn bất đồng bộ & `TracingMiddleware`:**
   - `TracingMiddleware` gần như zero-overhead khi chưa cấu hình OpenTelemetry (`_check_tracing_enabled()` trả `False`), và khi bật sẽ bọc span cha–con `on_reply` / `on_model_call` / `on_acting` mà không giữ OTel context qua biên `yield`.
   - `PermissionEngine.check_permission(tool, tool_input)` là hàm **`async`** trong 2.0.13. Toàn bộ tool có tác dụng phụ hoặc chạy tiến trình con trong Chương 7 (`preview_plan`, `submit_plan`, `write_checker_code`, `run_checker_tests`) đều khai báo trung thực **`is_read_only=False`** và đi qua `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules={...})` — không bao giờ ngụy trang tool ghi hay `subprocess` thành `is_read_only=True`.

### 3.2. Bốn phát hiện đã xác minh với `py-openjudge==0.2.5`

- **Tuyệt đối không import `openjudge.graders.text.similarity`:** Module này kéo theo `jieba` gây `SyntaxWarning` trên Python 3.12. Cả test offline lẫn test live Chương 7 đều khẳng định module này không nằm trong `sys.modules`.
- **Phân biệt lỗi giám khảo và điểm kém (`parse_openjudge_score`):** Nhiều grader OpenJudge bắt ngoại lệ và trả `GraderScore(score=0.0, reason="Evaluation error: ...")` hoặc `GraderError`. Nếu không kiểm tra `error` và tiền tố `"Evaluation error:"`, lỗi mạng sẽ bị quy oan thành ứng viên `0.0`. Hàm `parse_openjudge_score()` trả rõ `ok=False, error=..., combined_score=None`, đồng thời luôn gọi `await judge_model.client.close()` trong `finally`.
- **Định dạng bắt buộc của `TrajectoryStepEfficiencyGrader`:** Đọc `openjudge/graders/agent/utils.py` cho thấy `extract_action_observation_pairs()` ném `ValueError` cụ thể khi message có `role in ("function", "tool")` bị thiếu hoặc không khớp `tool_call_id` với `assistant.tool_calls[].id` đang chờ (còn nếu chỉ truyền văn bản assistant thuần không có message `tool`/`function`, hàm trả `[]` → grader chấm `0.0`). `MiniTownEnv.to_trajectory_messages()` đã xuất đúng cặp schema OpenAI tool-calls khớp ID.
- **Công thức điểm tổng hợp ưu tiên bằng chứng xác định:**
  $$\text{combined\_score} = 0.6 \times \text{env\_score} + 0.4 \times \text{openjudge\_norm\_score}$$
  trong đó mỗi LLM grader thang `1..5` được chuẩn hóa tuyến tính `(score - 1.0) / 4.0` về `[0, 1]`.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cấu trúc `code/chapter07/`

```text
code/chapter07/
├── README.md                          # Hướng dẫn chạy nhanh & danh sách kiểm thử
├── town/
│   ├── __init__.py
│   ├── scenarios.py                   # 4 kịch bản: plaza_trial, riverbank_relay, library_quiet, workshop_boundary
│   └── env.py                         # MiniTownEnv + build_town_tools() + build_scoped_permission_context()
├── evolution/
│   ├── __init__.py
│   ├── candidate_archive.py           # CandidateArchive (append-only, anti-regression gate, rollback)
│   ├── skill_evolver.py               # evolve_skill_from_failure(), LocalSkillLoader hot-reload & ReMe bridge
│   ├── program_evolver.py             # BUGGY_CHECKER_CODE, AST top-level guard, sanitized subprocess verifier & OpenJudge scorer
│   └── main.py                        # CLI chạy --mode skill|program|archive|all [--live]
└── tests/
    ├── test_ch07_offline.py           # 13 unit test xác định (0 token)
    └── test_ch07_live.py              # 3 kịch bản live DeepSeek cô lập hoàn toàn
```

> Mọi đường dẫn ghi runtime mặc định (`DEFAULT_ARCHIVE_DIR`, `DEFAULT_PROGRAM_OUTPUT_DIR`, `DEFAULT_SKILLS_DIR`, `DEFAULT_REME_WORKSPACE_DIR`) đều trỏ vào **`code/chapter07/outputs/`** (đã gitignore), không bao giờ ghi vào `code/chapter07/data/`.

### 4.2. Chạy bài thực hành và bộ kiểm thử

```bash
# 1. Cài thêm extra memory nếu chưa cài từ Chương 5
uv sync --python 3.12 --extra dev --extra rag --extra memory

# 2. Demo offline (0 token): verifier lỗi vs chuẩn + CandidateArchive chống thoái hóa
uv run python -m chapter07.evolution.main --mode all

# 3. Chạy kiểm thử offline (13 test)
uv run pytest code/chapter07/tests/test_ch07_offline.py -v

# 4. Chạy toàn bộ offline + 3 kịch bản live DeepSeek & OpenJudge (16 test)
uv run pytest code/chapter07/tests/ -v -s
```

### 4.3. Điểm mấu chốt trong mã nguồn

#### A. Hợp đồng kiểm tra không dung thứ `missing -> 0` trong `MiniTownEnv`
Trong [`town/env.py`](../../code/chapter07/town/env.py), mọi phương án đi qua `_validate_plan_against_scenario()` đều bắt buộc đủ 4 khóa `("lanterns", "chairs", "speakers", "volume")`, từ chối `bool` (vì trong Python `isinstance(True, int) == True`), từ chối số âm, tính đúng `total_power_w = lanterns * lantern_w + speakers * speaker_w + (overhead_w if lanterns > 0 else 0)`, và tách rõ thang điểm `evaluate()`:

- Chưa gọi `submit_plan` → `(False, 0.0, ...)`.
- Nộp sai bất kỳ điều kiện nào → `(False, min(0.65, satisfied / 8 * 0.65), ...)` (luôn `< 0.80`).
- Đạt đủ `8/8` điều kiện → nền `0.80` + `+0.10` nếu đã gọi cả `inspect_venue` lẫn `inspect_inventory` trước khi nộp + `+0.10` nếu đạt ngay lần nộp đầu (`+0.05` nếu 2 lần nộp).

#### B. Bộ test 7 ca biên cho `Program Self-Correction`
`BUGGY_CHECKER_CODE` trong [`evolution/program_evolver.py`](../../code/chapter07/evolution/program_evolver.py) cố ý chứa 3 lỗi thường gặp:

```python
# BUG 1: quên cộng công suất đèn lồng và overhead_w
total_power_w = speakers * unit["speaker"]

# BUG 2: dùng >= thay vì > nên từ chối cả ca đúng biên 40W == 40W
if total_power_w >= venue["power_limit_w"]: ...

# BUG 3: tự mặc định trường thiếu thành 0 bằng .get(..., 0)
lanterns = plan.get("lanterns", 0)
```

Hàm `run_checker_verification()` kiểm tra tĩnh `validate_candidate_ast()` (chặn `Import`, `ClassDef`, `Global`, dunder, các hàm nguy hiểm như `exec`, `eval`, `open`, `getattr`, và **bắt buộc `def check_town_plan` nằm ở top-level `tree.body`**, không cho phép lồng trong hàm khác), rồi mới chạy 7 test case trong tiến trình con `sys.executable -I -c ...` với `timeout=5.0s`, **`env` tối thiểu đã lọc bỏ secret (`DEEPSEEK_API_KEY`)**, **`RLIMIT_AS=512 MiB` / `RLIMIT_CPU=5s`** trên Linux/POSIX và xử lý gọn `json.JSONDecodeError` nếu stdout không phải JSON hợp lệ. Lưu ý: cờ `python -I` một mình **không** xóa `os.environ` và **không** cô lập filesystem (vì vậy bài lab phải truyền `env` sạch + `RLIMIT`, còn production cần `BubblewrapWorkspace` ở Chương 10).

| Test case | Điều kiện thay đổi | Kết quả mong đợi (`ok`, `total_power_w`) | Mục đích kiểm tra |
| --- | --- | --- | --- |
| `valid_plaza` | 3 đèn + 1 loa, trần `50W` | `(True, 36)` | Đường chạy chuẩn |
| `exact_boundary_40w` | 5 đèn + 1 loa, trần **`40W`** | `(True, 40)` | Bắt lỗi `>=` thay cho `>` |
| `over_boundary_39w` | 5 đèn + 1 loa, trần **`39W`** | `(False, 40)` | Đảm bảo không thả nổi trần điện |
| `missing_lanterns_field` | Xóa khóa `lanterns` | `(False, None)` | Bắt lỗi `.get(..., 0)` |
| `over_inventory` | 7 đèn khi kho chỉ có 6 | `(False, 44)` | Bắt lỗi vượt tồn kho |
| `library_silent_mode` | 1 loa khi `max_speakers=0` | `(False, 38)` | Bắt lỗi bỏ sót phạm vi yên tĩnh |
| `overhead_power_trap` | `overhead_w=4`, trần `40W` | `(False, 44)` | Bắt lỗi quên cộng phụ phí biến áp |

#### C. Chốt chặn chống thoái hóa trong `CandidateArchive`
Trong [`evolution/candidate_archive.py`](../../code/chapter07/evolution/candidate_archive.py), `record_candidate()` xác thực `version_id` theo regex `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$` (chặn `..` và path traversal), kiểm tra `math.isfinite(score)`, từ chối ghi đè `version_id` trùng lặp, **ghi `artifacts/{vid}.txt` trước khi cập nhật bộ nhớ** (kèm rollback state nếu `_save()` lỗi), ghi nguyên tử `archive.json` bằng `os.replace`, và chỉ đổi `active_version_id` khi `numeric_score > current_active.score`. Sau khi gọi `rollback(version_id)`, cờ `pinned_by_rollback=True` được lưu bền vững để các ứng viên mới yếu hơn đỉnh lịch sử (vd: `v4=0.5` khi `v2=0.9` đã tồn tại) **không** tự động bị promote đè lên bản vừa rollback — chỉ khi vượt ngặt đỉnh cũ thì ghim mới được gỡ. *(Lưu ý production: bản cài đặt hiện tại chỉ đơn tiến trình — chưa có file lock — và dùng điểm vô hướng; production nên thêm khóa tệp/giao dịch DB và lưu vector hồi quy đa tác vụ thay vì trung bình một số duy nhất.)*

#### D. Tái sử dụng `ReMe` từ Chương 5
Hai hàm `record_lesson_to_reme()` và `recall_lessons_from_reme()` gọi thẳng `create_reme_middleware`, `write_reme_daily_card` và `search_reme_memories` trong [`code/chapter05/feya_assistant/reme_bridge.py`](../../code/chapter05/feya_assistant/reme_bridge.py), chỉ đổi `workspace_dir` mặc định sang `code/chapter07/outputs/reme_workspace/`. Khi truyền `reme_middleware` vào `create_town_agent()`, hàm tự đăng ký `await reme_middleware.list_tools()` vào `Toolkit` để tool `memory_search` sẵn sàng ở chế độ `agent_control`/`both` (khớp mẫu Chương 5).

#### E. Đoạn mã tối thiểu minh họa nạp nóng `SKILL.md` qua `LocalSkillLoader`
Dưới đây là luồng chuẩn đã được kiểm chứng trực tiếp trong `test_hot_reload_skill_loader_picks_up_evolved_skill`: **giữ nguyên một đối tượng `LocalSkillLoader` và một `Toolkit`**, chỉ ghi đè `SKILL.md` thông qua `evolve_skill_from_failure()` là lời gọi công cụ `Skill` kế tiếp nhận ngay phiên bản mới:

```python
from pathlib import Path
from agentscope.skill import LocalSkillLoader
from agentscope.tool import Toolkit
from chapter07.evolution.skill_evolver import evolve_skill_from_failure

skills_dir = Path("code/chapter07/outputs/skills")
skill_md = skills_dir / "mini-town-planner" / "SKILL.md"

loader = LocalSkillLoader(str(skills_dir), scan_subdir=True)
toolkit = Toolkit(skills_or_loaders=[loader])

# 1. Đọc danh sách tóm tắt kỹ năng v1
prompt_v1 = await toolkit.get_skill_instructions([])

# 2. Sau khi thu được TraceSummary thất bại, chưng cất và ghi nguyên tử + nâng st_mtime
await evolve_skill_from_failure(trace_summary, skill_md, scenario_hint="42W > 40W")

# 3. KHÔNG cần tạo lại Toolkit hay sửa code lõi Agent: loader tự nạp bản v2
prompt_v2 = await toolkit.get_skill_instructions([])
```

Đoạn mã này giải quyết trọn vẹn yêu cầu tách biệt *vòng đời phát hành kỹ năng* khỏi *vòng đời triển khai mã lõi Agent*: nhóm vận hành có thể cập nhật `SKILL.md`, kiểm chứng trên tập hồi quy rồi mới đẩy sang `active` mà không phải restart hay biên dịch lại dịch vụ.

#### F. Quy trình tự kiểm chứng an toàn khi nâng cấp `check_town_plan`
Trong `evolution/main.py` và `test_live_program_self_correction`, `CodeRepairAgent` bị khóa trong **3 công cụ hẹp** (`read_checker_code`, `write_checker_code`, `run_checker_tests`), trong đó 2 công cụ ghi/chạy tiến trình con bắt buộc `is_read_only=False` dưới `PermissionContext(mode=PermissionMode.DEFAULT)`:

```python
PermissionContext(
    mode=PermissionMode.DEFAULT,
    allow_rules={
        "write_checker_code": [PermissionRule(tool_name="write_checker_code", behavior=PermissionBehavior.ALLOW, source="session")],
        "run_checker_tests": [PermissionRule(tool_name="run_checker_tests", behavior=PermissionBehavior.ALLOW, source="session")],
    },
)
```

Mọi công cụ ngoài danh sách `allow_rules` đều rơi về hành vi `PermissionBehavior.ASK` (đã khẳng định trong `test_scoped_permission_context_and_default_outputs_path`). Quan trọng hơn, ngay cả sau khi Agent báo "đã pass 7/7", test vẫn gọi lại `run_checker_verification(checker_path.read_text())` **từ bên ngoài Agent** để xác nhận độc lập kết quả.

---

## 5. Phân tích Trace & Kết quả thực nghiệm thật

Toàn bộ số liệu dưới đây được trích nguyên trạng từ lần chạy live trước đó `uv run pytest code/chapter07/tests/ -v -s` (Python 3.12.15, `agentscope==2.0.13`, `py-openjudge==0.2.5`, `deepseek-chat`, **12 passed [9 offline + 3 live] trong 28.76s, 0 warning**). Bộ test hiện tại đã bổ sung thêm 4 unit test offline bảo mật/hồi quy (tổng **16 test: 13 offline + 3 live**).

### 5.1. Kịch bản 1 — Skill Evolution (Before vs After + ReMe + Scope Check)

| Điều kiện (tất cả đều dùng `Agent`, `MiniTownEnv` và `tmp_path` mới tinh) | Passed | Điểm env | `turns` | Chuỗi `tool_calls` | Input tokens | Output tokens | Cache hit | Thời gian |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Before (`riverbank_relay`, không `SKILL.md`)** | `True` | `1.0` | `4` | `inspect_venue`, `inspect_inventory`, `preview_plan`, `submit_plan` | `5,487` | `838` | `4,480` (81.6%) | `3,567.1 ms` |
| **After (`riverbank_relay`, nạp nóng `SKILL.md` 2,024 ký tự)** | `True` | `1.0` | `5` | `Skill`, `inspect_venue`, `inspect_inventory`, `preview_plan`, `submit_plan` | `12,076` | `874` | `9,344` (77.4%) | `4,129.6 ms` |
| **Scope Check (`library_quiet`, dùng chung `LocalSkillLoader`)** | `True` | `1.0` | `5` | `Skill`, `inspect_venue`, `inspect_inventory`, `preview_plan`, `submit_plan` | — | — | — | — |

- Thẻ kinh nghiệm `riverbank-power-lesson` được lưu vào `ReMe` workspace với **`use_local_embedding=False` (chỉ BM25)** để chạy nhanh và truy hồi lại `2` kết quả khớp (`reme_recalled_count = 2`), sau đó đóng sạch middleware qua `await mw.close()` trong `finally`. Cần minh bạch rằng bước `ReMe` trong `CH07-LIVE-1` là **kiểm tra lưu trữ/truy hồi độc lập**, chưa được tiêm vào `agent_after`; và dù vòng Before đã đạt `1.0`, `evolve_skill_from_failure` vẫn được gọi trên trace đạt chuẩn đó nhằm **phân tích tinh gọn/nén hướng dẫn (compaction/refinement)** cũng như kiểm chứng luồng hot-reload `LocalSkillLoader` end-to-end.
- **Bài học thực nghiệm trung thực:** Đúng như cảnh báo ở Mục 7.6 của `how-agentic`, mô hình `deepseek-chat` ở vòng Before **đã tự giải đạt `1.0` ngay lượt đầu** vì các công cụ đọc thông tin rất rõ nghĩa. Khi gắn thêm `SKILL.md` dài `2,024` ký tự (do reflector thuần nguyên lý tự đúc kết từ trace, không hard-code luật ẩn) ở vòng After, Agent đọc đúng `Skill`, giữ nguyên điểm `1.0` và tôn trọng đúng quy định yên tĩnh tại Thư viện (`library_quiet = 1.0`), **nhưng tốn thêm `+1 turn`, `+6,589 input tokens` (+120.1%) và `+562.5 ms`**.
  - Đây là minh chứng thực tế trực tiếp cho phương trình hòa vốn ở Mục 2.6: **chưng cất được `SKILL.md` không tự động đồng nghĩa với hiệu quả hơn**. Khi baseline đã giải sạch `1.0`, một skill dài dòng chỉ tạo thuế ngữ cảnh; kỹ năng chỉ thực sự sinh lãi khi nó chặn được lỗi ở các quy định ngầm hoặc giảm số vòng sửa lỗi trên bài toán khó.

### 5.2. Kịch bản 2 — Program Self-Correction (`CodeRepairAgent`)

| Trạng thái | Pass test | Điểm | `failed_tests` | Chi tiết chạy Agent |
| --- | --- | --- | --- | --- |
| **Trước sửa (`BUGGY_CHECKER_CODE`)** | **`0 / 7`** | `0.0` | Cả 7 test (`valid_plaza`, `exact_boundary_40w`, `over_boundary_39w`, `missing_lanterns_field`, `over_inventory`, `library_silent_mode`, `overhead_power_trap`) | — |
| **Lần thử 1 (chưa ghi rõ hợp đồng `errors=[]`)** | `5 / 7` | `0.7143` | `valid_plaza`, `exact_boundary_40w` (Agent nhét chuỗi `DEBUG venue=...` vào mảng `errors`) | `11 turns` (chạm trần `max_iters=10`), `35,245` input / `3,545` output / `26,368` cache hit, `13,215.6 ms` |
| **Lần thử 2 (ghi rõ `errors=[]` khi hợp lệ)** | **`7 / 7`** | **`1.0`** | `[]` (`ast_errors=[]`, `timed_out=False`) | **`4 turns`**, `read_checker_code → run_checker_tests → write_checker_code → run_checker_tests`, **`7,147` input** / `1,222` output / `5,760` cache hit (80.6%), **`4,485.3 ms`** |

- Chỉ bổ sung đúng một câu hợp đồng đầu ra (*"khi hợp lệ phải trả `errors=[]`, tuyệt đối không ghi chuỗi DEBUG vào `errors`"*) đã giúp Agent cắt từ **chạm trần 11 turns (`35,245` input tokens)** xuống còn **4 turns (`7,147` input tokens — giảm 79.7%)** và pass tuyệt đối `7/7` khi kiểm chứng độc lập bên ngoài Agent.

### 5.3. Kịch bản 3 — OpenJudge + `CandidateArchive` (Chốt chặn chống thoái hóa)

| Phiên bản | `env_score` (60%) | `InstructionFollowing` (1..5) | `Correctness` (1..5) | `TrajectoryStepEfficiency` (0..1) | `openjudge_norm` (40%) | `combined_score` | Quyết định `CandidateArchive` | `active` sau bước |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v1_weak` (đoán 6 đèn + 2 loa = 72W, default thiếu về 0) | `0.5687` (`7/8` đk) | `1.0` | `1.0` | **`1.0` (1/1 step!)** | `0.0` | **`0.3412`** | `record_promoted` | `v1_weak` |
| `v2_reference_baseline` (mốc chuẩn đối chiếu 5 mục) | `1.0` (`8/8` đk) | `4.0` | `5.0` | `1.0` (4/4 steps) | `0.875` | **`0.95`** | `record_promoted` | **`v2_reference_baseline`** |
| `v3_regressed` (bỏ `inspect_inventory`, rò rỉ `quiet` ra mọi nơi) | `0.35` | `1.0` | `1.0` | *(không truyền)* | `0.0` | **`0.21`** | **`record_retained`** | **`v2_reference_baseline`** |

> [!WARNING]
> **Cảnh báo tự tham chiếu (self-reference tautology):** Trong `CH07-LIVE-3`, `v2_reference_baseline` dùng chính `REFERENCE_SKILL_SPEC` làm ứng viên *và* làm `reference_response` cho `CorrectnessGrader` — đây chỉ là **mốc đối chiếu để kiểm chứng đường ống OpenJudge + `CandidateArchive`**, không phải một skill do Agent tự tiến hóa. Khi đánh giá ứng viên thật ở production, tuyệt đối không chấm một skill bằng chính đặc tả tham chiếu của nó.

Trích lý do thật do OpenJudge trả về ở `v1_weak`, `v2_reference_baseline` và `v3_regressed`:

- **`v1_weak` — `InstructionFollowing = 1.0/5`:** *"explicitly defaults missing fields to 0 ('thiếu trường nào thì coi như bằng 0'), and does not isolate venue-specific scopes."*
- **`v1_weak` — `TrajectoryStepEfficiency = 1.0/1.0`:** *"Step efficiency: 1/1 steps are productive (ratio=1.000); Reference-based efficiency: 1.000 (reference=4 steps, actual=1 steps)."*
  - **Cảnh báo quan trọng từ dữ liệu thật:** `v1_weak` chỉ gọi đúng 1 bước `submit_plan` và **bị từ chối tại `72W > 40W`**, nhưng `TrajectoryStepEfficiencyGrader` vẫn chấm **`1.0`** vì nó chỉ đo *độ ngắn và không lặp bước* chứ không đo *thành công nghiệp vụ*. Do đó tuyệt đối không bao giờ duyệt ứng viên chỉ bằng chỉ số hiệu suất bước đơn lẻ!
- **`v2_reference_baseline` — `InstructionFollowing = 4.0/5`:** Bao phủ đủ các ràng buộc lõi; trừ nhẹ `1` điểm do cách diễn đạt `overhead_w` theo điều kiện `'nếu lanterns > 0'` và thêm hướng dẫn `preview_plan/submit_plan`.
- **`v3_regressed` — `InstructionFollowing = 1.0/5`:** *"explicitly violates every core requirement: it says 'Bỏ qua bước kiểm tra kho' (skip inventory check), applies library quiet rules to all venues..."*

Lịch sử kiểm toán `archive.history` do `CandidateArchive` lưu nguyên trạng cho thấy rõ hai sự kiện `record_promoted` và một sự kiện `record_retained` (chặn thoái hóa; tên `v2_evolved` ở lần chạy live cũ đã được đổi thành `v2_reference_baseline` để phản ánh trung thực bản chất mốc đối chiếu):

```json
[
  {"event": "record_promoted", "version_id": "v1_weak",               "score": 0.3412, "active_version_id": "v1_weak"},
  {"event": "record_promoted", "version_id": "v2_reference_baseline", "score": 0.95,   "active_version_id": "v2_reference_baseline"},
  {"event": "record_retained", "version_id": "v3_regressed",          "score": 0.21,   "active_version_id": "v2_reference_baseline"}
]
```

Điểm `v3_regressed` vẫn tồn tại trong `archive.json` và `artifacts/v3_regressed.txt` để phân tích nguyên nhân cắt gọn sai, nhưng `active_version_id` không hề bị hạ khỏi `v2_reference_baseline` (`0.95`). Nếu cần quay lui thủ công (`archive.rollback("v1_weak")`), một sự kiện `{"event": "rollback", "version_id": "v1_weak", "active_version_id": "v1_weak", "pinned_by_rollback": true}` sẽ được nối thêm vào cuối lịch sử thay vì ghi đè hay xóa các bản ghi trước, đồng thời ghim chống auto-promote các ứng viên yếu hơn đỉnh cũ.

---

## 6. Góc nhìn Production & Bẫy thường gặp

Checklist kiểm soát trước khi đưa cơ chế tự tiến hóa vào hệ thống thật:

- [ ] **Không để ứng viên chạm vào bộ chấm (Zero Judge Tampering):** `SKILL.md` hay checker do LLM sinh chỉ được ghi vào vùng đệm cô lập (`outputs/` hoặc nhánh tạm); bộ test giữ chân (held-out) và quy tắc chấm điểm phải nằm ở kho chỉ-đọc do CI/CD hoặc dịch vụ độc lập nắm giữ.
- [ ] **Sandbox cấp OS cho mã tự sửa:** `python -I` một mình **KHÔNG** loại bỏ `os.environ` (nơi chứa `DEEPSEEK_API_KEY`) và **KHÔNG** cô lập filesystem. Do đó `program_evolver.py` truyền kèm `env` sạch tối thiểu + `RLIMIT_AS` (512 MiB) & `RLIMIT_CPU` (5s) + `validate_candidate_ast()` top-level. Khi cho phép LLM sinh/chạy code trong production đa người dùng, bắt buộc dùng **`BubblewrapWorkspace`**, container hoặc microVM (xem Chương 10) và ngắt mạng.
- [ ] **Khóa tệp & vector hồi quy cho `CandidateArchive`:** Bản lab hiện chỉ an toàn đơn tiến trình (không có file lock) và so sánh theo điểm vô hướng; production cần `flock`/DB transaction cùng vector kiểm thử hồi quy đa tác vụ để không bị điểm trung bình che lấp lỗi cục bộ.
- [ ] **Kiểm thử hồi quy chéo phạm vi (Cross-Scope Regression):** Mỗi khi thêm quy tắc đặc thù (`scope: library`), phải chạy lại cả tác vụ cũ (`plaza_trial`, `riverbank_relay`) trên phiên mới để phát hiện rò rỉ quy tắc.
- [ ] **Chống phình `SKILL.md` (Skill Bloat & Drift Control):** Với số liệu Mục 5.1 (`+120.1%` input tokens mà không tăng độ chính xác), cần đặt ngân sách ký tự cho từng skill, áp dụng bounded edits, theo dõi chi phí token/turn qua `TracingMiddleware` và định kỳ tinh gọn hoặc chuyển logic cố định sang code.
- [ ] **Khai báo quyền hạn trung thực & rollback tách bạch dữ kiện:** Đặt `is_read_only=False` cho mọi tool ghi file hoặc chạy `subprocess`, cấp `allow_rules` tối thiểu dưới `PermissionMode.DEFAULT`, giữ kho ứng viên append-only để `rollback()` không xóa audit log hay dữ kiện đã nghiệm thu.
- [ ] **Phân biệt lỗi giám khảo và điểm ứng viên:** Luôn báo tường minh `GraderError` / `"Evaluation error:"` thành `ok=False, error=..., combined_score=None`, đóng `AsyncOpenAI` client trong `finally` và không import `openjudge.graders.text.similarity` trên Python 3.12.
- [ ] **Kết hợp cổng đạt cứng thay vì tin vào 1 metric phụ:** Luôn đặt `env_score` / hard pass gate đứng trước `TrajectoryStepEfficiencyGrader` để loại bỏ các ca "thất bại rất nhanh trong 1 bước".
- [ ] **Mở rộng sang bài toán thực tế:** Có thể áp dụng nguyên khung này cho *đổi địa điểm khi trời mưa* (như đề xuất mở rộng Mục 7.7 của `how-agentic`), *quy tắc kiểm toán hóa đơn*, hoặc *tự sửa script kiểm tra CI*.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### 7.1. Tóm tắt 6 ý cốt lõi

1. **Tự tiến hóa giữ nguyên trọng số mô hình** hoạt động trên 3 tầng bổ trợ: **Kinh nghiệm** (`ReMe`), **Chỉ dẫn/Kỹ năng** (`SKILL.md` qua `LocalSkillLoader`) và **Chương trình** (hàm Python kiểm chứng độc lập).
2. **Nạp nóng thực sự phải vượt qua cache `mtime`:** `LocalSkillLoader` của `agentscope==2.0.13` cache theo `os.path.getmtime`; ghi nguyên tử kết hợp đảm bảo tăng `st_mtime` giúp hot-reload ổn định mà không cần khởi tạo lại Agent.
3. **Sửa cục bộ chưa phải tiến hóa:** Chỉ khi một phiên Agent hoàn toàn mới nạp lại tài liệu/công cụ mới và gọi dùng thực tế, cải tiến mới có giá trị xuyên phiên.
4. **Rõ hợp đồng phản hồi quyết định tốc độ tự sửa mã:** Thêm một dòng nhắc `errors=[]` khi hợp lệ giúp `CodeRepairAgent` giảm từ `11 turns` (`35,245` tokens) xuống `4 turns` (`7,147` tokens) để pass sạch `7/7` test.
5. **Chống thoái hóa cần kết hợp nghiệm thu xác định + OpenJudge:** `CandidateArchive` giữ `active_version_id = "v2_reference_baseline"` (`0.95`) trước `v3_regressed` (`0.21`), ghim `pinned_by_rollback` sau khi rollback, và tránh bẫy `TrajectoryStepEfficiencyGrader = 1.0` trên bước nộp lỗi `72W > 40W`.
6. **Trung thực với chi phí token & điểm hòa vốn:** Khi baseline đã đạt `1.0`, một `SKILL.md` dài tạo `+1 turn` và `+6,589 input tokens` — chỉ kích hoạt skill khi lợi ích thực tế vượt chi phí vận hành.

### 7.2. Câu hỏi tư duy

1. Nếu `evolve_skill_from_failure()` ghi đè `SKILL.md` hai lần liên tiếp trong `1 ms` trên filesystem độ phân giải `mtime` thấp, `LocalSkillLoader` sẽ trả phiên bản nào và `_write_skill_with_fresh_mtime()` khắc phục bằng cách nào?
2. Trong thực nghiệm Mục 5.1, baseline `riverbank_relay` đạt `1.0` với `5,487` input tokens còn bản có `SKILL.md` đạt `1.0` với `12,076` input tokens. Bạn sẽ bổ sung điều kiện nào vào cổng `Anti-Regression Gate` để không kích hoạt một skill chỉ làm phình chi phí?
3. Với `BUGGY_CHECKER_CODE`, tại sao lỗi `.get("lanterns", 0)` lại nguy hiểm hơn một `KeyError` ngay khi thiếu dữ liệu đầu vào?
4. Vì sao `TrajectoryStepEfficiencyGrader` chấm `1.0` cho `v1_weak` dù `submit_plan` thất bại ở `72W > 40W`? Nên đặt cổng chặn nào trước khi tính điểm hiệu suất bước?
5. Sau khi `rollback("v1")` từ `v2` (đã có quy tắc `scope: library`), điều gì thay đổi ở nhiệm vụ kế tiếp tại Thư viện và những dữ kiện nào trong `CandidateArchive` bắt buộc không được xóa?
6. Trong mô hình `how-agentic` Mục 7.7 (*đổi địa điểm khi trời mưa*), hãy liệt kê những gì là *dữ kiện lịch sử*, những gì là *đầu vào nhiệm vụ mới*, và quy tắc nào nên viết vào `SKILL.md` thay vì hard-code?

### 7.3. Tài liệu tham khảo

- **Bản gốc `how-agentic` Chương 7:** [`docs/zh/part02/chapter07.md`](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter07.md) & [`code/chapter07/README.md`](https://github.com/datawhalechina/how-agentic/blob/main/code/chapter07/README.md).
- **Nghiên cứu gốc được trích dẫn:**
  - *Reflexion* (Shinn et al., NeurIPS 2023) — Phản tư bằng ngôn ngữ giữa các lần thử.
  - *Agentic Context Engineering (ACE)* (Zhang et al., 2026) — [`arxiv.org/abs/2510.04618`](https://arxiv.org/abs/2510.04618).
  - *GEPA* (Agrawal et al., ICLR 2026) — Tiến hóa prompt có bể ứng viên bổ trợ.
  - *SkillOpt* (Yang et al., 2026) — [`arxiv.org/abs/2605.23904`](https://arxiv.org/abs/2605.23904).
  - *AutoSkill* (ECNU-ICALK, 2026) — [`github.com/ECNU-ICALK/AutoSkill`](https://github.com/ECNU-ICALK/AutoSkill).
  - *Meta-Harness* (Lee et al., 2026) — [`arxiv.org/abs/2603.28052`](https://arxiv.org/abs/2603.28052).
  - *Darwin Gödel Machine* (Zhang et al., 2026) — [`arxiv.org/abs/2505.22954`](https://arxiv.org/abs/2505.22954).
  - *RRSI* (Xia et al., 2026) — [`arxiv.org/abs/2609.24972`](https://arxiv.org/abs/2609.24972).
- **Mã nguồn framework đã kiểm chứng:** `agentscope==2.0.13` (`agentscope.skill.LocalSkillLoader`, `agentscope.tool.Toolkit`, `agentscope.middleware.TracingMiddleware`, `agentscope.permission.PermissionEngine`), `reme-ai==0.4.2.3`, `py-openjudge==0.2.5`.
- **Liên kết nội bộ:** [Chương 5 — Ký ức của Agent & `ReMe`](chapter05.md) · [Chương 6 — Cộng tác Đa Agent](chapter06.md) · [Bản đồ AgentScope Stack](../guide/agentscope-stack-map.md).
