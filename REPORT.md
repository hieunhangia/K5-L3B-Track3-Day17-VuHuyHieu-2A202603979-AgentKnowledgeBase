# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Vũ Huy Hiệu · **MSSV:** 2A202603979 · **Provider / model:** `LLM_PROVIDER=gemini`, `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite`

## 0. Đọc repo (mục 0.1)

1. **Công bằng benchmark & cộng token đa luồng (`kb/llm.py`):** Mọi hệ thống đều gọi chung `llm.chat()`, dùng cùng `MODEL_STRONG` và `ANSWER_SYSTEM` (`kb/flat_rag.py`) với `max_tokens=500`, chỉ khác nhau ở phần `context` đầu vào. Token/chi phí/thời gian được lưu theo từng thread qua `_local = threading.local()`; trong `imap()`/`pmap()`, mỗi worker gọi `reset_usage()` rồi cộng dồn kết quả vào counter của thread cha qua `_merge(parent, child)` dưới khóa `_lock`.
2. **Metadata trang (`kb/crawl.py`):** Mỗi trang trong `data/raw/*.md` có `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (cộng thêm `slug`, `markdown` khi `read_page()`). `prev/next` và `links` dùng để tạo cạnh `NEXT`/`LINKS_TO` ở Part 5 và cho tool `follow_links` ở Part 3; `symbols` dùng để tạo cạnh `MENTIONS` và `MEMBER_OF` ở Part 5.
3. **Các loại câu hỏi (`data/questions.json`):** 25 câu chia thành 6 nhóm: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `conflict` (1), `unanswerable` (2). Dự đoán ban đầu: `flat` RAG dễ thua ở `multi_hop`, `cross_component`, `conflict` (do cần nối thông tin hoặc phát hiện mâu thuẫn giữa nhiều trang) và `aggregation` (do chỉ lấy top-k chunk rời rạc).

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng** | **110** |

- **Trang ngắn nhất / dài nhất:** `examples-teammessages` (105 ký tự) / `graph-nexus-timeline-js-api` (41.246 ký tự).
- **Số cặp gần trùng** (Jaccard shingle 5 từ ≥ 0.5, khác section): **16 cặp** (`graph-nexus-timeline-react-*` ↔ `graph-nexus-timeline-js-*`).
- **Top symbol:** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options` / `Chart.merge` / `Chart.setProperties` / `Graph.neighbours` / `Chart.expand` (6).
- **Nhận xét:** Corpus có 16 cặp gần trùng giữa Timeline JS và React khiến top-k chunk dễ bị lặp nội dung; thông tin một tính năng thường rải qua nhiều trang (vd. `combos`, `map mode`, `upgrading`); có trang API rất dài (41K ký tự) và tồn tại mâu thuẫn trực tiếp giữa các trang (như phụ thuộc thư viện của PDF export).

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page(s) | `fixed` top-6 recall | `heading` top-6 recall |
|---|---|---:|---:|
| `q01` (`single_hop`) | `graph-nexus-integrations-webgl` | 1.00 | 1.00 |
| `q04` (`single_hop`) | `basics-combos`, `basics-layout-basics` | 1.00 | 1.00 |
| `q09` (`cross_component`) | `basics-map-mode`, `basics-combos` | 0.50 | 0.50 |
| `q10` (`cross_component`) | `features-3d-view`, `basics-map-mode` | 0.50 | 0.50 |
| `q11` (`conflict`) | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | 0.67 | 1.00 |
| `q18` (`multi_hop`) | `about-deprecation-process`, `installing-upgrading` | 0.50 | 0.50 |
| `q23` (`multi_hop`) | `about-performance`, `basics-combos`, `basics-layout-basics` | 1.00 | 1.00 |
| **Trung bình 23 câu có gold** | — | **0.920** | **0.935** |

- **Vai trò breadcrumb & tokenizer:** Breadcrumb (`Title > H2 > H3`) giữ lại tên tính năng và mục cha cho các đoạn ngắn đứng riêng lẻ (như `PDF Export > Dependencies`), giúp `heading` đưa đủ cả 3 trang ở `q11` vào top-6 (1.00 vs 0.67). Tokenizer tách `dotted.names` và `camelCase` (`GraphNexus.webGLSupport` → `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp câu hỏi ngôn ngữ tự nhiên ("WebGL support") khớp chính xác các symbol API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng bước 1) | 1 | `answer(...)` | `sufficient=True` |
| `q07` (mở trang, 2 bước) | 2 | `open_page(graph-nexus-features-graph-centrality)[+1]` → `answer` | `sufficient=True` |
| `q24` (unanswerable) | 3 | `search(commercial license...)[+3]` → `search(license contact sales...)[+3]` → `answer` | `sufficient=False` (chủ động dừng) |
| `q25` (unanswerable) | 4 | `search(Svelte integration)[+4]` → `search(Svelte)[+4]` → `search(Svelte support)[+4]` → `search(framework support Svelte)[+1]` | Chạm `max_steps=4`, `sufficient=False` |

*(Ghi chú: với `MODEL_FAST=gemini-3.1-flash-lite`, không có câu nào trong 25 câu chọn `follow_links`; khi thiếu thông tin như `q07`, controller chọn `open_page` để đọc toàn trang và nhờ đó nâng điểm `q07` từ 0.5 lên 1.0.)*

- **Chi phí so với `flat`:** `agentic` gọi trung bình **2.3 lần/câu** (vs 1.0 của `flat`), tiêu tốn **2.166 / 134** token vào/ra (vs 1.050 / 66), nhưng **chi phí/câu lại thấp hơn nhẹ (\$0.0025 vs \$0.0028)** vì bước `tool_search` ban đầu dùng `k=4` (nhỏ hơn `k=6` của `flat`) cho generator `MODEL_STRONG`, còn các bước `judge()` dùng `MODEL_FAST` rẻ hơn 20 lần.

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được trong `data/wiki/_lint.md` (trích nguyên văn):**
  - `- **dependencies-security**: CONFLICT: Graph Nexus PDF export requires no external dependencies [graph-nexus-features-pdf-export] vs Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit [graph-nexus-about-security].`
  - `- **export**: CONFLICT: Graph Nexus PDF export requires no external dependencies [graph-nexus-features-pdf-export] vs PDF export requires PDFKit [graph-nexus-integrations-third-party-libraries].`
- **Kiểm tra trên trang gốc:** Xác nhận mâu thuẫn có thật — `graph-nexus-features-pdf-export.md` (mục `## Dependencies`) viết *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*, trái ngược với `graph-nexus-about-security.md` (*"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*) và `graph-nexus-integrations-third-party-libraries.md` (*"PDF export uses PDFKit and can also use SVG-to-PDFKit."*).
- **Chi phí index wiki (`out/index_costs.json`):** **132** lời gọi, **187.028** token vào / **47.981** token ra (**995.0s**, **\$0.4013**).

## 5. Knowledge graph

Tổng **669 node** và **2.485 cạnh** (`deterministic`: **1.242**, `llm`: **373**, `derived`: **870**):

| Loại node | Số lượng | Quan hệ (lớp) | Số lượng |
|---|---:|---|---:|
| `Symbol` / `Object` | 266 / 11 | `MENTIONS` / `MEMBER_OF` (`deterministic`) | 434 / 256 |
| `Page` / `Section` | 110 / 11 | `LINKS_TO` / `IN_SECTION` / `NEXT` (`deterministic`) | 347 / 110 / 95 |
| `Option` / `Feature` / `Value` | 86 / 55 / 38 | `MENTIONED_IN` / `RELATED` (`derived`) | 514 / 356 |
| `Method` / `Library` / `Component` | 28 / 26 / 18 | `CONFIGURED_BY` / `PART_OF` / `REQUIRES` (`llm`) | 117 / 103 / 76 |
| `Event` / `Mode` | 10 / 10 | `DEFAULT_IS` / `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `REPLACED_BY` / `IGNORES` (`llm`) | 46 / 10 / 10 / 6 / 5 |

- **Tỉ lệ triple bị loại (trên 374 raw triples):** sai ontology **0.0%** (0/374), sai evidence **0.3%** (1/374 — `getInRangeItems -[DEFAULT_IS]-> true` từ `timeline-js-api` bị loại vì chuỗi `"focus booleandefault: true"` chỉ khớp 2/3 từ < 70%).
- **3 triple hữu ích nhất:** `map mode -[INCOMPATIBLE_WITH]-> view3d` `[graph-nexus-features-3d-view]`; `map mode -[REQUIRES]-> Leaflet.js` `[graph-nexus-basics-map-mode]`; `PDF chart export -[REQUIRES]-> PDFKit` `[graph-nexus-about-security]`.
- **1 triple sai lọt qua bộ lọc:** `map mode -[REQUIRES]-> Nexus` `[graph-nexus-installing-using-graph-nexus-with-rollup]` từ câu *"Nexus also includes extra dependencies for map mode and PDF export."* — lọt lưới vì `evidence_ok()` chỉ kiểm tra câu trích dẫn có tồn tại nguyên văn trên trang chứ không kiểm tra đúng chiều/nghĩa của quan hệ.

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF):** Subgraph (171 node, 386 cạnh) chạm tới 60 trang, nhưng `textualize` chọn top-6 trang là `graph-nexus`, `graph-nexus-features-pdf-export`, `graph-nexus-integrations-vue-reference`, `graph-nexus-api`, `graph-nexus-about-performance`, `graph-nexus-integrations-third-party-libraries`. Trang `about-security` không lọt top-6, còn từ `pdf-export` hàm chỉ đính kèm 1 chunk khớp BM25 cao nhất là `Introduction` (bỏ sót mục `Dependencies`), nên `graph` chỉ trả lời một phía (0.5). `flat` top-6 có cả `third-party-libraries`, `about-security` và `pdf-export` nhưng vẫn thiên về một phía (0.5).
- **Bỏ hub cut-off (`HUB_DEGREE=40` → ∞):** Subgraph `q11` phình từ **171 node / 386 cạnh (60 trang)** lên **249 node / 640 cạnh (89/110 trang)** khi đi xuyên qua các hub như `page:graph-nexus-api-signatures` (bậc 176), `page:graph-nexus-basics-combos` (108), `page:graph-nexus-basics-map-mode` (103), kéo thêm gần 30 trang nhiễu vào tập ứng viên dù top-6 trang sau ranking không đổi.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 22% | 0% | 5.85 | 1.0 | 40 / 72 | 0.0008 | 0 |
| flat | 96% | 93% | 5.37 | 1.0 | 1050 / 66 | 0.0028 | 0 |
| agentic | 98% | 92% | 11.46 | 2.3 | 2166 / 134 | 0.0025 | 0 |
| wiki | 74% | 98% | 5.74 | 1.0 | 2303 / 51 | 0.0051 | 0 |
| graph | 78% | 82% | 7.47 | 1.0 | 2612 / 48 | 0.0057 | 0 |
| hybrid | 90% | 98% | 7.34 | 1.0 | 2781 / 57 | 0.0061 | 0 |

*(Giá trong `.env`: `strong 2/10`, `fast 0.1/0.5` USD/1M tokens. Chi phí index một lần: `wiki` \$0.4013, `graph` \$0.5352. Theo loại câu — `aggregation (2)`: `agentic` 100%, `flat`/`wiki` 75%, `graph`/`hybrid` 50%; `conflict (1)`: `wiki` 100%, còn lại 50%; `cross_component (3)`: `flat`/`agentic`/`hybrid` 100%, `graph` 67%, `wiki` 33%; `multi_hop (4)`: `flat`/`agentic`/`hybrid` 100%, `wiki` 88%, `graph` 75%; `single_hop (13)`: `flat`/`agentic` 100%, `hybrid` 92%, `graph` 85%, `wiki` 73%; `unanswerable (2)`: trừ `closed_book` 50%, tất cả 100%.)*

1. **Hệ thống thắng theo loại câu:** `agentic` đứng đầu tổng thể (**98%**) và thắng riêng nhóm `aggregation` (**100%**) nhờ `open_page` đọc trọn trang ở `q07` khi `flat` k=6 bỏ sót `betweenness`. `wiki` thắng duy nhất ở `conflict` (**100%** ở `q11`) nhờ đã đối chiếu sẵn mâu thuẫn vào mục `## Conflicts and caveats`, nhưng thua nặng ở `single_hop` (73%) và `cross_component` (33%) vì bước nén 10 atomic facts làm rơi chi tiết (như `q04`, `q09`, `q14`, `q15`, `q22`). `hybrid` nâng `graph` từ **78% → 90%** (cứu được `q13`, `q14`, `q18`) nhờ bù chunk BM25 gốc.
2. **Recall vs Accuracy:** Recall trang cao **không** đảm bảo đúng: `wiki` đạt 98% recall (nhờ giữ `[slug]` trong câu trích) nhưng vẫn sai ở `q04, q09, q14, q15, q22` (recall=1.0, score=0.0) vì thông tin chi tiết bị mất khi biên dịch; `flat q07` và `graph q07, q19` đạt recall=1.0 nhưng thiếu chunk chứa chi tiết cần thiết (`betweenness`, cách sửa lỗi TypeScript 6.10); `flat q11` và `hybrid q11` đạt recall=1.0 nhưng tự chọn một phía thay vì nêu mâu thuẫn (0.5).
3. **Điểm hoà vốn & Bootstrap 95% CI (1000 lần lấy mẫu 25 câu):** `wiki` (\$0.0051/q) và `graph` (\$0.0057/q) tốn nhiều token đầu vào và đắt gần gấp đôi `flat` (\$0.0028/q) và `agentic` (\$0.0025/q), nên **không bao giờ hoà vốn** trên chi phí truy vấn. Bootstrap 95% CI: `agentic - flat` = **+2.0 pp** (`[0.0, +6.0]`, chứa 0 → chưa đủ bằng chứng khác biệt); `flat - hybrid` = **+6.0 pp** (`[0.0, +14.0]`, chứa 0); `flat - graph` = **+18.0 pp** (`[+4.0, +32.0]`, có ý nghĩa); `flat - wiki` = **+22.0 pp** (`[+6.0, +40.0]`, có ý nghĩa).
4. **Kiểm tra tay 5 câu của judge & giới hạn:** Kiểm tra 5 mẫu (`flat q07`: 0.5, `flat q11`: 0.5, `wiki q11`: 1.0, `wiki q09`: 0.0, `graph q13`: 0.0) cho thấy **5/5 (100%) đồng ý** với judge. Tuy nhiên, judge dùng cùng model `gemini-3.5-flash-lite` với generator (tiềm ẩn thiên lệch tự ưu tiên văn phong của chính mình), cỡ mẫu nhỏ (`n=25`), chạy 1 lượt, độ trễ live có lẫn thời gian chờ HTTP 429 trên free tier, và giá token trong `.env` là mức placeholder.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty (~100–200 trang), tôi sẽ chọn **Flat RAG dùng `heading_chunks` + BM25** (96% accuracy, \$0.0028/q, 0 chi phí index) làm nền tảng chính, và nâng cấp lên **Agentic RAG** (98%, \$0.0025/q) cho những truy vấn tổng hợp cần đọc trọn trang (`q07`) hoặc kiểm tra điều kiện đủ trước khi từ chối (`q24`, `q25`). Dữ liệu thực nghiệm cho thấy `graph` (78%, index \$0.54) và `wiki` (74%, index \$0.40) không bù nổi chi phí trên tác vụ hỏi-đáp thông thường vì mất chi tiết khi trích xuất/nén, nhưng tôi vẫn sẽ chạy **Compiled Wiki định kỳ** như công cụ kiểm tra chất lượng tài liệu để phát hiện các trang mâu thuẫn (`q11`: 100%)."*
