# 🚦 Chatbot Luật Giao thông Việt Nam v2.1 (Agentic RAG + Cross-Reference + QLoRA)

Hệ thống hỏi đáp pháp luật giao thông đường bộ Việt Nam sử dụng kiến trúc **Agentic RAG (LangGraph)** kết hợp **Hybrid Search (Qdrant + BM25 + Cross-Encoder Rerank)**, **mở rộng tham chiếu chéo 1-hop**, và mô hình **Qwen2.5-3B-Instruct** được fine-tune bằng **Unsloth (QLoRA 4-bit)** để trả lời chính xác, có trích dẫn căn cứ pháp lý và từ chối khi thiếu dữ liệu.

<img width="1400" height="489" alt="Architecture Overview" src="https://github.com/user-attachments/assets/7d9e75eb-eee3-4402-b884-0a045abed10d" />

---

## 📂 Cấu trúc các Notebook trong Repository

| Notebook | Vai trò | Mô tả chính |
| :--- | :--- | :--- |
| [`splitdataset.ipynb`](./splitdataset.ipynb) | Chuẩn bị & chia dữ liệu SFT | Đọc 29 file JSON (`2.320` mẫu LawQA: `1.972` positive, `348` negative), chia phân tầng (**Stratified Split**) theo `(source_file, label)` theo tỷ lệ **80% Train (1.856) / 10% Val (232) / 10% Test (232)** và trực quan hóa phân bố nhãn. |
| [`chatbotlaw.ipynb`](./chatbotlaw.ipynb) | Pipeline RAG + Fine-tuning + Đánh giá | Triển khai toàn bộ pipeline v2.1: Parse `.docx` nâng cao, Contextual Chunking, Qdrant + BM25 + Reranker, Fine-tune `Qwen/Qwen2.5-3B-Instruct` với Unsloth QLoRA, LangGraph Agentic RAG (1-hop Cross-Reference + Guardrail) và đánh giá trên Golden Test Set. |
| [`demochatbot.ipynb`](./demochatbot.ipynb) | Giao diện Demo (Gradio + XAI) | Nạp trực tiếp artifacts từ `chatbotlaw` (`law_chunks.jsonl`, `qdrant_db/`, `final_adapter`) không cần train lại, khởi chạy **Gradio Web UI** kèm bảng **XAI Inspector** theo dõi Trace, Guardrail và nguồn trích dẫn. |

---

## 🏗️ Kiến trúc & Quy trình xử lý (`chatbotlaw.ipynb`)

```mermaid
flowchart LR
    A[Văn bản .docx] --> B[Parse nâng cao<br/>doc_code, references, tables]
    B --> C[Contextual Chunking<br/>Giữ câu dẫn Khoản + pyvi]
    C --> D[Qdrant BGE-M3 + BM25<br/>RRF + bge-reranker-v2-m3]
    D --> E[LangGraph Agentic RAG]
    E --> F[Câu trả lời có căn cứ<br/>& Kiểm định Guardrail]
```

1. **Parse văn bản `.docx` nâng cao:**
   - Xử lý **18 văn bản luật** thành **5.071 records**, tự động trích xuất số hiệu văn bản (`doc_code` như `168/2024/NĐ-CP`, `36/2024/QH15`, `118/2025/QH15`...), năm hiệu lực (`effective_year`), cờ văn bản sửa đổi/bổ sung (`is_amendment`), bảng biểu (`table`), và **707 đoạn chứa tham chiếu chéo (`references`)**.
2. **Contextual Chunking & Tách từ tiếng Việt:**
   - Tạo **6.615 chunks** (tối đa `1.200` ký tự, overlap `150` ký tự), tự động chèn lại **câu dẫn Khoản (`khoan_lead`)** cho các chunk con để không mất ngữ cảnh mức phạt/loại phương tiện.
   - Tách từ tiếng Việt bằng `pyvi` (`ViTokenizer`) và xây dựng chỉ mục `REF_LOOKUP` cho **762 Điều** phục vụ truy xuất tham chiếu chéo.
3. **Hybrid Search & Cross-Encoder Reranking:**
   - **Dense Vector:** `BAAI/bge-m3` lưu trên **Qdrant** (`traffic_law`).
   - **Sparse/Lexical:** `BM25Okapi` trên văn bản đã tách từ.
   - Kết hợp bằng **Reciprocal Rank Fusion (RRF)** và rerank với **`BAAI/bge-reranker-v2-m3`**.
4. **Fine-tuning LLM với Unsloth (QLoRA 4-bit):**
   - Base model: **`Qwen/Qwen2.5-3B-Instruct`** (`MAX_SEQ_LEN = 2048`, LoRA `r=16`, `lora_alpha=16`, ~29.9M tham số huấn luyện / `0.96%`).
   - Huấn luyện **2 epochs** trên dữ liệu từ `splitdataset.ipynb` (đạt `eval_loss = 0.4008` trên tập Test).
   - Chuẩn hóa đầu ra gồm 2 phần: **1) Kết luận ngắn gọn** và **2) Căn cứ pháp lý**, đồng thời từ chối trả lời khi ngữ cảnh không đủ căn cứ.
5. **Agentic RAG với LangGraph:**
   - Luồng điều phối: `classify` $\rightarrow$ `retrieve` $\rightarrow$ `expand_references` (1-hop) $\rightarrow$ `generate` $\rightarrow$ `guardrail`.
   - `classify` chủ động hỏi lại nếu người dùng hỏi mức phạt nhưng thiếu loại phương tiện; `expand_references` tự động kéo thêm nội dung Điều/văn bản được dẫn chiếu; `guardrail` kiểm tra mọi `Điều X` trích dẫn đều phải tồn tại trong context.

---

## 📊 Kết quả đánh giá (`Golden Test Set`)

| Chỉ số | Kết quả |
| :--- | :---: |
| **Context Hit Rate** | `80.0%` |
| **Citation Valid Rate** | `100.0%` |
| **Avg Faithfulness (LLM-as-a-Judge)** | `4.2 / 5` |
| **Avg Relevancy (LLM-as-a-Judge)** | `4.2 / 5` |
| **Avg Latency** | `5.39s` |

---

## 🚀 Demo

- **Kaggle Notebook:** [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nguynvlun/chatbotlaw?scriptVersionId=377621601)
- **Demo trên Hugging Face Spaces:** https://huggingface.co/spaces/VuLuan/Chatbot_Traffic
- Hoặc chạy trực tiếp [`demochatbot.ipynb`](./demochatbot.ipynb) trên Kaggle (GPU T4 / T4 x2) bằng cách gắn Output của notebook `nguynvlun/chatbotlaw` để mở giao diện **Gradio** kèm **XAI Inspector**.

<img width="1904" height="876" alt="Gradio Demo UI" src="https://github.com/user-attachments/assets/b0f9eb5a-7e8f-4e4c-b463-e9951c4d1754" />
