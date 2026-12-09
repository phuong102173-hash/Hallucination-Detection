# Kiến trúc Phần mềm (ARCHITECTURE)

## 1. Tổng quan kiến trúc Modular

```text
[Streamlit UI (app.py, src/ui/)]
        │
        ├──> [DetectionEngine (src/detection/engine.py)]
        │         ├──> FactScoreDetector     (NLI / LLM / retrieval_lexical_fallback)
        │         ├──> SelfCheckGPTDetector  (NLI / Embedding / lexical_fallback)
        │         ├──> HHEMDetector          (CrossEncoder / SequenceClassification + id2label)
        │         ├──> LLMJudgeDetector      (Qwen2.5-7B-Instruct / API + strict JSON)
        │         └──> NLIDetector           (DeBERTa-v3-MNLI + dynamic id2label)
        │                   │
        │                   ├──> [ClaimExtractor & EvidenceRetriever (src/retrieval/)]
        │                   └──> [ModelManager, LLMProvider & QwenVLAdapter (src/models/)]
        │
        ├──> [DatasetManager, Loaders & Grouped Splitter (src/data/)]
        ├──> [EvaluationEngine (src/evaluation/)]
        └──> [DatabaseManager - SQLite (src/database/)]
```

---

## 2. Schema thống nhất (`src/schemas.py`)

- **`Verdict`**: `Supported`, `Contradicted`, `Not Supported`, `Uncertain`.
- **`MethodStatus`**: `completed`, `not_ready`, `disabled`, `error`.
- **`DatasetSample`**: Bao gồm `sample_id`, `source_dataset`, `question`, `context`, `answer`, `label`, `binary_label`, `split`, `group_id`, `prediction_status` (`labeled | predicted | pending`), `gt_answer`, `gt_answer_details`, `image_path`, `modality` (`text | image | non_image`), `claim_labels`, `metadata`.

---

## 3. Pipeline Dữ liệu & Grouped Splitting (`src/data/`)

1. **Sinh `group_id` ổn định** (`compute_group_id`): Kết hợp `source_dataset`, `question` chuẩn hóa, `context` chuẩn hóa và ID gốc nếu có. Mọi đáp án từ cùng một câu hỏi (HaluEval paired, TruthfulQA multiple answers) mang chung `group_id`.
2. **Grouped Splitting (`grouped_split_dataset`)**:
   - Bảo toàn official splits (`validation`, `image`, `non_image`) khi `preserve_official_splits=True`.
   - Chia `train / val / test` ở cấp `group_id` (70/15/15), có stratify theo stratum của group khi đủ mẫu; nếu không đủ mẫu vẫn giữ grouped split để không rò rỉ và ghi chú lý do.
   - Kiểm tra rò rỉ bằng `check_group_leakage()` đảm bảo `group_overlap_count == 0`.
3. **HallusionBench multimodal**:
   - Tách riêng `non_image` (sinh trả lời từ `Qwen2.5-7B-Instruct`) và `image` (truyền ảnh thật + câu hỏi qua `QwenVLAdapter`).
   - Tuyệt đối không lấy `gt_answer` làm `model_prediction`; mẫu chưa dự đoán giữ `prediction_status="pending"`.

---

## 4. Evaluation Engine (`src/evaluation/metrics.py`)

- Ánh xạ nhị phân: `Contradicted` / `Not Supported` -> `1` (hallucination); `Supported` -> `0` (factual); `Uncertain` -> `None` (không ép nhãn).
- Bỏ qua các mẫu `pending`, `binary_label=None`, và phương pháp có trạng thái `NOT_READY` / `DISABLED` / `ERROR` (ghi thống kê vào `skip_reasons`).
- Chỉ tính claim-level metrics qua `evaluate_claim_level_from_samples()` khi dataset có `claim_labels` thực sự.
- Hỗ trợ `compare_methods_common_subset(required_methods=...)`. Khi đánh giá chính thức cả năm phương pháp, truyền đủ `METHOD_ORDER`; phương pháp `not_ready` không được âm thầm loại khỏi common subset. Nếu không có mẫu mà cả năm hoàn thành, báo cáo common subset rỗng và không có metric giả.
