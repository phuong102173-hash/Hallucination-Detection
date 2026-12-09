# Đặc tả Yêu cầu Hệ thống (REQUIREMENTS)

## 1. Yêu cầu chức năng (Functional Requirements)

| Mã | Nhóm | Mô tả yêu cầu | Trạng thái thiết kế |
|---|---|---|---|
| FR-01 | Đầu vào | Nhận `question`, `context`, `answer`, tùy chọn `reference_samples` | Đã cài đặt (`DetectionRequest`) |
| FR-02 | Phân tích claim | Tách câu trả lời thành atomic factual claims | Đã cài đặt (`ClaimExtractor`) |
| FR-03 | Phân loại 4 nhãn | `Supported`, `Contradicted`, `Not Supported`, `Uncertain` | Đã cài đặt (`Verdict`) |
| FR-04 | FactScore | Tách facts, truy xuất bằng chứng, xác minh NLI/LLM hoặc `retrieval_lexical_fallback` | Đã cài đặt (`FactScoreDetector`) |
| FR-05 | SelfCheckGPT | Sinh nhiều mẫu độc lập (`temperature >= 0.2`), NLI/Embedding/lexical consistency | Đã cài đặt (`SelfCheckGPTDetector`) |
| FR-06 | HHEM-2.1 | CrossEncoder/SequenceClassification với dynamic `id2label`, `1 - consistency` | Đã cài đặt (`HHEMDetector`) |
| FR-07 | LLM-as-a-Judge | Qwen2.5-7B-Instruct (4-bit/QLoRA/API), ground chặt vào Context, parse JSON | Đã cài đặt (`LLMJudgeDetector`) |
| FR-08 | NLI Detection | DeBERTa-v3-MNLI, dynamic `id2label`, tách `Neutral` khỏi `Contradiction` | Đã cài đặt (`NLIDetector`) |
| FR-09 | HallusionBench VLM | Adapter riêng `QwenVLAdapter` cho nhánh `image`, không giả lập bằng text-only LLM | Đã cài đặt (`src/models/vlm_adapter.py`) |
| FR-10 | Grouped Split | Chia theo `group_id` chống rò rỉ, giữ nguyên official `validation` của TruthfulQA | Đã cài đặt (`grouped_split_dataset`) |
| FR-11 | Evaluation | Answer-level & Claim-level (chỉ khi có claim annotations), `skip_reasons`, `common_subset` | Đã cài đặt (`EvaluationEngine`) |
| FR-12 | Giao diện & DB | Streamlit 7 trang + SQLite (`analyses`, `method_results`, `claim_results`, `evaluation_runs`) | Đã cài đặt (`app.py`, `src/database/`) |

## 2. Giới hạn của các phương pháp & nguyên tắc trung thực

- **HHEM-2.1 (`vectara/hallucination_evaluation_model`)**: Mô hình chủ yếu được huấn luyện trên dữ liệu tiếng Anh; chưa có kiểm chứng độ chính xác tương đương trên ngữ liệu tiếng Việt thuần túy.
- **FactScore fallback (`retrieval_lexical_fallback`) & SelfCheckGPT fallback (`lexical_fallback`)**: Là chế độ xấp xỉ từ vựng khi chưa tải mô hình NLI/LLM/Embedding; giao diện và metadata đánh dấu rõ `is_fallback = True` để không đánh đồng với bản full neural.
- **HallusionBench `image`**: Cần mô hình Vision-Language Model thực sự (`Qwen/Qwen2.5-VL-7B-Instruct`); khi VLM chưa được tải, các mẫu `image` giữ trạng thái `pending` và không bị đánh giá giả.
- **Không tự tạo dữ liệu/nhãn giả**: Không sinh `model_prediction` từ `gt_answer`, không bịa `claim_labels` hoặc `reasoning` giả trong dữ liệu huấn luyện QLoRA.
