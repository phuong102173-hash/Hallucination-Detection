# Danh sách Kiểm tra Hoàn thành Dự án (TASK_CHECKLIST)

Các mục dưới đây phân biệt **mã nguồn đã được chuẩn bị/kiểm thử cục bộ** với **thực nghiệm mô hình thật do người dùng phải chạy trên Kaggle**. Không đánh dấu kết quả Kaggle là hoàn thành trước khi có log và file metric thực tế.

## I. Kiến trúc & Hạ tầng
- [x] Cấu trúc thư mục (`config/`, `src/`, `notebooks/`, `scripts/`, `tests/`, `data/`, `models/`, `results/`)
- [x] Cấu hình YAML, `.env.example`, logging và schema thống nhất
- [x] Bốn nhãn `Supported`, `Contradicted`, `Not Supported`, `Uncertain`

## II. Data Pipeline
- [x] HaluEval loader cho `qa_samples` và cấu hình paired-answer liên quan
- [x] TruthfulQA loader giữ official validation và group các đáp án theo câu hỏi
- [x] HallusionBench loader giữ `gt_answer`, `gt_answer_details`, image path và pending status; không biến ground truth thành prediction
- [x] Grouped split theo `group_id` và hàm kiểm tra group leakage
- [x] Giữ official split riêng cho benchmark có split chính thức
- [ ] Chạy tải đầy đủ 3 benchmark trên Kaggle và xác nhận số lượng/ảnh thực tế

## III. Năm phương pháp phát hiện
- [x] FactScore detector có retrieval lexical fallback được gắn cờ
- [x] SelfCheckGPT-style detector hỗ trợ mẫu độc lập và backend consistency
- [x] HHEM adapter với thứ tự evidence/hypothesis và score direction
- [x] LLM-as-a-Judge adapter cho Qwen/API, JSON schema
- [x] NLI adapter phân biệt Entailment, Contradiction, Neutral
- [x] VLM adapter riêng cho HallusionBench image; không fallback sang text-only Qwen
- [ ] Xác nhận inference thực tế của cả năm phương pháp trên Kaggle GPU

## IV. Evaluation
- [x] Answer-level Precision, Recall, F1, Accuracy, Confusion Matrix, ROC-AUC khi đủ điều kiện
- [x] Chặn metric cho phương pháp NOT_READY/ERROR và mẫu thiếu ground truth
- [x] Không tạo claim-level metrics khi benchmark không có claim annotation
- [x] Báo cáo all_available theo phương pháp
- [x] Common subset yêu cầu tất cả phương pháp bắt buộc hoàn thành
- [ ] Thu metric thực nghiệm cuối cùng trên các benchmark thật

## V. Kaggle Notebooks
- [x] Notebook 01 – tải và chuẩn hóa dataset
- [x] Notebook 02 – smoke-test model inference theo stage để tiết kiệm VRAM
- [x] Notebook 03 – QLoRA với get_peft_model và loss assistant-target-only
- [x] Notebook 04 – đánh giá năm phương pháp, benchmark độc lập và HallusionBench image/non-image
- [x] Chế độ smoke test có giới hạn mẫu; có thể chuyển sang full run bằng cách đặt giới hạn thành None
- [ ] Người dùng chạy Notebook 01 trên Kaggle và kiểm tra dữ liệu tải được
- [ ] Người dùng chạy Notebook 02 trên Kaggle và xác nhận model inference thật
- [ ] Người dùng tự chạy Notebook 03 nếu muốn fine-tune QLoRA
- [ ] Người dùng chạy Notebook 04 và lưu kết quả đánh giá thật

## VI. Ứng dụng và bàn giao
- [x] Streamlit 7 trang và SQLite history đã được triển khai
- [x] Tài liệu hướng dẫn cài đặt, sử dụng, model và Kaggle
- [ ] Người dùng cập nhật source cuối lên GitHub
- [ ] Tích hợp adapter/checkpoint đã huấn luyện vào ứng dụng (nếu có)
- [ ] Hoàn thiện báo cáo đồ án dựa trên kết quả benchmark thực tế


## VII. Các hạng mục bổ sung theo rubric
- [x] FastAPI `GET /health` và `POST /detect` trả kết luận, confidence, evidence, từng detector và taxonomy
- [x] Human Evaluation: định dạng annotation hai người, kiểm tra dữ liệu và Cohen's Kappa
- [x] Giao diện tải mẫu annotation, upload kết quả và hiển thị agreement/confusion matrix
- [x] Script Kaggle huấn luyện NLI classification head nhỏ trên HaluEval (đóng băng encoder)
- [x] Tài liệu chạy API, Human Evaluation, QA/RAG demo và fine-tune NLI head
- [ ] Chạy smoke test API trên máy Windows sau khi pull branch
- [ ] Thu thập nhãn độc lập từ ít nhất hai annotator và báo cáo Cohen's Kappa
- [ ] Chạy script NLI head trên Kaggle, kiểm tra checkpoint và tích hợp lại Windows
- [ ] Chạy benchmark cuối cùng, báo cáo Precision/Recall/F1/AUC-ROC trên Test đã khóa
- [ ] Xác minh mục tiêu Precision >= 0.80 và Recall >= 0.80 bằng số liệu thực nghiệm

