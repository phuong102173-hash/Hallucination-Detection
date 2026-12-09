# Hướng dẫn Sử dụng Hệ thống (USER_GUIDE)

Giao diện Streamlit (`app.py`) gồm **7 trang chức năng**, kết nối trực tiếp với SQLite (`results/hallucination_detection.db`).

---

## 1. Dashboard (Tổng quan)
- Hiển thị tổng số lượt phân tích, tổng số atomic claims, tỷ lệ Hallucination và tỷ lệ Supported.
- Biểu đồ Plotly phân bố Verdict và điểm Hallucination trung bình theo từng phương pháp.

## 2. Hallucination Detector (Phát hiện Hallucination)
1. Nhập **Câu hỏi**, **Ngữ cảnh (Context)**, **Câu trả lời LLM** (và tùy chọn nhiều dòng mẫu độc lập `reference_samples` cho SelfCheckGPT).
2. Tích chọn các phương pháp muốn chạy.
3. Sau khi chạy, giao diện hiển thị:
   - **Consensus Verdict** và điểm Hallucination tổng hợp (chỉ tính trên các phương pháp hoàn tất).
   - **Backend thực tế & cảnh báo Fallback**: Cho biết rõ phương pháp đang chạy bằng model neural đầy đủ hay chế độ fallback gần đúng.
   - **Lý do chưa sẵn sàng**: Nếu model chưa được tải, hiển thị `Chưa sẵn sàng (Not Ready)` và không tạo điểm giả.
   - **Bảng từng Factual Claim** kèm bằng chứng truy xuất được.

## 3. Method Comparison (So sánh Phương pháp)
- So sánh điểm Hallucination, Support Score, Verdict, độ trễ và phân tích sự đồng thuận / bất đồng giữa 5 phương pháp cho phiên hiện tại hoặc phiên trong lịch sử.

## 4. Dataset Management (Quản lý Dữ liệu)
- Import tệp CSV/JSON/JSONL theo định dạng `halueval`, `truthfulqa`, `hallusionbench`, `custom`.
- Tự động chuẩn hóa, kiểm tra dữ liệu thiếu/trùng lặp, chia theo `group_id` (và bảo toàn official split của TruthfulQA / HallusionBench).
- Hiển thị rõ các chỉ số kiểm định: **Số Group**, **Group trùng giữa Split (phải = 0)**, **Mẫu Pending (chưa có prediction)**, **Mẫu có Ảnh (Image)**.

## 5. Model Management (Quản lý Mô hình)
- Kiểm tra phần cứng (`PyTorch`, `CUDA`, `Active Device`), chuyển đổi `auto / cpu / cuda`.
- Cấu hình LLM Provider (`none`, `local_hf`, `openai_compatible`).
- Quản lý đường dẫn cục bộ & QLoRA adapter cho `qwen_judge`, `hhem`, `nli`, `embedding` và `qwen_vl`.

## 6. Evaluation (Đánh giá Mô hình)
- **Chạy trên Dataset cục bộ**: Tự động bỏ qua mẫu `pending` (chưa có `model_prediction`), không tính điểm cho phương pháp `not_ready`, từ chối tạo claim-level metrics nếu dataset không có claim annotations thật, và hiển thị `skip_reasons` minh bạch.
- **Import kết quả từ Kaggle**: Tải lên `kaggle_predictions.jsonl` để tính Precision, Recall, F1, Accuracy, ROC-AUC, vẽ Confusion Matrix và xuất CSV/JSON.

## 7. History (Lịch sử Phân tích)
- Tìm kiếm theo nội dung, lọc theo Verdict hoặc phương pháp hoàn tất, xem chi tiết claim-level và xóa lịch sử SQLite.
