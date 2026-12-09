# Ghi chú sửa chữa phiên bản Final

## Các sửa đổi chính

1. **QLoRA thực sự gắn adapter**: Notebook 03 đã bổ sung `get_peft_model(base_model, lora_cfg)` sau `prepare_model_for_kbit_training`. Nếu không có bước này, cấu hình LoRA chỉ mới được khai báo chứ chưa áp dụng vào model.
2. **Common subset đủ năm phương pháp**: `EvaluationEngine.compare_methods_common_subset()` nhận `required_methods`; Notebook 04 truyền đủ `METHOD_ORDER`, vì vậy một phương pháp `not_ready` không thể bị âm thầm loại khỏi phép so sánh chung.
3. **Giữ mẫu HallusionBench bị bỏ qua trong denominator**: Notebook 04 căn chỉnh prediction về toàn bộ mẫu mỗi modality. Pending, lỗi sinh prediction và nhãn mơ hồ được giữ lại để ghi nhận `skipped_samples`/`skip_reasons`, không bị bỏ đi trước khi tính tổng.
4. **Nạp adapter đã fine-tune**: Notebook 04 tự kiểm tra `models/checkpoints/qwen25_7b_judge_lora/adapter_config.json`; nếu có thì nạp QLoRA adapter, nếu không thì thông báo và đánh giá base Qwen.
5. **Giới hạn tải dữ liệu minh bạch**: Downloader mặc định tải đầy đủ. Notebook 01 có `MAX_ROWS_PER_SPLIT=None`; đặt số nguyên chỉ khi muốn smoke test.
6. **Smoke test và đánh giá chính thức tách biệt**: Notebook 04 mặc định `MAX_EVAL_SAMPLES=100`. Sau khi xác nhận pipeline/VRAM ổn định, đổi thành `None` để chạy toàn split.
7. **Tài liệu được đồng bộ**: Sửa hướng dẫn để phản ánh model được tải tuần tự nhằm tiết kiệm VRAM, Notebook 03 dùng Transformers Trainer + PEFT (không phụ thuộc TRL), giới hạn HHEM tiếng Anh và cách đánh giá riêng HallusionBench image/non-image.
8. **Không đưa lịch sử cá nhân vào ZIP**: Database SQLite, cache Python, pytest cache và bytecode không nằm trong bản đóng gói sửa chữa. `.gitignore` được bổ sung quy tắc loại database SQLite.

## Kiểm tra đã thực hiện trong môi trường sửa chữa

- `python -m compileall -q src config scripts app.py`: đạt.
- `PYTHONPATH=. pytest -q --ignore=tests/test_ui_and_app.py`: **31 passed**.
- Cả 4 `.ipynb`: hợp lệ nbformat và các code cell hợp lệ cú pháp Python sau khi bỏ qua magic/shell command của Jupyter.
- Full pytest gồm UI: chưa chạy được trong môi trường sửa chữa này vì môi trường không có package `streamlit` (`ModuleNotFoundError`). Người dùng đã chạy Streamlit thành công trên Windows trước đó; cần tiếp tục chạy `python -m pytest -v` trong `.venv` trên máy Windows để nghiệm thu UI sau khi chép bản sửa chữa.

## Những việc vẫn phải do người dùng thực hiện trên Kaggle

- Tải đầy đủ dataset và kiểm tra số lượng/ảnh đã lưu.
- Chạy inference thực tế cho các model (Qwen, HHEM, DeBERTa, SentenceTransformer và Qwen2.5-VL nếu đánh giá HallusionBench image).
- Tự chạy QLoRA Notebook 03 nếu muốn fine-tune.
- Chạy Notebook 04; bắt đầu với 100 mẫu để smoke test, sau đó dùng `MAX_EVAL_SAMPLES=None` cho kết quả toàn split.
- Lưu kết quả benchmark thực tế. Không có số liệu benchmark hoặc kết quả huấn luyện giả được tạo trong quá trình sửa chữa này.
