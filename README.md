# Hệ thống Phát hiện Hallucination trong LLM (Output LLM-as-a-Judge + FactScore)

Đồ án chuyên ngành Công nghệ thông tin — lĩnh vực Deep Learning và ứng dụng Mô hình Ngôn ngữ Lớn (LLM).

Hệ thống phát hiện hiện tượng **Hallucination** trong câu trả lời do LLM sinh ra thông qua 5 phương pháp bổ trợ nhau, sử dụng schema đầu vào/ra thống nhất, phân tách câu trả lời thành các **atomic factual claims**, truy xuất bằng chứng, chống rò rỉ dữ liệu theo `group_id`, và hiển thị trực quan trên giao diện **Streamlit** tiếng Việt.

---

## Chế độ vận hành không cần huấn luyện

HalluciGuard chạy bằng các mô hình **pre-trained** đã có sẵn. Người dùng không cần tự train hoặc fine-tune Qwen, HHEM, DeBERTa hay SentenceTransformer để sử dụng chức năng phát hiện. Ứng dụng tải trọng số từ Hugging Face vào các thư mục trong `models/cache/` khi người dùng chọn **Tải mô hình**. QLoRA trong Notebook 03 là tùy chọn nghiên cứu, không phải điều kiện để chạy ứng dụng.

Mặc định, hệ thống yêu cầu backend neural cho FactScore và SelfCheckGPT. Khi thiếu mô hình cần thiết, phương pháp hiển thị `not_ready`, không ghi điểm giả và không tự động thay kết quả bằng so khớp từ vựng. Có thể chủ động bật fallback trong cấu hình dành cho thử nghiệm, nhưng kết quả phải được ghi nhãn là xấp xỉ.

## Tính năng chính

1. **Phân biệt rõ 4 trạng thái kết luận (`Verdict`)**:
   - `Supported`: Có bằng chứng hỗ trợ rõ ràng.
   - `Contradicted`: Có bằng chứng mâu thuẫn trực tiếp.
   - `Not Supported`: Không tìm thấy bằng chứng hỗ trợ trong ngữ cảnh (không đánh đồng thiếu bằng chứng với sai sự thật).
   - `Uncertain`: Thông tin chưa đủ hoặc xác suất mơ hồ để kết luận.
2. **5 Phương pháp phát hiện độc lập với interface thống nhất (`BaseDetector`)**:
   - **FactScore** (`src/detection/factscore.py`): Phân tách atomic facts → truy xuất bằng chứng hybrid (BM25 + TF-IDF + tùy chọn SentenceTransformer) → xác minh từng fact bằng NLI hoặc LLM; neural verifier là bắt buộc theo cấu hình mặc định → tính factual precision.
   - **SelfCheckGPT-style** (`src/detection/selfcheckgpt.py`): Sinh nhiều câu trả lời độc lập ở `temperature >= 0.2` (qua Qwen2.5-7B-Instruct hoặc API) hoặc nhận `reference_samples`; đo bất nhất bằng **NLI** hoặc **SentenceTransformer** theo cấu hình mặc định; lexical fallback chỉ dùng khi người vận hành chủ động cho phép. Đây là triển khai theo hướng SelfCheckGPT, cần mô tả backend thực tế khi báo cáo.
   - **HHEM-2.1** (`src/detection/hhem_detector.py`): Tích hợp `vectara/hallucination_evaluation_model` (ưu tiên `CrossEncoder` hoặc `AutoModelForSequenceClassification` với ánh xạ nhãn động từ `id2label`), truyền `(premise=evidence, hypothesis=answer/claim)`, `hallucination_score = 1 - consistency_score`. Model chủ yếu được huấn luyện cho tiếng Anh; cần nêu giới hạn khi dùng tiếng Việt.
   - **LLM-as-a-Judge** (`src/detection/llm_judge.py`): Tích hợp `Qwen/Qwen2.5-7B-Instruct` (mô hình pre-trained; quantization là tùy chọn, không cần LoRA; hoặc OpenAI-compatible API), kiểm tra nghiêm ngặt theo `Context` (không dùng kiến thức ngoài ngữ cảnh để tự suy diễn), hỗ trợ JSON cả cấp answer-level và claim-level.
   - **NLI-based Detection** (`src/detection/nli_detector.py`): Sử dụng `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, ánh xạ động `id2label`, tách biệt `Neutral` (`Not Supported`) và `Contradiction` (`Contradicted`).
3. **Pipeline dữ liệu chuẩn hóa & Grouped Splitting chống rò rỉ**:
   - **HaluEval** (`pminervini/HaluEval`, `qa_samples` + `qa`/`dialogue`/`summarization`): Chia nhóm `train/val/test` (70/15/15) theo `group_id`, kiểm tra trùng group bằng `check_group_leakage() == 0`.
   - **TruthfulQA** (`truthfulqa/truthful_qa`, `generation`): Giữ nguyên `validation` chính thức để đánh giá độc lập, gom các đáp án đúng/sai của cùng câu hỏi vào một `group_id`.
   - **HallusionBench** (`lmms-lab-encoder/HallusionBench`, `image` & `non_image`): Lưu ảnh thật vào `data/raw/hallusionbench_images/`, tuyệt đối không lấy `gt_answer`/`gt_answer_details` làm dự đoán của LLM, giữ trạng thái `pending` khi chưa có `model_prediction`; nhánh `image` có adapter VLM riêng (`src/models/vlm_adapter.py`). Trong Notebook 04, prediction được sinh trước; `gt_answer` chỉ được dùng để đối chiếu nhãn sau sinh.
4. **Evaluation Engine**: Tính Precision, Recall, F1-score, Accuracy, Confusion Matrix, ROC-AUC; tách biệt Answer-level và Claim-level (không tự bịa claim metrics khi thiếu annotation), thống kê `skip_reasons`. Báo cáo `common_subset` chính thức yêu cầu đủ cả năm phương pháp hoàn thành trên đúng cùng các mẫu; nếu một phương pháp chưa sẵn sàng, số mẫu common subset có thể bằng 0.
5. **Giao diện Streamlit 7 trang & SQLite**: Dashboard, Hallucination Detector, Method Comparison, Dataset Management, Model Management, Evaluation, History.

---

## Khởi chạy nhanh trên Windows

```powershell
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy ứng dụng Streamlit
streamlit run app.py

# 3. Chạy bộ kiểm thử
python -m pytest -v
```

---

## Danh mục tài liệu

- [ARCHITECTURE.md](ARCHITECTURE.md)
- [REQUIREMENTS.md](REQUIREMENTS.md)
- [INSTALLATION.md](INSTALLATION.md)
- [USER_GUIDE.md](USER_GUIDE.md)
- [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)
- [MODEL_GUIDE.md](MODEL_GUIDE.md)
- [TASK_CHECKLIST.md](TASK_CHECKLIST.md)


---

## API và Human Evaluation

### Chạy REST API

Cài dependencies (đã khai báo trong `requirements.txt`):

```powershell
python -m pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Health check: `GET http://127.0.0.1:8000/health`
- Detection: `POST http://127.0.0.1:8000/detect`
- Swagger UI: `http://127.0.0.1:8000/docs`

Ví dụ request:

```json
{
  "claim": "The Eiffel Tower was completed in 1920.",
  "context": "The Eiffel Tower was constructed from 1887 to 1889.",
  "question": "When was the Eiffel Tower completed?",
  "scenario_type": "qa",
  "threshold": 0.5
}
```

Response gồm `is_hallucination`, `confidence`, `hallucination_score`, `verdict`, `evidence`, kết quả từng detector, ensemble và error taxonomy. `confidence` hiện là độ chắc chắn suy ra từ score của ensemble, **chưa phải xác suất đã calibration**. Nếu detector chưa sẵn sàng, trạng thái từng phương pháp được giữ trong `method_results`; không coi thiếu kết quả là dự đoán đúng/sai.

### Human Evaluation (Cohen's Kappa)

Trong trang **6. Evaluation → Human Evaluation**, tải mẫu JSON, điền nhãn độc lập của hai annotator rồi tải lên để tính Cohen's Kappa. Nhãn cho phép:

- `supported`
- `hallucinated`
- `uncertain`

Ví dụ:

```json
[
  {"sample_id": "sample_001", "annotator_a": "supported", "annotator_b": "supported"},
  {"sample_id": "sample_002", "annotator_a": "hallucinated", "annotator_b": "uncertain"}
]
```

Hai annotator phải gán nhãn độc lập trên cùng mẫu; không sao chép nhãn dự đoán của detector vào cột annotator. Cohen's Kappa chỉ có ý nghĩa khi có dữ liệu gán nhãn thực tế.

### Demo QA và RAG

Trong trang **2. Hallucination Detector**:
- QA: nhập câu hỏi, câu trả lời và context tham chiếu.
- RAG: nhập câu hỏi, câu trả lời và các retrieved documents; mỗi đoạn tài liệu được tách thành knowledge chunk.
- Kết quả hiển thị từng detector, ensemble và phân loại factual error / unfaithful summary / fabricated citation.

