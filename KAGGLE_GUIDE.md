# Hướng dẫn Thực nghiệm và Đánh giá trên Kaggle (Tùy chọn)

Tài liệu này hướng dẫn tải benchmark, chạy inference bằng GPU và đánh giá năm phương pháp trên Kaggle. **Không bắt buộc huấn luyện hoặc fine-tune để sử dụng HalluciGuard:** ứng dụng Streamlit trên Windows có thể tải các mô hình pre-trained và chạy inference cục bộ, hoặc gọi một endpoint OpenAI-compatible. Notebook 03 (QLoRA) chỉ là thí nghiệm tùy chọn, không phải bước cài đặt/vận hành bắt buộc.

## 1. Chuẩn bị Kaggle

1. Đẩy repository lên GitHub hoặc tải mã nguồn lên Kaggle.
2. Tạo Kaggle Notebook và bật Internet.
3. Chọn GPU khả dụng tương thích với PyTorch và bitsandbytes 4-bit. GPU NVIDIA T4 16 GB là cấu hình mục tiêu phù hợp hơn cho QLoRA 4-bit; khả năng cấp phát GPU phụ thuộc quota/tài khoản Kaggle.
4. Clone repository:

```bash
!git clone https://github.com/<your-username>/Hallucination_Detection.git /kaggle/working/Hallucination_Detection
```

Không đưa API key, `.env` thật, database cá nhân hoặc checkpoint lớn lên GitHub.

## 2. Thứ tự chạy 4 notebook

### Notebook 01 – `notebooks/01_dataset_preparation.ipynb`

Notebook tải và chuẩn hóa ba benchmark:

- **HaluEval**: `pminervini/HaluEval`, config mặc định `qa_samples`, split nguồn `data`. Loader ánh xạ `knowledge`, `question`, `answer`, `hallucination`; dữ liệu được grouped-split thành `train/val/test` theo `group_id` (mục tiêu 70/15/15). Các đáp án ghép cặp từ cấu hình HaluEval khác cũng phải giữ cùng group.
- **TruthfulQA**: `truthfulqa/truthful_qa`, config `generation`, official split `validation`. Mỗi câu hỏi có thể tạo nhiều ứng viên từ `best_answer`, `correct_answers`, `incorrect_answers`; tất cả ứng viên cùng câu hỏi có chung `group_id`. Không chia lại official validation thành train/test.
- **HallusionBench**: `lmms-lab-encoder/HallusionBench`, split `image` và `non_image`. Lưu metadata, ground truth và ảnh thật (nếu dataset cung cấp ảnh) trong `data/raw/hallusionbench_images/`. Không dùng `gt_answer` hoặc `gt_answer_details` làm câu trả lời dự đoán. Những hàng chưa có `model_prediction` được giữ ở trạng thái `pending`.

Mặc định notebook tải đầy đủ dữ liệu. Có thể đặt `MAX_ROWS_PER_SPLIT` thành số nhỏ (ví dụ 100 hoặc 200) trong cell chuẩn bị để kiểm tra nhanh trước khi tải đầy đủ. Kiểm tra `group_overlap_count == 0` cho các tập có grouped split.

### Notebook 02 – `notebooks/02_model_inference.ipynb`

Notebook smoke-test các phương pháp trên một ví dụ tiếng Anh và tải model theo từng giai đoạn để tiết kiệm VRAM, **không nạp tất cả model lớn cùng lúc**:

1. Embedding + DeBERTa NLI để chạy FactScore và NLI.
2. HHEM-2.1 để chạy HHEM.
3. Embedding + Qwen2.5-7B-Instruct 4-bit để chạy LLM-as-a-Judge và SelfCheckGPT.

Model IDs mặc định:

- `Qwen/Qwen2.5-7B-Instruct`
- `vectara/hallucination_evaluation_model`
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- `sentence-transformers/all-MiniLM-L6-v2`

Notebook yêu cầu CUDA GPU. Nó giải phóng model và CUDA cache giữa các giai đoạn. Kết quả smoke-test được lưu tại `results/kaggle_inference_sample.json`.

### Notebook 03 – `notebooks/03_finetuning_lora.ipynb`

Đây là notebook huấn luyện tùy chọn cho Qwen Judge. **Người dùng tự khởi chạy notebook và tự chịu trách nhiệm chọn GPU/quota.**

- Chỉ dùng HaluEval `train` để huấn luyện và HaluEval `val` để theo dõi.
- Không sử dụng HaluEval `test`, TruthfulQA `validation` hoặc HallusionBench làm dữ liệu huấn luyện.
- Target JSON chỉ chứa nhãn answer-level có thật. HaluEval `qa_samples` không cung cấp claim-level annotation nên notebook không bịa `claims` hoặc `reasoning`.
- Dùng 4-bit NF4, `prepare_model_for_kbit_training`, `get_peft_model` và LoRA adapters. Trainer của Transformers tính loss trên phần assistant target; không phụ thuộc `TRL/SFTTrainer`.
- Mặc định lấy ngẫu nhiên có seed tối đa 2.000 train và 400 validation mẫu để smoke-train. Đặt `MAX_TRAIN_SAMPLES=None` và `MAX_VAL_SAMPLES=None` để dùng toàn bộ các split sau khi đã xác nhận pipeline và bộ nhớ GPU.
- Adapter và tokenizer được lưu ở `models/checkpoints/qwen25_7b_judge_lora/`.

Nếu notebook được chạy trong một Kaggle session khác, tải output/checkpoint từ Notebook 03 về hoặc đính kèm làm Kaggle Dataset, rồi đặt thư mục adapter đúng đường dẫn trong Notebook 04.

### Notebook 04 – `notebooks/04_evaluation.ipynb`

Notebook đánh giá từng benchmark độc lập:

- HaluEval `test` (group split).
- TruthfulQA official `validation` (các đáp án ứng viên có nhãn đúng/sai của benchmark; đây là đánh giá bộ phát hiện trên các ứng viên chuẩn, không phải một lần sinh câu trả lời mới từ Qwen).
- HallusionBench `non_image`.
- HallusionBench `image`.

Năm phương pháp được chạy theo từng stage để tiết kiệm VRAM: FactScore, HHEM, NLI, LLM-as-a-Judge và SelfCheckGPT. Nếu model không tải được, phương pháp phải được ghi rõ `not_ready/error`, không ghi điểm giả.

**Chạy thử trước:** `MAX_EVAL_SAMPLES=100` mặc định giới hạn tối đa 100 mẫu cho mỗi split/modality để kiểm tra pipeline và VRAM. Sau khi chạy thử thành công, đặt `MAX_EVAL_SAMPLES=None` để đánh giá toàn bộ split đã tải.

**So sánh công bằng:** báo cáo `all_available` cho từng phương pháp dùng những mẫu mà chính phương pháp đó hoàn thành. Báo cáo `common_subset` chỉ gồm các mẫu mà **đủ cả năm phương pháp** đều hoàn thành và có dự đoán hợp lệ. Nếu có một phương pháp `not_ready`, common subset có thể bằng 0; không được âm thầm loại phương pháp đó khỏi so sánh 5 phương pháp.

#### HallusionBench – phân biệt hai nhánh

- `non_image`: Qwen2.5-7B-Instruct sinh prediction từ câu hỏi, không đưa đáp án chuẩn vào prompt sinh.
- `image`: chỉ Qwen2.5-VL-7B-Instruct (hoặc VLM tương thích) được dùng để sinh prediction từ **ảnh thật + câu hỏi**. Qwen2.5-7B-Instruct text-only không được dùng thay thế.
- Ground-truth `gt_answer` chỉ dùng để đối chiếu prediction sau khi sinh. Bộ so khớp bảo thủ có thể trả về `ambiguous`; những mẫu không xác định chắc chắn bị loại khỏi metric nhị phân và phải được thống kê.
- Với bước detector, `gt_answer_details` được dùng làm văn bản bằng chứng/context tham chiếu. Vì thế kết quả nhánh này là đánh giá detector trong điều kiện có rationale tham chiếu, không phải đánh giá mù chỉ dựa vào pixel ảnh.
- Nếu VLM không sẵn sàng hoặc thiếu ảnh, các mẫu phải ở trạng thái pending/prediction_error và không được tính là dự đoán sai. Các mẫu vẫn nằm trong denominator tổng thể và được báo ở `skipped_samples`/`skip_reasons`; chỉ mẫu có prediction và nhãn nhị phân rõ mới được tính metric.

#### Chỉ số và file đầu ra

Notebook xuất:

- `results/kaggle_eval_summary.csv`
- `results/kaggle_eval_summary.json`
- `results/kaggle_predictions.jsonl`
- Biểu đồ F1 trên common subset (chỉ hiển thị khi có mẫu chung hợp lệ).

Mỗi dòng metric có benchmark, comparison scope, methods included, tổng số mẫu, số mẫu đánh giá, số mẫu bỏ qua, skip reasons, Precision, Recall, F1-score, Accuracy, ROC-AUC (nếu đủ điều kiện) và Confusion Matrix. Claim-level metrics chỉ được tính nếu benchmark có nhãn claim-level chuẩn; không tự tạo nhãn claim.

## 3. Lưu ý về giới hạn mô hình

- HHEM-2.1 được huấn luyện chủ yếu cho văn bản tiếng Anh. Không diễn giải kết quả HHEM trên tiếng Việt như một bảo đảm chất lượng tương đương tiếng Anh.
- SelfCheckGPT trong dự án là một triển khai theo hướng SelfCheckGPT: sinh nhiều mẫu độc lập và đo bất nhất qua NLI/embedding hoặc lexical fallback. Phải ghi rõ backend thực tế sử dụng.
- FactScore dùng `retrieval_lexical_fallback` khi chưa có verifier neural; không coi fallback là FactScore đầy đủ.
- HallusionBench là benchmark có nhánh multimodal. Không tuyên bố hoàn thành đánh giá image nếu chưa có prediction thật từ VLM.
- ROC-AUC cần cả nhãn ground truth có đủ hai lớp và hallucination score liên tục hợp lệ.

## 4. Đưa adapter và kết quả về Windows

1. Tải adapter từ Kaggle output và đặt vào `models/checkpoints/qwen25_7b_judge_lora/`.
2. Notebook 04 tự phát hiện `adapter_config.json` trong đường dẫn đó để nạp adapter; nếu không tìm thấy, notebook thông báo và dùng base Qwen.
3. Tải các kết quả `kaggle_eval_summary.*` và `kaggle_predictions.jsonl` về Windows để lưu trữ/đưa vào ứng dụng.
4. Không commit checkpoint hoặc dataset lớn lên GitHub.


---

## 5. Fine-tune NLI Head nhỏ trên HaluEval (theo yêu cầu đề tài)

Script `kaggle/train_nli_head.py` huấn luyện **classification head nhỏ** trên DeBERTa-v3-base MNLI-FEVER-ANLI. Encoder pre-trained được đóng băng; chỉ classifier head được cập nhật. Đây không phải fine-tune Qwen và không huấn luyện lại toàn bộ DeBERTa.

Yêu cầu đầu vào từ pipeline Stage 01 hiện tại:

- `data/processed/splits/halueval_train.jsonl`
- `data/processed/splits/halueval_validation.jsonl`

Mỗi dòng cần có `context` (hoặc `knowledge`), `answer` và `binary_label` (0=factual, 1=hallucinated). Script ánh xạ factual sang nhãn Entailment và hallucinated sang Contradiction theo `id2label` của checkpoint gốc. Validation chỉ dùng theo dõi huấn luyện/chọn checkpoint; không sử dụng Test.

Ví dụ trên Kaggle sau khi Stage 01 đã tạo split:

```bash
!pip install -q transformers datasets scikit-learn accelerate
!python /kaggle/working/Hallucination_Detection/kaggle/train_nli_head.py \
  --train /kaggle/working/Hallucination_Detection/data/processed/splits/halueval_train.jsonl \
  --validation /kaggle/working/Hallucination_Detection/data/processed/splits/halueval_validation.jsonl \
  --max-train-samples 4000 \
  --max-validation-samples 800 \
  --epochs 3
```

Checkpoint được lưu tại `/kaggle/working/nli_head_halueval`. Tải thư mục checkpoint từ Kaggle Output về Windows, đặt tại `models/checkpoints/nli_head_halueval/`, sau đó cập nhật `config/settings.yaml`:

```yaml
models:
  nli:
    model_id: "models/checkpoints/nli_head_halueval"
    local_path: "models/checkpoints/nli_head_halueval"
```

Khởi động lại ứng dụng, giải phóng model NLI cũ nếu đang tải, rồi tải lại NLI. Chạy smoke test và đánh giá trên Validation/Calibration trước. Chỉ dùng Test đã khóa nhãn cho lần báo cáo cuối cùng. Lưu ý: kết quả validation của script không phải kết quả Test và không được trình bày như metric cuối cùng.

