# Hướng dẫn Quản lý, Giới hạn và Tích hợp Mô hình (MODEL_GUIDE)

## 1. Danh sách mô hình

| Key | Vai trò | Model ID mặc định | Ghi chú |
|---|---|---|---|
| `qwen_judge` | LLM-as-a-Judge và sinh mẫu SelfCheckGPT | `Qwen/Qwen2.5-7B-Instruct` | Có thể nạp 4-bit NF4 trên CUDA và nạp QLoRA adapter đã huấn luyện |
| `hhem` | Chấm consistency giữa evidence và hypothesis | `vectara/hallucination_evaluation_model` | Ưu tiên CrossEncoder; consistency score cao nghĩa là ít hallucination hơn |
| `nli` | Entailment / Contradiction / Neutral | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | Neutral được ánh xạ thành Not Supported, không gộp với Contradiction |
| `embedding` | Truy xuất ngữ nghĩa và đo tương đồng | `sentence-transformers/all-MiniLM-L6-v2` | Dùng cho hybrid retrieval và SelfCheckGPT-style consistency |
| `qwen_vl` | Sinh prediction cho HallusionBench image | `Qwen/Qwen2.5-VL-7B-Instruct` | Nhận ảnh thật + câu hỏi; không thay bằng text-only Qwen |

## 2. Phương pháp và giới hạn

1. **FactScore**: tách atomic facts, truy xuất evidence và xác minh từng fact. Khi dùng `retrieval_lexical_fallback`, hệ thống dùng retrieval lexical/heuristic; đây là chế độ dự phòng, không tương đương một triển khai FactScore đầy đủ có verifier neural/LLM.
2. **SelfCheckGPT**: dự án triển khai cách tiếp cận SelfCheckGPT-style (sinh nhiều câu trả lời độc lập và đo bất nhất với câu trả lời gốc). Backend có thể là NLI, embedding hoặc lexical fallback. Phải lưu `num_samples`, temperature và backend trong metadata. Không dùng lặp lại một câu trả lời như nhiều mẫu độc lập.
3. **HHEM-2.1**: đầu vào là cặp premise/evidence và hypothesis/answer; consistency score cao tương ứng nội dung nhất quán, do đó hallucination score được tính bằng `1 - consistency_score`. Model card của HHEM mô tả mô hình tập trung vào tiếng Anh; không xem kết quả tiếng Việt là đã được xác thực tương đương. Nếu dùng CrossEncoder, gọi score theo đúng thứ tự evidence trước, hypothesis sau.
4. **LLM-as-a-Judge**: Qwen2.5-7B-Instruct được hướng dẫn đánh giá bám theo Context và trả JSON schema. Kiểm tra JSON và verdict; không cho mô hình suy diễn bằng kiến thức ngoài khi nhiệm vụ yêu cầu kiểm chứng bằng chứng.
5. **NLI**: `premise = evidence`, `hypothesis = claim`. Ánh xạ `id2label` động; Entailment → Supported, Contradiction → Contradicted, Neutral → Not Supported. Không gộp Neutral vào Contradiction.
6. **HallusionBench image**: cần VLM thật như Qwen2.5-VL. Qwen2.5-7B-Instruct là text-only và không được dùng thay VLM cho mẫu có ảnh.

## 3. Lưu ý ngôn ngữ và chất lượng

- HHEM-2.1 được huấn luyện chủ yếu với dữ liệu tiếng Anh. Cần ghi rõ hạn chế khi đánh giá câu tiếng Việt.
- DeBERTa MNLI model cũng không được mặc định xem là mô hình tiếng Việt chuyên biệt.
- Retrieval lexical phụ thuộc vào độ trùng từ, con số và dấu hiệu ngôn ngữ; dễ sai khi diễn đạt lại hoặc thay đổi ngữ pháp.
- Khi không có đủ bằng chứng, `Uncertain`/`Not Supported` phải được phân biệt phù hợp; không tự gán `Contradicted`.

## 4. Nạp QLoRA adapter sau khi huấn luyện

Notebook 03 lưu adapter và tokenizer tại `models/checkpoints/qwen25_7b_judge_lora/`.

Đặt đường dẫn này trong `models.qwen_judge.lora_adapter_path` của `config/settings.yaml` hoặc thông qua cấu hình ứng dụng. Trên Kaggle Notebook 04, nếu tìm thấy `adapter_config.json` trong cùng đường dẫn, notebook tự cấu hình ModelManager để nạp adapter; nếu không có, notebook thông báo rằng đang đánh giá base Qwen.

Nếu máy Windows không đủ VRAM/RAM, không tải trực tiếp Qwen 7B. Có thể dùng provider tương thích OpenAI qua server model riêng hoặc tiếp tục chạy inference trên Kaggle.
