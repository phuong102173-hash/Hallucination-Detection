# Hướng dẫn Cài đặt trên Windows (INSTALLATION)

## 1. Yêu cầu hệ thống

- Hệ điều hành: Windows 10 / Windows 11 (64-bit).
- Python: **Python 3.11 hoặc 3.12** (dự án đã được kiểm tra cú pháp và test logic trên môi trường Python hiện có; nên dùng Python 3.12 nếu đó là môi trường đã chạy kiểm thử của người dùng).
- Git (để quản lý mã nguồn và đẩy lên GitHub).
- RAM: Tối thiểu 8 GB cho giao diện và các model encoder nhỏ; Qwen2.5-7B-Instruct cần tài nguyên đáng kể hơn. Khuyến nghị GPU NVIDIA có VRAM phù hợp nếu tải Qwen trực tiếp. Nếu máy không đủ tài nguyên, có thể dùng một endpoint OpenAI-compatible chạy Qwen trên máy chủ khác.

---

## 2. Các bước cài đặt

### Bước 1: Tạo môi trường ảo Python

Mở PowerShell tại thư mục gốc dự án `Hallucination_Detection`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Bước 2: Cài đặt thư viện phụ thuộc

```powershell
pip install -r requirements.txt
```

> **Lưu ý về PyTorch GPU (tùy chọn trên máy Windows có card NVIDIA)**:
> Nếu bạn có GPU NVIDIA và CUDA trên Windows, cài bản PyTorch hỗ trợ CUDA từ trang chủ PyTorch trước khi cài `requirements.txt`.

### Bước 3: Cấu hình biến môi trường


Sao chép `.env.example` thành `.env`:

```powershell
Copy-Item .env.example .env
```

Chỉnh sửa `.env` nếu cần:
- `APP_DEVICE=auto` (`cpu` nếu muốn ép chạy CPU).
- `HF_LOCAL_FILES_ONLY=false` để lần đầu tải các mô hình pre-trained từ Hugging Face. Sau khi tải xong, có thể chuyển thành `true` để chỉ dùng file cục bộ.
- Nếu dùng LLM API tương thích OpenAI (vLLM, Ollama, LM Studio):
  ```env
  LLM_PROVIDER=openai_compatible
  LLM_API_BASE=http://localhost:11434/v1
  LLM_API_MODEL=qwen2.5:7b  # dùng đúng tên model đang chạy trong Ollama
  LLM_API_KEY=your_key_if_needed
  ```

---



### Bước 4: Tải các mô hình pre-trained trong ứng dụng

1. Chạy ứng dụng bằng `streamlit run app.py`.
2. Mở trang **Model Management**.
3. Giữ chế độ tải từ Hugging Face nếu đây là lần đầu (checkbox **Chỉ tải từ cache cục bộ** không được chọn).
4. Tải lần lượt các mô hình cần thiết cho phân tích văn bản:
   - `nli`: DeBERTa-v3 NLI.
   - `hhem`: Vectara HHEM-2.1.
   - `embedding`: SentenceTransformer.
   - `qwen_judge`: Qwen2.5-7B-Instruct.
5. Chờ từng mô hình chuyển sang trạng thái `loaded` trước khi chạy phân tích. Qwen2.5-7B-Instruct có dung lượng lớn; nếu máy không đủ bộ nhớ, cấu hình một endpoint OpenAI-compatible và chọn provider tương ứng.
6. Chỉ tải `qwen_vl` khi cần phân tích dữ liệu hình ảnh.

**Không cần chạy Notebook 03, không cần LoRA và không cần train lại mô hình** để sử dụng các phương pháp phát hiện văn bản. FactScore và SelfCheckGPT sẽ chỉ sẵn sàng khi đã có NLI/Embedding hoặc LLM verifier phù hợp.

## 3. Chạy ứng dụng và kiểm thử

### Chạy giao diện Streamlit
```powershell
streamlit run app.py
```
Trình duyệt sẽ mở tại `http://localhost:8501`.

### Chạy bộ kiểm thử tự động
```powershell
python -m pytest -v
```
Bộ test logic chạy không cần GPU hoặc tải model lớn. Một số test giao diện cần cài Streamlit theo `requirements.txt`.
