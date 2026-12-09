# Hướng dẫn Cài đặt trên Windows (INSTALLATION)

## 1. Yêu cầu hệ thống

- Hệ điều hành: Windows 10 / Windows 11 (64-bit).
- Python: **Python 3.11 hoặc 3.12** (dự án đã được kiểm tra cú pháp và test logic trên môi trường Python hiện có; nên dùng Python 3.12 nếu đó là môi trường đã chạy kiểm thử của người dùng).
- Git (để quản lý mã nguồn và đẩy lên GitHub).
- RAM: Tối thiểu 8 GB cho chế độ chạy giao diện, FactScore retrieval-lexical và SelfCheckGPT với API/samples; khuyến nghị GPU NVIDIA (>= 16 GB VRAM trên Kaggle hoặc máy trạm) nếu chạy cục bộ Qwen2.5-7B-Instruct.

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
- `HF_LOCAL_FILES_ONLY=true` (đặt `false` nếu muốn cho phép tải model trực tiếp từ Hugging Face khi có mạng).
- Nếu dùng LLM API tương thích OpenAI (vLLM, Ollama, LM Studio):
  ```env
  LLM_PROVIDER=openai_compatible
  LLM_API_BASE=http://localhost:8000/v1
  LLM_API_MODEL=Qwen/Qwen2.5-7B-Instruct
  LLM_API_KEY=your_key_if_needed
  ```

---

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
