## Maintenance and Development Guide | Hướng dẫn Bảo trì và Phát triển

English | [Tiếng Việt](#tiếng-việt)

### Scope (English)
This document describes how to maintain, extend, and troubleshoot the ARDA fetal ECG pipeline. It focuses on code organization, dependencies, testing, performance, data handling, and release hygiene.

### Code organization
- Single entry point: `main_workflow.py` (preferred for end-to-end runs)
- Legacy/aux modules: `arda.py`, `pre.py`, `create_segments.py`, `ground.py`, `clean.py`, `predict.py`
- Keep all model and preprocessing changes primarily in `main_workflow.py` to avoid drift with legacy helpers unless you actively refactor them.

### Dependencies
- Python 3.9–3.11
- Pin critical deps for reproducibility:
  - tensorflow==2.15.0 (Windows-friendly)
  - ecgdetectors==1.4.0
  - numpy, pandas, matplotlib, scipy (pin as needed)

Recommended workflow:
```bash
python -m venv venv
./venv/Scripts/Activate.ps1  # Windows PowerShell
python -m pip install -U pip
pip install -r requirements.txt  # optional: create and maintain this file
```

If you create `requirements.txt`, remember to keep it synchronized after adding/removing packages.

### Data contracts
- CSV reader in `load_and_prepare_data` uses explicit column names:
  `['Time and date','Direct_1','Abdomen_1','Abdomen_2','Abdomen_3','Abdomen_4','EDF Annotations']`
- Any change to upstream CSV format must be mirrored here. If multiple datasets differ, add a dataset config switch or auto-detect columns with robust fallbacks.

### Model evolution
- Current model: attention UNet-like conv stack + gated GRU encoder-decoder with dual outputs (`fecg_output` regression, `attention_output` sigmoid).
- Safe extension points:
  - Adjust GRU sizes, add dropout, try bidirectional RNNs
  - Replace `adam` with `adamw`, tune loss weights
  - Add residuals to attention branch
  - Experiment with `tfa.optimizers` and mixed precision if GPU is used

When changing outputs or shapes, update the training targets and plotting logic accordingly.

### Training settings
- Defaults: `SEQ_LEN=1024`, `EPOCHS=25`, `BATCH_SIZE=32`, `validation_split=0.1`.
- For small datasets, reduce `BATCH_SIZE` (e.g., 8) and/or increase `validation_split` carefully. Avoid a validation split that leaves <1 batch.
- If switching to `tf.data`, ensure the dataset `.repeat()`s appropriately to avoid “input ran out of data” warnings.

### Evaluation and plotting
- Evaluation uses `X_train[-1:]` to ensure correct input shape and avoid empty batches.
- If adding a separate test set, keep the segmentation (`create_segments`) logic identical to training to guarantee shape consistency.

### Testing
- Add light sanity tests:
  - Loader returns two non-empty numpy arrays
  - Preprocessing preserves length and finite values
  - Segmentation outputs shapes `(N, SEQ_LEN, 1)`
  - Model builds and a forward pass works on a tiny batch

### Performance tips
- On CPU: lower `BATCH_SIZE`, reduce GRU units or sequence length
- On GPU: enable mixed precision where supported
```python
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')
```
Adjust output dtypes and loss scaling as necessary.

### Logging and Reproducibility
- Set seeds for NumPy and TensorFlow for more stable experiments
- Keep a `runs/` folder with `config.json`, `history.csv`, and plots per run

### Release hygiene
- Pre-commit checks: lint, format, basic unit tests
- Update `README.md` for user-facing changes
- Update `MAINTAIN.md` when changing data contracts or architecture

---

### Tiếng Việt
Tài liệu này hướng dẫn bảo trì, mở rộng và xử lý sự cố cho pipeline ARDA fECG. Tập trung vào tổ chức mã, phụ thuộc, kiểm thử, hiệu năng, xử lý dữ liệu và quy trình phát hành.

#### Tổ chức mã
- Điểm vào chính: `main_workflow.py` (khuyến nghị cho chạy end-to-end)
- Mô-đun di sản/phụ trợ: `arda.py`, `pre.py`, `create_segments.py`, `ground.py`, `clean.py`, `predict.py`
- Nên đặt thay đổi tiền xử lý và mô hình ở `main_workflow.py` để tránh lệch với các file phụ, trừ khi bạn chủ động tái cấu trúc.

#### Phụ thuộc
- Python 3.9–3.11
- Cố định phiên bản để tái lập:
  - tensorflow==2.15.0 (thân thiện Windows)
  - ecgdetectors==1.4.0
  - numpy, pandas, matplotlib, scipy (cố định khi cần)

Quy trình khuyến nghị:
```bash
python -m venv venv
./venv/Scripts/Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

Nếu dùng `requirements.txt`, hãy cập nhật mỗi khi thêm/bớt gói.

#### Hợp đồng dữ liệu
- Trình đọc CSV trong `load_and_prepare_data` gán tên cột cố định như trên.
- Khi định dạng CSV thay đổi, cần sửa tương ứng. Nếu có nhiều nguồn, thêm cấu hình dataset hoặc tự động phát hiện cột với phương án dự phòng.

#### Tiến hóa mô hình
- Mô hình hiện tại: nhánh chú ý kiểu UNet + GRU mã hóa/giải mã có cổng với hai đầu ra (`fecg_output` hồi quy, `attention_output` sigmoid).
- Điểm mở rộng an toàn:
  - Điều chỉnh kích thước GRU, thêm dropout, dùng RNN hai chiều
  - Thay `adam` bằng `adamw`, tinh chỉnh trọng số loss
  - Thêm residual cho nhánh chú ý
  - Dùng `tfa.optimizers`, mixed precision nếu có GPU

Khi thay đổi số đầu ra/hình dạng, cập nhật mục tiêu huấn luyện và phần vẽ biểu đồ tương ứng.

#### Thiết lập huấn luyện
- Mặc định: `SEQ_LEN=1024`, `EPOCHS=25`, `BATCH_SIZE=32`, `validation_split=0.1`.
- Với tập nhỏ, giảm `BATCH_SIZE` (vd 8) và cân nhắc `validation_split`. Tránh để validation còn <1 batch.
- Nếu chuyển sang `tf.data`, nhớ `.repeat()` phù hợp để tránh cảnh báo “input ran out of data”.

#### Đánh giá và vẽ biểu đồ
- Dùng `X_train[-1:]` để đảm bảo kích thước đầu vào hợp lệ, tránh batch rỗng.
- Nếu thêm tập test riêng, giữ logic phân đoạn giống y như huấn luyện để đảm bảo kích thước nhất quán.

#### Kiểm thử
- Thêm các kiểm thử đơn giản:
  - Loader trả về 2 mảng numpy không rỗng
  - Tiền xử lý giữ nguyên độ dài và giá trị hữu hạn
  - Phân đoạn có dạng `(N, SEQ_LEN, 1)`
  - Mô hình build và chạy forward trên batch nhỏ

#### Hiệu năng
- Trên CPU: giảm `BATCH_SIZE`, giảm số unit GRU hoặc `SEQ_LEN`
- Trên GPU: bật mixed precision (khi phù hợp) như ví dụ phần tiếng Anh

#### Ghi log và tái lập
- Đặt seed cho NumPy và TensorFlow
- Tạo thư mục `runs/` lưu `config.json`, `history.csv`, và các biểu đồ cho mỗi lần chạy

#### Quy trình phát hành
- Kiểm tra trước khi commit: lint, format, unit test cơ bản
- Cập nhật `README.md` cho thay đổi hướng người dùng
- Cập nhật `MAINTAIN.md` khi thay đổi hợp đồng dữ liệu hoặc kiến trúc


