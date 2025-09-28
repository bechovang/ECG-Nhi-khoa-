## ARDA Fetal ECG Pipeline (aECG ➜ fECG)

English | [Tiếng Việt](#tiếng-việt)

### Overview (English)
This repository contains a complete pipeline to train and evaluate an ARDA-style neural network that reconstructs fetal ECG (fECG) from abdominal ECG (aECG). It includes preprocessing (band-pass + notch filters), attention-mask generation from maternal QRS detection, sequence segmentation, model building (attention + gated GRU reconstruction), training, and visualization.

Key entry point: `main_workflow.py`.

### Project structure
```
ECG-Nhi-khoa-/
  main_workflow.py        # End-to-end training + evaluation + plots
  arda.py                 # (legacy/aux) model components
  pre.py                  # (legacy/aux) preprocessing utilities
  create_segments.py      # (legacy/aux) segmentation utilities
  ground.py               # (legacy/aux) ground-truth helpers
  clean.py                # (legacy/aux) cleaning helpers
  predict.py              # (aux) prediction script (if used separately)
  r01.csv, r04.csv, ...  # Example datasets
  venv/                   # Optional local virtual environment
```

### Requirements
- Python 3.9–3.11 (Windows 10 tested)
- pip (latest recommended)
- CPU is sufficient; GPU is optional

Python packages:
- numpy, pandas, matplotlib, scipy
- tensorflow (2.13–2.15 recommended on Windows)
- ecgdetectors

Install (Windows PowerShell):
```bash
python -m venv venv
./venv/Scripts/Activate.ps1
python -m pip install -U pip
pip install numpy pandas matplotlib scipy tensorflow==2.15.0 ecgdetectors==1.4.0
```

If activation is blocked by execution policy, run PowerShell as Administrator:
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Data
- CSV files like `r01.csv` contain two metadata rows followed by signal columns.
- The loader defines column names explicitly:
  `['Time and date','Direct_1','Abdomen_1','Abdomen_2','Abdomen_3','Abdomen_4','EDF Annotations']`
- `main_workflow.py` uses `Abdomen_1` as input aECG and `Direct_1` as fECG reference.

### Quickstart
1) Place a CSV (e.g., `r01.csv`) in the project root.
2) Install dependencies (see above) and activate the virtual environment.
3) Run training and evaluation:
```bash
python main_workflow.py
```
You will see training logs and then plots showing input aECG, ground-truth fECG, reconstructed fECG, and predicted attention regions.

### Configuration knobs (in `main_workflow.py`)
- `DATA_FILE`: input CSV filename (default `r01.csv`)
- `FS`: sampling rate (default 1000 Hz)
- `SEQ_LEN`: segment length (default 1024)
- `EPOCHS`, `BATCH_SIZE`: training settings

### Troubleshooting
- Import warnings (matplotlib/tensorflow/ecgdetectors): ensure the virtual environment is activated and packages are installed.
- ValueError reshape / empty batch: fixed by evaluating on `X_train[-1:]` (code already updated).
- Keras warning “input ran out of data”: happens with very small datasets; it is a warning printed at the end of training. Consider lowering `batch_size`, `validation_split`, or repeating the dataset if you switch to `tf.data`.
- TensorFlow CPU performance messages: informational only. GPU is optional.
- Memory errors: lower `BATCH_SIZE` or `SEQ_LEN`.

### Reproducibility
You can make runs more deterministic by setting seeds at the start of `main_workflow.py`:
```python
import os, random, numpy as np, tensorflow as tf
os.environ["PYTHONHASHSEED"] = "0"
random.seed(0)
np.random.seed(0)
tf.random.set_seed(0)
```

### License
Add your license here (e.g., MIT). If unspecified, the code is provided as-is.

---

### Tiếng Việt
Kho lưu trữ này cung cấp một quy trình đầy đủ để huấn luyện và đánh giá mô hình ARDA nhằm tái tạo fECG (điện tâm đồ thai) từ aECG (điện tâm đồ bụng). Quy trình gồm tiền xử lý (lọc thông dải + khử nhiễu lưới), tạo mặt nạ chú ý từ phát hiện mQRS, phân đoạn chuỗi, xây dựng mô hình (nhánh chú ý + GRU có cổng), huấn luyện và trực quan hóa.

Tập tin chính: `main_workflow.py`.

#### Cấu trúc dự án
Xem cây thư mục ở phần trên. Các file `arda.py`, `pre.py`, `create_segments.py`, `ground.py`, `clean.py` là tiện ích/di sản; luồng chính nằm trong `main_workflow.py`.

#### Yêu cầu
- Python 3.9–3.11 (đã thử trên Windows 10)
- pip mới nhất khuyến nghị
- Dùng CPU là đủ; GPU tùy chọn

Gói Python cần cài:
- numpy, pandas, matplotlib, scipy
- tensorflow (khuyến nghị 2.13–2.15 trên Windows)
- ecgdetectors

Cài đặt (PowerShell Windows):
```bash
python -m venv venv
./venv/Scripts/Activate.ps1
python -m pip install -U pip
pip install numpy pandas matplotlib scipy tensorflow==2.15.0 ecgdetectors==1.4.0
```

Nếu gặp lỗi do Execution Policy, mở PowerShell với quyền Admin và chạy:
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### Dữ liệu
- File CSV như `r01.csv` có 2 dòng metadata đầu; sau đó là các cột tín hiệu.
- Trình tải dữ liệu gán tên cột cố định:
  `['Time and date','Direct_1','Abdomen_1','Abdomen_2','Abdomen_3','Abdomen_4','EDF Annotations']`
- `main_workflow.py` dùng `Abdomen_1` làm aECG đầu vào và `Direct_1` làm fECG tham chiếu.

#### Bắt đầu nhanh
1) Đặt file CSV (vd `r01.csv`) ở thư mục gốc dự án.
2) Cài đặt phụ thuộc và kích hoạt môi trường ảo.
3) Chạy huấn luyện và đánh giá:
```bash
python main_workflow.py
```
Bạn sẽ thấy log huấn luyện và các biểu đồ: aECG đầu vào, fECG thực, fECG tái tạo và vùng chú ý dự đoán.

#### Tham số cấu hình (trong `main_workflow.py`)
- `DATA_FILE`: tên file CSV (mặc định `r01.csv`)
- `FS`: tần số lấy mẫu (mặc định 1000 Hz)
- `SEQ_LEN`: độ dài đoạn (mặc định 1024)
- `EPOCHS`, `BATCH_SIZE`: tham số huấn luyện

#### Khắc phục sự cố
- Cảnh báo import (matplotlib/tensorflow/ecgdetectors): hãy kích hoạt venv và cài đặt đủ gói.
- Lỗi reshape / batch rỗng: đã sửa bằng cách dự đoán trên `X_train[-1:]`.
- Cảnh báo “input ran out of data” của Keras: xảy ra với tập rất nhỏ; cân nhắc giảm `batch_size`, `validation_split`, hoặc dùng `tf.data` với `.repeat()` nếu chuyển sang pipeline dạng dataset.
- Thông báo hiệu năng TensorFlow CPU: chỉ mang tính thông tin.
- Tràn bộ nhớ: giảm `BATCH_SIZE` hoặc `SEQ_LEN`.

#### Tái lập kết quả
Để tăng tính tái lập, có thể đặt hạt giống (seed) ở đầu file như ví dụ trong phần tiếng Anh.

#### Giấy phép
Thêm giấy phép phù hợp (vd MIT). Nếu chưa chỉ định, mã nguồn được cung cấp như hiện trạng.


