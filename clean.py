import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Tải dữ liệu từ file CSV, bỏ qua 2 dòng đầu tiên
try:
    df = pd.read_csv('r01.csv', skiprows=2)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file r01.csv. Hãy đảm bảo file nằm cùng thư mục với mã nguồn.")
    exit()

# Lấy các cột tín hiệu quan trọng
# Đầu vào X: Tín hiệu bụng 1 (có thể thử các kênh khác hoặc kết hợp chúng)
abdominal_signal_raw = df["'Abdomen_1'"].to_numpy()

# Đầu ra Y (Ground Truth): Tín hiệu fECG thu trực tiếp
fecg_direct_raw = df["'Direct_1'"].to_numpy()

# Giải phóng bộ nhớ không cần thiết
del df

print(f"Đã tải thành công {len(abdominal_signal_raw)} mẫu dữ liệu.")