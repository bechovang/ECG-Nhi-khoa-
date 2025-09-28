# ==============================================================================
# FILE: run_preprocessing_on_real_data.py
# MÔ TẢ: Áp dụng các phương pháp tiền xử lý kinh điển (lọc nhiễu)
#        trên dữ liệu thực tế từ file r01.csv.
# ==============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch
import os

# --- PHẦN 1: TẢI VÀ CHUẨN BỊ DỮ LIỆU THỰC TẾ ---
print("--- Bước 1: Đang tải dữ liệu từ file r01.csv... ---")

# Các tham số cố định cho bộ dữ liệu này
DATA_FILE = 'r01.csv'
FS = 1000  # Tần số lấy mẫu là 1000Hz (vì các mẫu cách nhau 0.001s)

# Kiểm tra xem file có tồn tại không
if not os.path.exists(DATA_FILE):
    print(f"LỖI: Không tìm thấy file {DATA_FILE}. Hãy đảm bảo file nằm cùng thư mục với mã nguồn.")
else:
    # Định nghĩa tên cột một cách thủ công để đọc file CSV cho đúng
    column_names = ['Time and date', 'Direct_1', 'Abdomen_1', 'Abdomen_2', 'Abdomen_3', 'Abdomen_4', 'EDF Annotations']
    df = pd.read_csv(DATA_FILE, skiprows=2, header=None, names=column_names)

    # Lấy tín hiệu bụng thô (chưa qua xử lý)
    raw_aecg_signal = df["Abdomen_1"].to_numpy()
    
    # Tạo một vector thời gian tương ứng với dữ liệu
    t = np.arange(len(raw_aecg_signal)) / FS
    
    print(f"Đã tải thành công {len(raw_aecg_signal)} mẫu dữ liệu.")

    # Trực quan hóa tín hiệu gốc từ file
    plt.figure(figsize=(15, 6))
    plt.plot(t, raw_aecg_signal)
    plt.title("Tín hiệu Bụng Thô ban đầu (từ r01.csv)")
    plt.xlabel("Thời gian (s)")
    plt.ylabel("Biên độ (uV)")
    plt.grid(True)
    plt.show()

    # --- PHẦN 2: CÁC HÀM LỌC TÍN HIỆU ---
    # (Các hàm này giữ nguyên như trong hướng dẫn)

    def remove_baseline_wander(signal, cutoff_freq, fs):
        nyquist = 0.5 * fs
        normal_cutoff = cutoff_freq / nyquist
        b, a = butter(4, normal_cutoff, btype='high', analog=False)
        filtered_signal = filtfilt(b, a, signal)
        return filtered_signal

    def remove_powerline_noise(signal, notch_freq, quality_factor, fs):
        nyquist = 0.5 * fs
        freq = notch_freq / nyquist
        b, a = iirnotch(freq, quality_factor)
        filtered_signal = filtfilt(b, a, signal)
        return filtered_signal

    def remove_high_freq_noise(signal, cutoff_freq, fs):
        nyquist = 0.5 * fs
        normal_cutoff = cutoff_freq / nyquist
        b, a = butter(4, normal_cutoff, btype='low', analog=False)
        filtered_signal = filtfilt(b, a, signal)
        return filtered_signal
        
    def preprocess_ecg_pipeline_combined(signal, fs):
        # Lọc thông dải
        nyquist = 0.5 * fs
        low_cut = 0.5 / nyquist
        high_cut = 100 / nyquist
        b_band, a_band = butter(2, [low_cut, high_cut], btype='band')
        signal_bandpassed = filtfilt(b_band, a_band, signal)
        
        # Lọc nhiễu 50Hz
        notch_freq = 50
        quality_factor = 30
        b_notch, a_notch = iirnotch(notch_freq / nyquist, quality_factor)
        final_signal = filtfilt(b_notch, a_notch, signal_bandpassed)
        return final_signal

    # --- PHẦN 3: ÁP DỤNG VÀ TRỰC QUAN HÓA TỪNG BƯỚC ---

    # Áp dụng lần lượt các bộ lọc
    print("\n--- Đang áp dụng các bộ lọc từng bước... ---")
    signal_no_baseline = remove_baseline_wander(raw_aecg_signal, cutoff_freq=0.5, fs=FS)
    signal_no_pl = remove_powerline_noise(signal_no_baseline, notch_freq=50, quality_factor=30, fs=FS)
    clean_signal_stepwise = remove_high_freq_noise(signal_no_pl, cutoff_freq=100, fs=FS)

    # Áp dụng quy trình tổng hợp
    print("\n--- Đang áp dụng quy trình tổng hợp... ---")
    final_clean_signal_combined = preprocess_ecg_pipeline_combined(raw_aecg_signal, fs=FS)

    # --- PHẦN 4: HIỂN THỊ KẾT QUẢ SO SÁNH CUỐI CÙNG ---

    print("\n--- Đang vẽ biểu đồ kết quả so sánh ---")
    
    # Chỉ vẽ 5 giây đầu tiên để biểu đồ rõ ràng hơn
    display_duration = 5 # giây
    display_samples = int(display_duration * FS)

    plt.figure(figsize=(18, 12))

    # Tín hiệu thô ban đầu
    plt.subplot(3, 1, 1)
    plt.plot(t[:display_samples], raw_aecg_signal[:display_samples], color='blue')
    plt.title(f"1. Tín hiệu Bụng Thô (từ r01.csv) - {display_duration} giây đầu")
    plt.ylabel("Biên độ (uV)")
    plt.grid(True)

    # Tín hiệu sau khi lọc từng bước
    plt.subplot(3, 1, 2)
    plt.plot(t[:display_samples], clean_signal_stepwise[:display_samples], color='orange')
    plt.title(f"2. Tín hiệu Sau Khi Lọc Từng Bước (HPF -> Notch -> LPF) - {display_duration} giây đầu")
    plt.ylabel("Biên độ (uV)")
    plt.grid(True)

    # Tín hiệu sau khi dùng quy trình tổng hợp
    plt.subplot(3, 1, 3)
    plt.plot(t[:display_samples], final_clean_signal_combined[:display_samples], color='purple')
    plt.title(f"3. Tín hiệu Sau Khi Dùng Quy trình Tổng hợp (Bandpass -> Notch) - {display_duration} giây đầu")
    plt.xlabel("Thời gian (s)")
    plt.ylabel("Biên độ (uV)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()
    
    print("\n--- Hoàn tất! ---")