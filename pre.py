from scipy.signal import butter, filtfilt, iirnotch

def preprocess_ecg_pipeline(signal, fs=1000): # Dữ liệu này có tần số 1000Hz (1ms)
    """
    Quy trình tiền xử lý ECG hoàn chỉnh: Lọc thông dải và lọc nhiễu lưới điện.
    """
    # 1. Lọc thông dải (Band-pass) để giữ lại tần số ECG [0.5Hz, 150Hz]
    nyquist = 0.5 * fs
    low_cut = 0.5 / nyquist
    high_cut = 150 / nyquist
    b, a = butter(2, [low_cut, high_cut], btype='band')
    signal_bandpassed = filtfilt(b, a, signal)
    
    # 2. Lọc bỏ nhiễu lưới điện (50Hz)
    notch_freq = 50.0
    quality_factor = 30.0
    b_notch, a_notch = iirnotch(notch_freq / nyquist, quality_factor)
    final_signal = filtfilt(b_notch, a_notch, signal_bandpassed)
    
    return final_signal

# Tần số lấy mẫu là 1000Hz (vì khoảng cách giữa các mẫu là 0.001s)
fs = 1000 

# Áp dụng tiền xử lý cho cả tín hiệu bụng và tín hiệu fECG trực tiếp
aecg_clean = preprocess_ecg_pipeline(abdominal_signal_raw, fs)
fecg_clean = preprocess_ecg_pipeline(fecg_direct_raw, fs)

# Trực quan hóa để kiểm tra
plt.figure(figsize=(15, 8))
plt.subplot(2, 1, 1)
plt.title("Tín hiệu Bụng Trước và Sau khi Lọc")
plt.plot(abdominal_signal_raw[:3000], label='Thô', alpha=0.7)
plt.plot(aecg_clean[:3000], label='Đã lọc', color='red')
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.title("Tín hiệu fECG Trực tiếp Trước và Sau khi Lọc")
plt.plot(fecg_direct_raw[:3000], label='Thô', alpha=0.7)
plt.plot(fecg_clean[:3000], label='Đã lọc', color='green')
plt.xlabel("Mẫu")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()