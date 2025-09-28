# Cài đặt thư viện phát hiện QRS: pip install py-ecg-detectors
from ecgdetectors import Detectors

def generate_attention_mask(signal, fs):
    """
    Sử dụng thuật toán Pan-Tompkins để phát hiện đỉnh mQRS và tạo mặt nạ chú ý.
    """
    detectors = Detectors(fs)
    # Tìm các đỉnh R trong tín hiệu bụng (chủ yếu là của mẹ)
    r_peaks = detectors.pan_tompkins_detector(signal)
    
    # Tạo một mặt nạ rỗng
    mask = np.zeros_like(signal)
    
    # Đánh dấu 1 tại các vị trí có mQRS (trong một cửa sổ nhỏ quanh đỉnh R)
    window_size = int(0.08 * fs) # Cửa sổ 80ms quanh đỉnh
    for r in r_peaks:
        start = max(0, r - window_size // 2)
        end = min(len(signal), r + window_size // 2)
        mask[start:end] = 1
        
    return mask

# Tạo mặt nạ chú ý từ tín hiệu bụng đã được lọc
maternal_qrs_mask = generate_attention_mask(aecg_clean, fs)

# Trực quan hóa để kiểm tra mặt nạ
plt.figure(figsize=(15, 5))
plt.title("Tín hiệu Bụng và Mặt nạ Chú ý (Vị trí mQRS)")
plt.plot(aecg_clean[:3000], label='Tín hiệu Bụng Đã lọc')
plt.fill_between(np.arange(3000), 0, 1, where=maternal_qrs_mask[:3000] > 0.5, 
                 color='red', alpha=0.3, transform=plt.gca().get_xaxis_transform(), 
                 label='Vùng mQRS được phát hiện')
plt.legend()
plt.grid(True)
plt.show()