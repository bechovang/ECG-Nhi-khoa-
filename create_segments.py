def create_segments(X, Y1, Y2, seq_len=1024, step=512):
    """
    Hàm để cắt chuỗi tín hiệu dài thành các đoạn nhỏ hơn.
    X: Tín hiệu bụng (input)
    Y1: Tín hiệu fECG (target 1)
    Y2: Mặt nạ chú ý (target 2)
    """
    X_segments, Y1_segments, Y2_segments = [], [], []
    
    for i in range(0, len(X) - seq_len, step):
        X_segments.append(X[i : i + seq_len])
        Y1_segments.append(Y1[i : i + seq_len])
        Y2_segments.append(Y2[i : i + seq_len])
        
    # Reshape cho Keras: (samples, timesteps, features)
    X_out = np.array(X_segments)[..., np.newaxis]
    Y1_out = np.array(Y1_segments)[..., np.newaxis]
    Y2_out = np.array(Y2_segments)[..., np.newaxis]
    
    return X_out, Y1_out, Y2_out

# Độ dài mỗi đoạn
seq_len = 1024

# Chuẩn hóa biên độ tín hiệu về khoảng [-1, 1] để học tốt hơn
aecg_final = aecg_clean / np.max(np.abs(aecg_clean))
fecg_final = fecg_clean / np.max(np.abs(fecg_clean))

# Phân đoạn dữ liệu
X_train, Y_train_fecg, Y_train_attention = create_segments(
    aecg_final, fecg_final, maternal_qrs_mask, seq_len=seq_len
)

print("Dữ liệu đã được phân đoạn:")
print("Shape của X_train:", X_train.shape)
print("Shape của Y_train_fecg:", Y_train_fecg.shape)
print("Shape của Y_train_attention:", Y_train_attention.shape)