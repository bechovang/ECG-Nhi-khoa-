# Chọn một đoạn dữ liệu để kiểm tra (không nằm trong tập huấn luyện)
start_idx = len(X_train) * 512 + 2000 # Lấy một đoạn ở cuối file
test_input_signal = aecg_final[start_idx : start_idx + seq_len]
ground_truth_fecg = fecg_final[start_idx : start_idx + seq_len]

# Reshape để dự đoán
test_input_reshaped = test_input_signal.reshape(1, seq_len, 1)

# Thực hiện dự đoán
predicted_fecg_segment, predicted_attention_mask = arda_model.predict(test_input_reshaped)

# Loại bỏ các chiều không cần thiết
predicted_fecg_segment = predicted_fecg_segment.squeeze()
predicted_attention_mask = predicted_attention_mask.squeeze()

# --- Trực quan hóa kết quả cuối cùng ---
plt.figure(figsize=(18, 14))
time_axis = np.arange(seq_len) / fs

# 1. Tín hiệu bụng đầu vào của mô hình
plt.subplot(4, 1, 1)
plt.title("1. Tín hiệu Bụng Đầu vào (Đã lọc & Chuẩn hóa)", fontsize=14)
plt.plot(time_axis, test_input_signal, label='aECG Input')
plt.fill_between(time_axis, -1, 1, where=predicted_attention_mask > 0.5, 
                 color='red', alpha=0.3, transform=plt.gca().get_yaxis_transform(), 
                 label='Vùng mQRS Dự đoán bởi Nhánh Chú ý')
plt.legend(loc='upper right')
plt.grid(True)

# 2. Tín hiệu fECG gốc (Ground Truth)
plt.subplot(4, 1, 2)
plt.title("2. Ground Truth: Tín hiệu fECG Thu trực tiếp (Đã lọc & Chuẩn hóa)", fontsize=14)
plt.plot(time_axis, ground_truth_fecg, color='green', label='fECG thực tế (Direct_1)')
plt.legend(loc='upper right')
plt.grid(True)

# 3. Tín hiệu fECG được tái tạo bởi mô hình ARDA
plt.subplot(4, 1, 3)
plt.title("3. Kết quả: Tín hiệu fECG được Tái tạo bởi Mô hình ARDA", fontsize=14)
plt.plot(time_axis, predicted_fecg_segment, color='purple', label='fECG dự đoán')
plt.legend(loc='upper right')
plt.grid(True)

# 4. So sánh chồng lấp
plt.subplot(4, 1, 4)
plt.title("4. So sánh Chồng lấp giữa Ground Truth và Dự đoán", fontsize=14)
plt.plot(time_axis, ground_truth_fecg, color='green', label='fECG thực tế', alpha=0.7)
plt.plot(time_axis, predicted_fecg_segment, color='purple', label='fECG dự đoán', linestyle='--')
plt.xlabel("Thời gian (s)", fontsize=12)
plt.legend(loc='upper right')
plt.grid(True)

plt.tight_layout()
plt.show()