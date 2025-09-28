# ==============================================================================
# FILE: main_workflow.py (PHIÊN BẢN SỬA LỖI)
# MÔ TẢ: Quy trình hoàn chỉnh để huấn luyện và đánh giá mô hình ARDA
#        trên dữ liệu ECG thai nhi từ file r01.csv.
# ==============================================================================

# --- PHẦN 1: IMPORT CÁC THƯ VIỆN CẦN THIẾT ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy.signal import butter, filtfilt, iirnotch
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense, Conv1D, MaxPooling1D, UpSampling1D, Multiply, Lambda
from ecgdetectors import Detectors
import os

# --- PHẦN 2: CÁC HÀM CHỨC NĂNG (Tổ chức lại từ các file riêng lẻ) ---

def load_and_prepare_data(file_path):
    """Tải và chuẩn bị dữ liệu từ file CSV."""
    print(f"--- Đang tải dữ liệu từ {file_path}... ---")
    if not os.path.exists(file_path):
        print(f"LỖI: Không tìm thấy file {file_path}. Vui lòng kiểm tra lại đường dẫn.")
        return None, None
        
    try:
        # === DÒNG SỬA LỖI: Chỉ định tên cột một cách thủ công ===
        # Định nghĩa tên cột dựa trên cấu trúc file của bạn
        column_names = ['Time and date', 'Direct_1', 'Abdomen_1', 'Abdomen_2', 'Abdomen_3', 'Abdomen_4', 'EDF Annotations']
        
        # Đọc file CSV, bỏ qua 2 dòng metadata đầu, và không dùng dòng nào làm header
        # Sau đó gán tên cột mà chúng ta đã định nghĩa
        df = pd.read_csv(file_path, skiprows=2, header=None, names=column_names)
        # ==========================================================

        # === DÒNG SỬA LỖI: Truy cập cột bằng tên đã được gán ===
        abdominal_signal = df["Abdomen_1"].to_numpy()
        fecg_direct_signal = df["Direct_1"].to_numpy()
        # =====================================================

        print(f"Đã tải thành công {len(abdominal_signal)} mẫu dữ liệu.")
        return abdominal_signal, fecg_direct_signal
    except KeyError as e:
        print(f"LỖI KEYERROR: Không tìm thấy cột {e}. Hãy kiểm tra lại tên cột trong file CSV.")
        print(f"Các cột hiện có là: {df.columns.to_list()}")
        return None, None
    except Exception as e:
        print(f"Đã xảy ra lỗi khi đọc file CSV: {e}")
        return None, None


def preprocess_ecg_pipeline(signal, fs=1000):
    """Quy trình tiền xử lý ECG: Lọc thông dải và lọc nhiễu lưới điện."""
    print("Đang thực hiện tiền xử lý tín hiệu (lọc nhiễu)...")
    nyquist = 0.5 * fs
    low_cut = 0.5 / nyquist
    high_cut = 150 / nyquist
    b, a = butter(2, [low_cut, high_cut], btype='band')
    signal_bandpassed = filtfilt(b, a, signal)
    
    notch_freq = 50.0
    quality_factor = 30.0
    b_notch, a_notch = iirnotch(notch_freq / nyquist, quality_factor)
    final_signal = filtfilt(b_notch, a_notch, signal_bandpassed)
    print("Tiền xử lý hoàn tất.")
    return final_signal

def generate_attention_mask(signal, fs):
    """Sử dụng thuật toán Pan-Tompkins để phát hiện đỉnh mQRS và tạo mặt nạ chú ý."""
    print("Đang tạo mặt nạ chú ý (phát hiện mQRS)...")
    detectors = Detectors(fs)
    r_peaks = detectors.pan_tompkins_detector(signal)
    
    mask = np.zeros_like(signal)
    window_size = int(0.08 * fs)  # 80ms window
    for r in r_peaks:
        start = max(0, r - window_size // 2)
        end = min(len(signal), r + window_size // 2)
        mask[start:end] = 1
    print("Tạo mặt nạ chú ý hoàn tất.")
    return mask

def create_segments(X, Y1, Y2, seq_len=1024, step=512):
    """Cắt chuỗi tín hiệu dài thành các đoạn nhỏ hơn để huấn luyện."""
    print("Đang phân đoạn dữ liệu...")
    X_segments, Y1_segments, Y2_segments = [], [], []
    
    for i in range(0, len(X) - seq_len, step):
        X_segments.append(X[i : i + seq_len])
        Y1_segments.append(Y1[i : i + seq_len])
        Y2_segments.append(Y2[i : i + seq_len])
        
    X_out = np.array(X_segments)[..., np.newaxis]
    Y1_out = np.array(Y1_segments)[..., np.newaxis]
    Y2_out = np.array(Y2_segments)[..., np.newaxis]
    
    print(f"Đã tạo {len(X_out)} đoạn dữ liệu để huấn luyện.")
    return X_out, Y1_out, Y2_out

def build_arda_model(seq_len):
    """Xây dựng kiến trúc mô hình ARDA."""
    print("Đang xây dựng kiến trúc mô hình ARDA...")
    input_signal = Input(shape=(seq_len, 1), name='input_aecg')

    # Nhánh Chú ý (Attention Branch)
    conv1 = Conv1D(16, 7, activation='relu', padding='same')(input_signal)
    pool1 = MaxPooling1D(2)(conv1)
    conv2 = Conv1D(32, 5, activation='relu', padding='same')(pool1)
    pool2 = MaxPooling1D(2)(conv2)
    up1 = UpSampling1D(2)(pool2)
    conv3 = Conv1D(16, 5, activation='relu', padding='same')(up1)
    up2 = UpSampling1D(2)(conv3)
    attention_output = Conv1D(1, 7, activation='sigmoid', padding='same', name='attention_output')(up2)

    # Nhánh Tái tạo (Reconstruction Branch)
    encoded = GRU(64, return_sequences=True)(input_signal)
    encoded = GRU(32, return_sequences=True)(encoded)

    # Cơ chế Cổng hóa
    inverted_attention = Lambda(lambda x: 1.0 - x)(attention_output)
    gated_encoded = Multiply()([encoded, inverted_attention])

    decoded = GRU(32, return_sequences=True)(gated_encoded)
    decoded = GRU(64, return_sequences=True)(decoded)
    fecg_output = Dense(1, activation='linear', name='fecg_output')(decoded)

    model = Model(inputs=input_signal, outputs=[fecg_output, attention_output])
    
    losses = {'fecg_output': 'mean_squared_error', 'attention_output': 'binary_crossentropy'}
    loss_weights = {'fecg_output': 1.0, 'attention_output': 0.5}

    model.compile(optimizer='adam', loss=losses, loss_weights=loss_weights)
    print("Xây dựng mô hình hoàn tất.")
    return model

# --- PHẦN 3: THỰC THI QUY TRÌNH CHÍNH ---

if __name__ == "__main__":
    # --- CÁC THAM SỐ CÓ THỂ THAY ĐỔI ---
    DATA_FILE = 'r01.csv'
    FS = 1000  # Tần số lấy mẫu (Hz)
    SEQ_LEN = 1024  # Độ dài mỗi đoạn tín hiệu
    EPOCHS = 25  # Số lần lặp lại việc huấn luyện trên toàn bộ dữ liệu
    BATCH_SIZE = 32 # Số lượng đoạn tín hiệu xử lý trong một lần cập nhật trọng số
    
    # 1. Tải dữ liệu
    abdominal_raw, fecg_direct_raw = load_and_prepare_data(DATA_FILE)
    
    if abdominal_raw is not None and fecg_direct_raw is not None:
        # 2. Tiền xử lý
        aecg_clean = preprocess_ecg_pipeline(abdominal_raw, fs=FS)
        fecg_clean = preprocess_ecg_pipeline(fecg_direct_raw, fs=FS)
        
        # 3. Tạo Ground Truth cho Nhánh Chú ý
        maternal_qrs_mask = generate_attention_mask(aecg_clean, fs=FS)
        
        # 4. Chuẩn bị và Phân đoạn Dữ liệu
        aecg_final = aecg_clean / np.max(np.abs(aecg_clean))
        fecg_final = fecg_clean / np.max(np.abs(fecg_clean))
        
        X_train, Y_train_fecg, Y_train_attention = create_segments(
            aecg_final, fecg_final, maternal_qrs_mask, seq_len=SEQ_LEN
        )
        
        # 5. Xây dựng và Huấn luyện Mô hình
        arda_model = build_arda_model(SEQ_LEN)
        arda_model.summary()

        train_outputs = {'fecg_output': Y_train_fecg, 'attention_output': Y_train_attention}

        print("\n--- BẮT ĐẦU HUẤN LUYỆN ---")
        history = arda_model.fit(
            X_train,
            train_outputs,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=0.1
        )
        print("--- HUẤN LUYỆN HOÀN TẤT ---")
        
        # 6. Đánh giá và Trực quan hóa
        print("\n--- Đang thực hiện dự đoán trên một mẫu thử nghiệm ---")
        
        # === DÒNG SỬA LỖI: Lấy một mẫu thử nghiệm từ tập X_train đã được phân đoạn ===
        # Chọn một mẫu thử nghiệm, ví dụ mẫu cuối cùng trong tập huấn luyện
        test_sample_idx = -1 
        # Lưu ý: slicing [-1:0] sẽ rỗng; dùng [-1:] để lấy 1 mẫu cuối cùng
        test_input_reshaped = X_train[-1:] # Shape (1, 1024, 1)
        test_input_signal = X_train[-1].squeeze() # Dữ liệu 1D để vẽ biểu đồ
        ground_truth_fecg = Y_train_fecg[-1].squeeze() # Dữ liệu 1D để vẽ biểu đồ
        # =============================================================================

        # Thực hiện dự đoán
        predicted_fecg, predicted_attention = arda_model.predict(test_input_reshaped)
        
        predicted_fecg = predicted_fecg.squeeze()
        predicted_attention = predicted_attention.squeeze()
        
        print("--- Đang vẽ biểu đồ kết quả ---")
        plt.figure(figsize=(18, 14))
        time_axis = np.arange(SEQ_LEN) / FS
        
        plt.subplot(4, 1, 1)
        plt.title(f"1. Đầu vào: Tín hiệu Bụng từ file {DATA_FILE}", fontsize=14)
        plt.plot(time_axis, test_input_signal, label='aECG Input')
        plt.fill_between(time_axis, -1, 1, where=predicted_attention > 0.5, 
                         color='red', alpha=0.3, transform=plt.gca().get_xaxis_transform(), 
                         label='Vùng mQRS Dự đoán')
        plt.legend(loc='upper right')
        plt.grid(True)
        
        plt.subplot(4, 1, 2)
        plt.title("2. Ground Truth: Tín hiệu fECG Thu trực tiếp", fontsize=14)
        plt.plot(time_axis, ground_truth_fecg, color='green', label='fECG thực tế')
        plt.legend(loc='upper right')
        plt.grid(True)
        
        plt.subplot(4, 1, 3)
        plt.title("3. Kết quả: Tín hiệu fECG được Tái tạo bởi Mô hình ARDA", fontsize=14)
        plt.plot(time_axis, predicted_fecg, color='purple', label='fECG dự đoán')
        plt.legend(loc='upper right')
        plt.grid(True)
        
        plt.subplot(4, 1, 4)
        plt.title("4. So sánh Chồng lấp", fontsize=14)
        plt.plot(time_axis, ground_truth_fecg, color='green', label='fECG thực tế', alpha=0.7)
        plt.plot(time_axis, predicted_fecg, color='purple', label='fECG dự đoán', linestyle='--')
        plt.xlabel("Thời gian (s)", fontsize=12)
        plt.legend(loc='upper right')
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()