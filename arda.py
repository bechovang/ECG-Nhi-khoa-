import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense, Conv1D, MaxPooling1D, UpSampling1D, Multiply, Lambda

# (Sao chép lại hàm build_arda_model từ câu trả lời trước)
def build_arda_model(seq_len):
    input_signal = Input(shape=(seq_len, 1), name='input_aecg')

    # Nhánh Chú ý (Attention Branch)
    conv1 = Conv1D(16, kernel_size=7, activation='relu', padding='same')(input_signal)
    pool1 = MaxPooling1D(pool_size=2)(conv1)
    conv2 = Conv1D(32, kernel_size=5, activation='relu', padding='same')(pool1)
    pool2 = MaxPooling1D(pool_size=2)(conv2)
    up1 = UpSampling1D(size=2)(pool2)
    conv3 = Conv1D(16, kernel_size=5, activation='relu', padding='same')(up1)
    up2 = UpSampling1D(size=2)(conv3)
    attention_output = Conv1D(1, kernel_size=7, activation='sigmoid', padding='same', name='attention_output')(up2)

    # Nhánh Tái tạo (Reconstruction Branch)
    encoded = GRU(64, return_sequences=True)(input_signal)
    encoded = GRU(32, return_sequences=True)(encoded)

    # Cơ chế Cổng hóa (Gating Mechanism)
    inverted_attention = Lambda(lambda x: 1.0 - x)(attention_output)
    gated_encoded = Multiply()([encoded, inverted_attention])

    decoded = GRU(32, return_sequences=True)(gated_encoded)
    decoded = GRU(64, return_sequences=True)(decoded)
    fecg_output = Dense(1, activation='linear', name='fecg_output')(decoded)

    model = Model(inputs=input_signal, outputs=[fecg_output, attention_output])
    
    losses = {
        'fecg_output': 'mean_squared_error',
        'attention_output': 'binary_crossentropy'
    }
    loss_weights = {
        'fecg_output': 1.0,
        'attention_output': 0.5
    }

    model.compile(optimizer='adam', loss=losses, loss_weights=loss_weights)
    return model

# Xây dựng mô hình
arda_model = build_arda_model(seq_len)
arda_model.summary()

# Chuẩn bị dữ liệu đầu ra cho việc huấn luyện
train_outputs = {
    'fecg_output': Y_train_fecg,
    'attention_output': Y_train_attention
}

print("\n--- Bắt đầu Huấn luyện Mô hình ---")
# Huấn luyện
# Lưu ý: Với dữ liệu thực, bạn có thể cần nhiều epochs hơn (ví dụ: 50-100)
history = arda_model.fit(
    X_train,
    train_outputs,
    epochs=25, 
    batch_size=32,
    validation_split=0.1
)
print("--- Huấn luyện Hoàn tất ---")