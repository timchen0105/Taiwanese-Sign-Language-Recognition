import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- 1. 參數設定 ---
CSV_FILE = 'hand_landmarks_data.csv'  # 你的資料集檔案
TIME_STEPS = 90                       # 更新：30 fps * 3 seconds = 90 frames
INPUT_DIM = 126                       # 2 hands * 21 landmarks * 3 coords (x,y,z)
EPOCHS = 100
BATCH_SIZE = 32

# --- 2. 資料讀取與前處理函數 ---
def load_data(csv_path, time_steps):
    """
    讀取 CSV 並轉換為 LSTM 需要的 (Samples, Time_Steps, Features) 格式
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到檔案: {csv_path}，請先執行資料擷取程式。")

    df = pd.read_csv(csv_path)
    
    X = []
    y = []
    
    # 根據 video_name 分組 (每個 group 是一個影片樣本)
    # 假設 CSV 欄位順序: video_name, frame_idx, label, feature1, feature2...
    videos = df.groupby('video_name')
    
    print(f"開始處理資料，目標序列長度: {time_steps}")
    
    for video_name, data in videos:
        # 確保依照 frame_idx 排序
        data = data.sort_values('frame_idx')
        
        # 取出特徵值 (從第 4 欄開始: Left_WRIST_x ...)
        features = data.iloc[:, 3:].values 
        
        # 取出 Label (同一部影片 Label 應該都一樣，取第一筆即可)
        label = data.iloc[0]['label']
        
        # --- 序列長度標準化 (Padding / Truncating) ---
        current_steps = len(features)
        
        if current_steps >= time_steps:
            # 如果超過 90 幀，直接截斷取前 90 幀
            features = features[:time_steps]
        else:
            # 如果少於 90 幀，用 0 補齊 (Zero Padding)
            # padding shape: (缺少的幀數, 特徵數)
            padding_len = time_steps - current_steps
            padding = np.zeros((padding_len, features.shape[1]))
            features = np.vstack([features, padding])
            
        X.append(features)
        y.append(label)
        
    return np.array(X), np.array(y)

# --- 3. 主程式流程 ---

# A. 載入資料
print("正在讀取並轉換資料...")
X, y = load_data(CSV_FILE, TIME_STEPS)

# B. Label Encoding (文字轉數字)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)
num_classes = len(label_encoder.classes_)

print(f"資料形狀: X={X.shape}, y={y_categorical.shape}")
print(f"偵測到的類別 ({num_classes} 類): {label_encoder.classes_}")

# C. 切分訓練集與測試集 (80% 訓練, 20% 驗證)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
)

# D. 建構 LSTM 模型
model = Sequential()

# 第一層 LSTM (Return Sequences = True 傳遞給下一層 LSTM)
model.add(LSTM(64, return_sequences=True, input_shape=(TIME_STEPS, INPUT_DIM)))
model.add(Dropout(0.2)) # 防止過擬合

# 第二層 LSTM (Return Sequences = False 代表輸出最終結果)
model.add(LSTM(128, return_sequences=False))
model.add(Dropout(0.2))

# 全連接層
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# 輸出層 (Softmax)
model.add(Dense(num_classes, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# E. 設定 Callbacks (訓練過程中的小工具)
# 如果驗證集 loss 連續 10 個 epoch 沒有下降，就提早停止訓練
early_stopping = EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)

# 儲存表現最好的模型
checkpoint = ModelCheckpoint('tsl_model_best.h5', monitor='val_accuracy', save_best_only=True)

# 如果 val_loss 5 個 epoch 都沒降，就把學習率乘上 0.5
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001)

# F. 開始訓練
history = model.fit(
    X_train, y_train, 
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE, 
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, checkpoint, lr_scheduler]
)

# G. 儲存最終結果
# 儲存最終模型 (雖然 checkpoint 已經存了最好的，但習慣上也會存最後狀態)
model.save('tsl_model_final.h5')
# 儲存標籤對照表 (推論時需要用到，將 0,1,2 轉回 'apple', 'banana'...)
np.save('classes.npy', label_encoder.classes_)

print("\n訓練完成！模型已儲存為 tsl_model_best.h5")
print(f"標籤對照表已儲存為 classes.npy: {label_encoder.classes_}")