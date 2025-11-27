import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# --- 1. 設定與初始化 ---
MODEL_PATH = 'tsl_model_best.h5'
CLASSES_PATH = 'classes.npy'
SEQUENCE_LENGTH = 90  # 必須與訓練時的 TIME_STEPS 一致
THRESHOLD = 0.5       # 信心度門檻 (大於 80% 才顯示結果)

# 載入模型與標籤
print("正在載入模型...")
model = load_model(MODEL_PATH)
classes = np.load(CLASSES_PATH)
print(f"模型載入完成！可辨識類別: {classes}")

# MediaPipe 設定
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_keypoints(results):
    """
    從 MediaPipe 結果中提取與訓練時格式完全一致的特徵向量 (126維)
    """
    # 初始化左右手數據 (預設為 0)
    # 格式: [Left_x, Left_y, Left_z, ..., Right_x, Right_y, Right_z, ...]
    left_hand_data = [0.0] * 63
    right_hand_data = [0.0] * 63

    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            # 判斷是左手還是右手
            hand_label = results.multi_handedness[idx].classification[0].label
            
            # 提取座標
            landmarks_flat = []
            for lm in hand_landmarks.landmark:
                landmarks_flat.extend([lm.x, lm.y, lm.z])
            
            # 填入對應的 list
            if hand_label == 'Left':
                left_hand_data = landmarks_flat
            elif hand_label == 'Right':
                right_hand_data = landmarks_flat
                
    return left_hand_data + right_hand_data

# --- 2. 主迴圈 ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # 開啟 Webcam (若有多個鏡頭，嘗試改為 1)

sequence = []     # 儲存最近 90 幀的特徵
sentence = []     # 儲存顯示在畫面上的文字
predictions = []  # 儲存最近幾次的預測結果 (用來做平滑化處理)

print("開始影像串流，按 'q' 離開...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 影像處理 (BGR -> RGB)
    image = cv2.flip(frame, 1) # 鏡像翻轉，讓操作更直覺
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    # 繪製骨架
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    
    # 1. 提取特徵
    keypoints = extract_keypoints(results)
    sequence.append(keypoints)
    
    # 保持 sequence 長度為 90
    sequence = sequence[-SEQUENCE_LENGTH:]
    
    # 2. 進行預測 (當累積滿 90 幀時)
    if len(sequence) == SEQUENCE_LENGTH:
        # 轉換形狀為 (1, 90, 126)
        input_data = np.expand_dims(sequence, axis=0)
        
        # 模型推論
        res = model.predict(input_data, verbose=0)[0]
        
        # 取得最大機率的類別索引
        predicted_class_idx = np.argmax(res)
        confidence = res[predicted_class_idx]
        
        # --- 顯示邏輯 (這裡可以依照需求客製化) ---
        # 只有當信心度 > 門檻時才採納
        if confidence > THRESHOLD:
            current_action = classes[predicted_class_idx]
            
            # 顯示在畫面上
            display_text = f"{current_action} ({confidence:.2f})"
            cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
            cv2.putText(image, display_text, (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            # 信心不足顯示 ...
            cv2.putText(image, "...", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    else:
        # 緩衝區還沒滿時顯示進度
        cv2.putText(image, f"Initializing... {len(sequence)}/{SEQUENCE_LENGTH}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # 顯示影像
    cv2.imshow('Taiwan Sign Language Recognition', image)
    
    # 按 'q' 退出
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()