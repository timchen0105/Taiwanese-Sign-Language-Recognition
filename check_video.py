import cv2
import mediapipe as mp
import time

# --- 設定區 ---
# 請將此路徑替換為你想測試的影片檔案路徑
TEST_VIDEO_PATH = 'videos/apple_apple2_3s.mp4' 

# MediaPipe 設定
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# 初始化 MediaPipe Hands
hands = mp_hands.Hands(
    static_image_mode=False,       # 影片模式
    max_num_hands=2,               # 最多偵測兩隻手
    min_detection_confidence=0.5,  # 偵測信心門檻
    min_tracking_confidence=0.5    # 追蹤信心門檻
)

def check_video():
    cap = cv2.VideoCapture(TEST_VIDEO_PATH)
    
    if not cap.isOpened():
        print(f"錯誤：無法開啟影片 {TEST_VIDEO_PATH}")
        return

    print(f"正在播放並檢查影片: {TEST_VIDEO_PATH} ... (按 'q' 離開)")
    
    p_time = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("影片播放結束")
            break

        # 1. 影像前處理 (BGR -> RGB)
        # MediaPipe 需要 RGB 格式
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 2. 進行偵測
        results = hands.process(img_rgb)
        
        # 3. 繪製結果
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                
                # 取得這隻手的標籤 (Left / Right)
                # 注意：MediaPipe 的左右是相對於「鏡頭視角」
                if results.multi_handedness:
                    label = results.multi_handedness[idx].classification[0].label
                    score = results.multi_handedness[idx].classification[0].score
                    
                    # 在手腕處 (Landmark 0) 顯示 Label
                    wrist = hand_landmarks.landmark[0]
                    h, w, c = frame.shape
                    cx, cy = int(wrist.x * w), int(wrist.y * h)
                    
                    cv2.putText(frame, f"{label} ({int(score*100)}%)", (cx, cy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # 畫出 21 個骨架點與連線
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

        # 計算並顯示 FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 顯示畫面
        cv2.imshow('MediaPipe Check', frame)

        # 控制播放速度 (waitKey 參數越大越慢)
        # 如果覺得太快看不清楚，可以把 1 改成 30 或 50
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    check_video()