import cv2
import mediapipe as mp
import os
import csv
import glob

# --- 設定區 ---
VIDEO_DIR = './videos'          # 你的影片資料夾
OUTPUT_CSV = 'hand_landmarks_data.csv'

# MediaPipe 設定
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=2, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

LANDMARK_NAMES = [
    'WRIST', 'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
    'INDEX_FINGER_MCP', 'INDEX_FINGER_PIP', 'INDEX_FINGER_DIP', 'INDEX_FINGER_TIP',
    'MIDDLE_FINGER_MCP', 'MIDDLE_FINGER_PIP', 'MIDDLE_FINGER_DIP', 'MIDDLE_FINGER_TIP',
    'RING_FINGER_MCP', 'RING_FINGER_PIP', 'RING_FINGER_DIP', 'RING_FINGER_TIP',
    'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
]

def get_hand_data_relative(image_rgb):
    """
    輸入 RGB 圖片，回傳「相對座標」數據
    """
    results = hands.process(image_rgb)
    
    left_hand_data = [0.0] * 63
    right_hand_data = [0.0] * 63
    
    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label
            
            # --- 優化保留：相對座標轉換 ---
            # 1. 取得手腕 (Index 0) 的絕對座標
            wrist = hand_landmarks.landmark[0]
            wrist_x, wrist_y, wrist_z = wrist.x, wrist.y, wrist.z
            
            landmarks_flat = []
            for lm in hand_landmarks.landmark:
                # 2. 所有點減去手腕座標
                # 這樣一來，手腕永遠是 (0,0,0)，動作特徵不會因為人站的位置而改變
                rel_x = lm.x - wrist_x
                rel_y = lm.y - wrist_y
                rel_z = lm.z - wrist_z
                landmarks_flat.extend([rel_x, rel_y, rel_z])
            
            if hand_label == 'Left':
                left_hand_data = landmarks_flat
            elif hand_label == 'Right':
                right_hand_data = landmarks_flat
                
    return left_hand_data, right_hand_data

def create_csv_header():
    header = ['video_name', 'frame_idx', 'label']
    for hand_type in ['Left', 'Right']:
        for lm_name in LANDMARK_NAMES:
            for axis in ['x', 'y', 'z']:
                header.append(f"{hand_type}_{lm_name}_{axis}")
    return header

def process_videos():
    with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(create_csv_header())
        
        video_files = glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))
        print(f"找到 {len(video_files)} 個原始影片，準備生成數據...")

        for video_path in video_files:
            filename = os.path.basename(video_path)
            
            # --- 回歸最單純的檔名解析 ---
            # 假設檔名是 apple_apple1_3s.mp4，取第一個 '_' 之前的字串
            try:
                label = filename.split('_')[0]
            except:
                label = "unknown"
            
            print(f"處理中: {filename} -> Label: {label}")
            
            cap = cv2.VideoCapture(video_path)
            frame_idx = 0
            flipped_rows_buffer = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # --- 1. 原始畫面 ---
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                l_data, r_data = get_hand_data_relative(img_rgb)
                
                # 寫入原始資料
                writer.writerow([filename, frame_idx, label] + l_data + r_data)

                
                
                frame_idx += 1
            
            cap.release()
            
            
            
    print(f"\n處理完成！資料已儲存至 {OUTPUT_CSV}")

if __name__ == "__main__":
    process_videos()