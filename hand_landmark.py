import cv2
import mediapipe as mp
import os
import csv
import glob
import numpy as np

# --- 設定區 ---
# 請將此路徑改為你存放影片的資料夾路徑
VIDEO_DIR = './videos'  # 影片資料夾路徑
# 輸出的 CSV 檔名
OUTPUT_CSV = 'hand_landmarks_data.csv'

# MediaPipe 設定
mp_hands = mp.solutions.hands
# static_image_mode=False 適合影片處理，會利用上一幀的資訊來加速追蹤
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=2, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

# 定義 21 個手部關鍵點名稱 (參照 MediaPipe 官方文檔)
LANDMARK_NAMES = [
    'WRIST', 'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
    'INDEX_FINGER_MCP', 'INDEX_FINGER_PIP', 'INDEX_FINGER_DIP', 'INDEX_FINGER_TIP',
    'MIDDLE_FINGER_MCP', 'MIDDLE_FINGER_PIP', 'MIDDLE_FINGER_DIP', 'MIDDLE_FINGER_TIP',
    'RING_FINGER_MCP', 'RING_FINGER_PIP', 'RING_FINGER_DIP', 'RING_FINGER_TIP',
    'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
]

def create_csv_header():
    """建立 CSV 的標頭 (Header)"""
    header = ['video_name', 'frame_idx', 'label']
    
    # 建立左右手的所有座標欄位
    # 格式: Left_WRIST_x, Left_WRIST_y, Left_WRIST_z...
    for hand_type in ['Left', 'Right']:
        for lm_name in LANDMARK_NAMES:
            for axis in ['x', 'y', 'z']:
                header.append(f"{hand_type}_{lm_name}_{axis}")
    return header

def process_videos():
    # 準備寫入 CSV
    with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # 寫入標頭
        header = create_csv_header()
        writer.writerow(header)
        
        # 搜尋資料夾內所有 mp4 檔案
        video_files = glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))
        print(f"找到 {len(video_files)} 個影片檔案，開始處理...")

        for video_path in video_files:
            filename = os.path.basename(video_path)
            # 檔名解析: 假設格式為 apple_apple1_3s.mp4
            # 依據底線分割，取第一個部分作為 label
            try:
                label = filename.split('_')[0] 
            except:
                label = "unknown"
            
            print(f"正在處理: {filename} (Label: {label})")
            
            cap = cv2.VideoCapture(video_path)
            frame_idx = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 影像前處理
                # MediaPipe 需要 RGB
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)
                
                # 初始化該幀的資料列
                # 預設所有座標填 0 (若沒偵測到手)
                # 欄位順序: Left Hand (63個數值) + Right Hand (63個數值)
                # 63 = 21 個點 * 3 個座標(x,y,z)
                left_hand_data = [0.0] * 63
                right_hand_data = [0.0] * 63
                
                if results.multi_hand_landmarks and results.multi_handedness:
                    # 遍歷偵測到的每一隻手
                    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        # 判斷是左手還是右手
                        # MediaPipe 的 classification output: index 0 為 label, index 1 為 score
                        # 注意：MediaPipe 的 Left/Right 是以「鏡頭看出去」的視角，有時需依照是否 flip 調整
                        # 但這裡我們直接存取 label
                        hand_label = results.multi_handedness[idx].classification[0].label
                        
                        # 提取 21 個點的 x, y, z
                        landmarks_flat = []
                        for lm in hand_landmarks.landmark:
                            landmarks_flat.extend([lm.x, lm.y, lm.z])
                        
                        # 填入對應的 list
                        if hand_label == 'Left':
                            left_hand_data = landmarks_flat
                        elif hand_label == 'Right':
                            right_hand_data = landmarks_flat
                
                # 組合最終要寫入的一列資料
                # 格式: [video_name, frame_idx, label, ...Left_Coords..., ...Right_Coords...]
                row = [filename, frame_idx, label] + left_hand_data + right_hand_data
                writer.writerow(row)
                
                frame_idx += 1
            
            cap.release()
            
    print(f"\n處理完成！資料已儲存至 {OUTPUT_CSV}")

if __name__ == "__main__":
    process_videos()