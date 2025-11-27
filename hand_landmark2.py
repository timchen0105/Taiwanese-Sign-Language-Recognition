import cv2
import mediapipe as mp
import os
import csv
import glob

# --- 設定區 ---
VIDEO_DIR = './videos'          # 你的影片資料夾路徑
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

def get_hand_data(image_rgb):
    """
    輸入一張 RGB 圖片，回傳 MediaPipe 偵測到的左右手座標資料
    """
    results = hands.process(image_rgb)
    
    left_hand_data = [0.0] * 63
    right_hand_data = [0.0] * 63
    
    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label
            
            landmarks_flat = []
            for lm in hand_landmarks.landmark:
                landmarks_flat.extend([lm.x, lm.y, lm.z])
            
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
        print(f"找到 {len(video_files)} 個原始影片，將生成翻轉版本，總計將產出 {len(video_files)*2} 個樣本...")

        for video_path in video_files:
            filename = os.path.basename(video_path)
            try:
                # 假設檔名格式 apple_apple1_3s.mp4，取第一個部分當 label
                label = filename.split('_')[0] 
            except:
                label = "unknown"
            
            print(f"處理中: {filename}")
            
            cap = cv2.VideoCapture(video_path)
            frame_idx = 0
            
            # 用來暫存翻轉後的資料，確保寫入 CSV 時是連續的區塊
            flipped_rows_buffer = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # --- 1. 處理原始畫面 (Original) ---
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                l_data, r_data = get_hand_data(img_rgb)
                
                # 直接寫入原始資料 (保持原順序)
                writer.writerow([filename, frame_idx, label] + l_data + r_data)

                # --- 2. 處理翻轉畫面 (Flipped) ---
                # 先暫存到 buffer，不要馬上寫入 CSV
                frame_flipped = cv2.flip(frame, 1) # 水平翻轉
                img_rgb_flipped = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2RGB)
                l_data_flip, r_data_flip = get_hand_data(img_rgb_flipped)
                
                # 注意：這裡的 video_name 加上了 "_flip"
                flipped_rows_buffer.append(
                    [f"{filename}_flip", frame_idx, label] + l_data_flip + r_data_flip
                )
                
                frame_idx += 1
            
            cap.release()
            
            # --- 3. 原始影片處理完後，再一次性寫入翻轉的資料 ---
            if flipped_rows_buffer:
                writer.writerows(flipped_rows_buffer)
            
    print(f"\n處理完成！資料已儲存至 {OUTPUT_CSV}")
    print("格式說明：先列出原影片的所有 Frame，接著列出該影片翻轉後的所有 Frame。")

if __name__ == "__main__":
    process_videos()