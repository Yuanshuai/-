import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from datetime import datetime

# 配置参数
SAVE_PATH = "gesture_data.csv"
TARGET_COUNT = 300  # 每个手势采集数量
GESTURES = {0: "石头", 1: "剪刀", 2: "布"}

# 初始化MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# 计数器
counts = {0: 0, 1: 0, 2: 0}


def init_csv():
    headers = []
    for i in range(21):
        headers.extend([f"x{i}", f"y{i}", f"z{i}"])
    headers.extend(["label", "timestamp"])

    with open(SAVE_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
    print(f"已初始化数据文件: {SAVE_PATH}")


def save_sample(landmarks, label):
    if len(landmarks) != 21:
        return False

    features = []
    for lm in landmarks:
        features.extend([lm.x, lm.y, lm.z])
    features.append(label)
    features.append(datetime.now().strftime("%Y%m%d%H%M%S%f"))

    with open(SAVE_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(features)
    return True


def collect_data():
    global counts
    current_label = 0
    last_save_time = 0
    save_interval = 0.1
    is_paused = False

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("无法打开摄像头！")
        return

    with mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=1
    ) as hands:

        print("=" * 50)
        print("手势采集程序（修复版）")
        print(f"目标：每个手势 {TARGET_COUNT} 样本")
        print("按键：0=石头，1=剪刀，2=布，空格=暂停，q=退出")
        print("=" * 50)

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            # 绘制关键点
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                    )

            # 显示状态
            cv2.putText(frame, f"当前：{GESTURES[current_label]} (标签{current_label})",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"进度：{counts[0]}/{counts[1]}/{counts[2]}",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"状态：{'暂停' if is_paused else '采集ing'}",
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if is_paused else (0, 255, 0), 2)

            # 保存数据逻辑
            if (not is_paused
                    and results.multi_hand_landmarks
                    and counts[current_label] < TARGET_COUNT
                    and (time.time() - last_save_time) > save_interval):

                landmarks = results.multi_hand_landmarks[0].landmark
                if save_sample(landmarks, current_label):
                    counts[current_label] += 1
                    last_save_time = time.time()
                    if counts[current_label] % 10 == 0:
                        print(f"{GESTURES[current_label]} 已采集 {counts[current_label]}/{TARGET_COUNT}")

            # 全部完成提示
            if all(c >= TARGET_COUNT for c in counts.values()):
                cv2.putText(frame, "全部完成！按q退出",
                            (10, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("手势采集（按0/1/2切换）", frame)

            # ---------------------- 修复按键检测逻辑 ----------------------
            key = cv2.waitKey(1)  # 缩短等待时间，提高按键响应速度
            if key != -1:  # 有按键输入时才处理
                key_char = chr(key & 0xFF)  # 确保正确解析按键
                if key_char == 'q':
                    print("退出程序")
                    break
                elif key_char in ['0', '1', '2']:
                    current_label = int(key_char)
                    print(f"✅ 已切换到采集 {GESTURES[current_label]}（标签{current_label}）")  # 明确反馈
                elif key_char == ' ':
                    is_paused = not is_paused
                    print(f"⏸️ {'暂停' if is_paused else '继续'}采集")

        cap.release()
        cv2.destroyAllWindows()
        print("\n采集结束，最终进度：")
        for label, name in GESTURES.items():
            print(f"{name}：{counts[label]}/{TARGET_COUNT}")


if __name__ == "__main__":
    init_csv()
    collect_data()