import cv2
import mediapipe as mp
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding='utf-8')

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

GESTURES = {0: "石头", 1: "剪刀", 2: "布"}
STABLE_THRESHOLD = 2  # 连续2帧稳定
current_gesture = None
stable_count = 0

# 手指长度比阈值：>0.8视为伸展（长手指），<0.5视为弯曲（短手指）
EXTEND_RATIO = 0.8
BEND_RATIO = 0.5


def cv2_add_chinese_text(image, text, position, font_size=20, color=(0, 0, 255)):
    try:
        fonts = ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
        font = None
        for font_path in fonts:
            try:
                font = ImageFont.truetype(font_path, font_size)
                break
            except:
                continue
        if not font:
            font = ImageFont.load_default()

        image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image_pil)
        draw.text(position, text, font=font, fill=color)
        return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"添加文字出错: {e}", file=sys.stderr)
        return image


def calculate_3d_distance(p1, p2):
    """计算两个3D关键点（x,y,z）之间的距离"""
    return np.linalg.norm(np.array([p1.x, p1.y, p1.z]) - np.array([p2.x, p2.y, p2.z]))


def get_finger_length_ratios(hand_landmarks):
    """
    计算每根手指的长度比例（指尖到指根 / 手掌基准长度）
    返回：[拇指比, 食指比, 中指比, 无名指比, 小指比]
    """
    # 1. 定义关键点位（参考MediaPipe手部关键点编号）
    landmarks = hand_landmarks.landmark
    wrist = landmarks[0]                # 手腕（基准点）
    finger_roots = [landmarks[1],       # 拇指根
                   landmarks[5],        # 食指根
                   landmarks[9],        # 中指根
                   landmarks[13],       # 无名指根
                   landmarks[17]]       # 小指根
    finger_tips = [landmarks[4],        # 拇指尖
                  landmarks[8],         # 食指尖
                  landmarks[12],        # 中指尖
                  landmarks[16],        # 无名指尖
                  landmarks[20]]        # 小指尖

    # 2. 计算手掌基准长度（手腕到中指根，稳定且不受手指弯曲影响）
    base_length = calculate_3d_distance(wrist, landmarks[9])
    if base_length < 1e-6:  # 避免除零（极罕见）
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    # 3. 计算每根手指的长度比（指尖到指根 / 基准长度）
    finger_ratios = []
    for root, tip in zip(finger_roots, finger_tips):
        finger_length = calculate_3d_distance(root, tip)
        ratio = round(finger_length / base_length, 2)  # 保留2位小数，便于观察
        finger_ratios.append(ratio)

    return finger_ratios


def recognize_gesture(hand_landmarks):
    """通过手指长度比例识别手势"""
    # 1. 获取手指长度比（实时输出）
    finger_ratios = get_finger_length_ratios(hand_landmarks)
    print(f"手指长度比: {finger_ratios} ", end="")  # 顺序：拇指、食指、中指、无名指、小指

    # 2. 分类手指状态（伸展/弯曲/不确定）
    extend_fingers = []  # 伸展（比例>EXTEND_RATIO）
    bend_fingers = []    # 弯曲（比例<BEND_RATIO）
    for i, ratio in enumerate(finger_ratios):
        if ratio > EXTEND_RATIO:
            extend_fingers.append(i)
        elif ratio < BEND_RATIO:
            bend_fingers.append(i)

    # 3. 手势判断（基于伸展/弯曲手指的数量和位置）
    # 石头（拳头）：所有手指弯曲（或仅1根手指不确定）
    if len(bend_fingers) >= 4:
        return 0
    # 剪刀：仅食指（1号）和中指（2号）伸展，其他弯曲
    elif len(extend_fingers) == 2 and 1 in extend_fingers and 2 in extend_fingers:
        return 1
    # 布：所有手指伸展（或仅1根手指不确定）
    elif len(extend_fingers) >= 4:
        return 2

    # 未满足任何手势条件
    return None


def main():
    global current_gesture, stable_count
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("无法打开摄像头", file=sys.stderr)
        return

    cv2.namedWindow("手指长度比识别", cv2.WINDOW_NORMAL)

    with mp_hands.Hands(
            min_detection_confidence=0.5,  # 降低检测阈值，适配拳头（关键点遮挡）
            min_tracking_confidence=0.5,
            max_num_hands=1
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                print("无法读取摄像头帧", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)  # 镜像翻转，符合视觉习惯
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            gesture = "未识别"
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # 绘制手部关键点（便于观察手指位置）
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                    )

                    # 识别手势
                    gesture_id = recognize_gesture(hand_landmarks)

                    # 稳定性判断（连续2帧相同结果才确认）
                    if gesture_id is not None:
                        if current_gesture == gesture_id:
                            stable_count += 1
                            if stable_count >= STABLE_THRESHOLD:
                                gesture = GESTURES[gesture_id]
                        else:
                            current_gesture = gesture_id
                            stable_count = 1
                    else:
                        stable_count = 0
            else:
                print("手指长度比: 未检测到手 ", end="")

            # 窗口显示信息
            frame = cv2_add_chinese_text(frame, f"识别结果: {gesture}", (30, 50), 30, (0, 0, 255))
            frame = cv2_add_chinese_text(frame, "比例顺序: 拇指 食指 中指 无名指 小指", (30, 100), 20, (255, 0, 0))
            frame = cv2_add_chinese_text(frame, "比例>0.8=伸展，<0.5=弯曲", (30, 130), 20, (255, 0, 0))
            frame = cv2_add_chinese_text(frame, "按ESC键退出", (30, frame.shape[0] - 50), 20, (0, 255, 0))

            # 显示画面并刷新输出
            cv2.imshow("手指长度比识别", frame)
            print(f"识别结果: {gesture}")
            sys.stdout.flush()

            # 退出条件
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()