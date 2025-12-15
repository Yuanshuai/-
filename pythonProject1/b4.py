import cv2
import mediapipe as mp
import numpy as np

class PoseDetector:
    def __init__(self):
        self.cap = cv2.VideoCapture(1)  # 打开摄像头
        self.head_down_count = 0  # 低头计数
        self.turn_head_count = 0  # 转头计数
        self.look_computer_count = 0  # 看电脑计数
        self.minute_count = 1  # 分钟计数
        self.time_counter = 0  # 时间计数器（每帧加1，假设每帧间隔约0.04秒）

        # 初始化 MediaPipe 姿态检测模块
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils

    def show_status(self, frame, status, color=(0, 255, 0)):
        """在 OpenCV 窗口中显示状态信息"""
        cv2.putText(frame, status, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    def get_landmark_position(self, results, landmark):
        """从检测结果中获取指定关键点的位置"""
        landmark_data = results.pose_landmarks.landmark[landmark]
        return np.array([landmark_data.x, landmark_data.y])

    def detect_head_down(self, results):
        """检测是否低头"""
        mouth_left = self.get_landmark_position(results, self.mp_pose.PoseLandmark.MOUTH_LEFT)
        mouth_right = self.get_landmark_position(results, self.mp_pose.PoseLandmark.MOUTH_RIGHT)
        shoulder_left = self.get_landmark_position(results, self.mp_pose.PoseLandmark.LEFT_SHOULDER)
        shoulder_right = self.get_landmark_position(results, self.mp_pose.PoseLandmark.RIGHT_SHOULDER)

        mouth_center = (mouth_left + mouth_right) / 2
        shoulder_center = (shoulder_left + shoulder_right) / 2
        distance = np.linalg.norm(mouth_center - shoulder_center)

        return distance < 0.11

    def detect_turn_head(self, results):
        """检测是否转头"""
        left_eye = self.get_landmark_position(results, self.mp_pose.PoseLandmark.LEFT_EYE)
        left_ear = self.get_landmark_position(results, self.mp_pose.PoseLandmark.LEFT_EAR)
        right_eye = self.get_landmark_position(results, self.mp_pose.PoseLandmark.RIGHT_EYE)
        right_ear = self.get_landmark_position(results, self.mp_pose.PoseLandmark.RIGHT_EAR)

        # 判断是否转头
        turn_left = left_ear[0] < left_eye[0]
        turn_right = right_ear[0] > right_eye[0]

        return turn_left or turn_right

    def start(self):
        """启动姿势检测程序"""
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                continue

            # 处理图像并检测姿态
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(image)
            self.mp_drawing.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)

            status = "状态：未知"

            if results.pose_landmarks:
                # 检测低头
                if self.detect_head_down(results):
                    self.head_down_count += 1
                    #print("低头")
                    if self.head_down_count > 10:
                        self.head_down_count = 0
                else:
                    self.head_down_count = 0

                # 检测转头
                if self.detect_turn_head(results):
                    self.turn_head_count += 1
                    #print("转头")
                    if self.turn_head_count > 10:
                        self.turn_head_count = 0
                else:
                    self.turn_head_count = 0

                # 检测是否看电脑（既没有低头也没有转头）
                if not self.detect_head_down(results) and not self.detect_turn_head(results):
                    self.look_computer_count += 1
                else:
                    self.look_computer_count = 0

                # 每帧增加时间计数器
                self.time_counter += 1

                # 每60帧（约1分钟）检查一次
                if self.time_counter >= 60:
                    self.time_counter = 0
                    self.minute_count += 1

                    # 判断是否在认真看电脑
                    if self.look_computer_count >= 50:  # 如果有超过50帧是看电脑状态
                        status = f"Focus"
                    elif self.head_down_count >= 10 or self.turn_head_count >= 10:
                        status = f"Difficulty concentrating"
                    else:
                        status = f"The state is average"

                    # 重置计数器
                    self.head_down_count = 0
                    self.turn_head_count = 0
                    self.look_computer_count = 0
                else:
                    # 实时状态显示（未到分钟时）
                    if not self.detect_head_down(results) and not self.detect_turn_head(results):
                        status = "Focus"
                    else:
                        status = "The state is average"

            # 显示状态
            self.show_status(frame, status, color=(0, 255, 0) if "专注" in status else (0, 0, 255))

            cv2.imshow("Pose Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.stop()

    def stop(self):
        """释放资源"""
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()

if __name__ == '__main__':
    detector = PoseDetector()
    detector.start()