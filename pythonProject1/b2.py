
import threading
from b3 import KeyboardMonitor
from b4 import PoseDetector
#这段程序的目的时提升学生上课时的注意力集中程度
#要点1 学生注意力的合理评分
#要点2 学生的不配合行为的预防//把程序做成windows服务
#要点3 学生的注意力不集中的即使提醒//
#
#
#反馈机制
def main():
    keyboard_monitor = KeyboardMonitor()
    pose_detector = PoseDetector()

    # 启动键盘监控
    keyboard_thread = threading.Thread(target=keyboard_monitor.start)
    keyboard_thread.start()

    # 启动姿态检测
    pose_thread = threading.Thread(target=pose_detector.start)
    pose_thread.start()

    # 等待线程结束
    keyboard_thread.join()
    pose_thread.join()

if __name__ == "__main__":
    main()