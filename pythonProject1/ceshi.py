import cv2
import numpy as np

# 全局变量，用于存储颜色范围（HSV颜色空间）
color_ranges = {
    'Red': ([0, 50, 50], [10, 255, 255]),  # 红色范围
    'Green': ([40, 50, 50], [80, 255, 255]),  # 绿色范围
    'Blue': ([100, 50, 50], [140, 255, 255]),  # 蓝色范围
    'Yellow': ([20, 50, 50], [40, 255, 255]),  # 黄色范围
    'White': ([0, 0, 200], [180, 30, 255])  # 白色范围
}

# 全局变量，用于存储物体检测的面积阈值
min_area_threshold = 500
max_area_threshold = 10000

# 感兴趣区域坐标
roi_coords = None


def main():
    global roi_coords, min_area_threshold, max_area_threshold
    global color_ranges

    # 创建普通摄像头对象
    cap = cv2.VideoCapture(1)

    # 检查摄像头是否成功打开
    if not cap.isOpened():
        print("无法打开摄像头")
        exit(1)

    # 创建调参窗口
    cv2.namedWindow("Settings")
    cv2.createTrackbar("Min Area", "Settings", min_area_threshold, 10000, lambda x: update_min_area_threshold(x))
    cv2.createTrackbar("Max Area", "Settings", max_area_threshold, 20000, lambda x: update_max_area_threshold(x))

    # 颜色范围调整控件
    for color_name, (lower, upper) in color_ranges.items():
        cv2.createTrackbar(f"{color_name} Lower H", "Settings", lower[0], 180,
                           lambda x, name=color_name, idx=0: update_color_range(x, name, idx))
        cv2.createTrackbar(f"{color_name} Lower S", "Settings", lower[1], 255,
                           lambda x, name=color_name, idx=1: update_color_range(x, name, idx))
        cv2.createTrackbar(f"{color_name} Lower V", "Settings", lower[2], 255,
                           lambda x, name=color_name, idx=2: update_color_range(x, name, idx))
        cv2.createTrackbar(f"{color_name} Upper H", "Settings", upper[0], 180,
                           lambda x, name=color_name, idx=3: update_color_range(x, name, idx))
        cv2.createTrackbar(f"{color_name} Upper S", "Settings", upper[1], 255,
                           lambda x, name=color_name, idx=4: update_color_range(x, name, idx))
        cv2.createTrackbar(f"{color_name} Upper V", "Settings", upper[2], 255,
                           lambda x, name=color_name, idx=5: update_color_range(x, name, idx))

    try:
        while True:
            # 从摄像头读取帧
            ret, color_image_data = cap.read()
            if not ret:
                print("无法获取帧")
                break

            # 复制图像用于显示
            imgContour = color_image_data.copy()

            # 设置感兴趣区域
            if roi_coords is not None:
                x1, y1, x2, y2 = roi_coords
                # 确保 ROI 坐标有效
                if x1 < x2 and y1 < y2:
                    # 裁剪图像到 ROI 区域
                    roi = imgContour[y1:y2, x1:x2].copy()
                else:
                    roi = imgContour.copy()
                    roi_coords = None  # 重置无效的 ROI
            else:
                roi = imgContour.copy()

            # 图像处理
            if not roi.size == 0:
                imgBlur = cv2.GaussianBlur(roi, (7, 7), 1)
                imgGray = cv2.cvtColor(imgBlur, cv2.COLOR_BGR2GRAY)
                imgCanny = cv2.Canny(imgGray, 23, 20)
                kernel = np.ones((5, 5))
                imgDil = cv2.dilate(imgCanny, kernel, iterations=1)

                # 调用 getContours 函数并在 ROI 内查找轮廓
                object_position, roi_contour = getContours(imgDil, roi)

                # 如果设置了 ROI，则将结果复制回原始图像
                if roi_coords is not None and x1 < x2 and y1 < y2:
                    imgContour[y1:y2, x1:x2] = roi_contour

            # 显示图像
            cv2.imshow("Object Detection", imgContour)

            # 设置感兴趣区域或退出
            key = cv2.waitKey(1)
            if key & 0xFF == ord('r'):  # 按 'r' 键设置感兴趣区域
                # 确保 "Object Detection" 窗口是活动窗口
                cv2.waitKey(1)
                roi_coords = cv2.selectROI("Object Detection", imgContour, False, False)
                cv2.destroyWindow("Object Detection")  # 关闭旧窗口
                cv2.namedWindow("Object Detection")  # 重新创建窗口
            elif key & 0xFF == 27:  # 按 ESC 键退出
                break
    except KeyboardInterrupt:
        pass

    # 释放摄像头资源
    cap.release()
    cv2.destroyAllWindows()


def getContours(img, imgContour):
    contours, hierarchy = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    object_position = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area_threshold < area < max_area_threshold:
            cv2.drawContours(imgContour, cnt, -1, (255, 0, 255), 5)
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            x, y, w, h = cv2.boundingRect(approx)
            cv2.rectangle(imgContour, (x, y), (x + w, y + h), (0, 255, 0), 5)

            # 颜色识别
            color_name, color_code = detect_color(imgContour[y:y + h, x:x + w])

            # 显示颜色信息
            color_text = f"Color: {color_name}"
            cv2.putText(imgContour, color_text, (x, y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_code, 2)

            # 判断形状
            shape = get_shape(approx)
            shape_text = f"Shape: {shape}"
            cv2.putText(imgContour, shape_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    return object_position, imgContour


def detect_color(img):
    """检测图像中的主要颜色"""
    # 将图像转换为HSV颜色空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 遍历所有颜色范围
    max_count = 0
    detected_color = "Unknown"
    detected_color_code = (255, 255, 255)  # 默认白色

    for color_name, (lower, upper) in color_ranges.items():
        # 创建掩码
        lower = np.array(lower)
        upper = np.array(upper)
        mask = cv2.inRange(hsv, lower, upper)

        # 计算掩码中白色像素的数量
        count = np.sum(mask == 255)

        # 更新最大值
        if count > max_count:
            max_count = count
            detected_color = color_name

            # 设置颜色显示代码
            if color_name == "Red":
                detected_color_code = (0, 0, 255)
            elif color_name == "Green":
                detected_color_code = (0, 255, 0)
            elif color_name == "Blue":
                detected_color_code = (255, 0, 0)
            elif color_name == "Yellow":
                detected_color_code = (0, 255, 255)
            elif color_name == "White":
                detected_color_code = (255, 255, 255)

    return detected_color, detected_color_code


def get_shape(approx):
    """判断物体的形状"""
    return  len(approx)
    # # 根据轮廓点的数量判断形状
    # if len(approx) == 3:
    #     return "Triangle"
    # elif len(approx) == 4:
    #     return "Quadrilateral"
    # elif len(approx) == 5:
    #     return "Pentagon"
    # elif len(approx) >= 6:
    #     return "Circle"
    # else:
    #     return "Unknown"


def update_min_area_threshold(value):
    global min_area_threshold
    min_area_threshold = value


def update_max_area_threshold(value):
    global max_area_threshold
    max_area_threshold = value


def update_color_range(value, color_name, idx):
    global color_ranges
    # 更新颜色范围
    if idx < 3:
        color_ranges[color_name][0][idx] = value
    else:
        color_ranges[color_name][1][idx - 3] = value


if __name__ == "__main__":
    main()