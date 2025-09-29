import cv2
import numpy as np


def beauty_filter(frame, smooth=5, whiten=5, blush=2):
    # -------- 磨皮（双边滤波） --------
    if smooth > 0:
        frame = cv2.bilateralFilter(frame, d=5, sigmaColor=smooth, sigmaSpace=15)

    # -------- 美白（提亮） --------
    if whiten > 0:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v = cv2.add(v, whiten)
        v = np.clip(v, 0, 255).astype(np.uint8)
        hsv = cv2.merge([h, s, v])
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # -------- 红润（更自然的红色增强） --------
    if blush > 0:
        # 轻微提升红色通道，但占比很低
        blush_layer = frame.copy().astype(np.float32)
        blush_layer[:, :, 2] *= (1.0 + blush * 0.03)  # 每级增加 3%
        blush_layer = np.clip(blush_layer, 0, 255).astype(np.uint8)
        # 混合：原图权重大，红润图权重小
        frame = cv2.addWeighted(frame, 0.85, blush_layer, 0.15, 0)

    return frame


def face_slim_fast(image, faces, slim_intensity=0.3):
    """
    快速瘦脸：使用简单的resize方法，CPU友好
    """
    if slim_intensity <= 0 or len(faces) == 0:
        return image

    result = image.copy()
    height, width = image.shape[:2]

    for (x, y, w, h) in faces:
        # 扩大头部区域
        margin_x = int(w * 0.3)
        margin_y = int(h * 0.2)

        head_x1 = max(0, x - margin_x)
        head_x2 = min(width, x + w + margin_x)
        head_y1 = max(0, y - margin_y)
        head_y2 = min(height, y + h + int(h * 0.3))

        # 提取头部区域
        head_region = result[head_y1:head_y2, head_x1:head_x2]
        if head_region.size == 0:
            continue

        # 计算压缩比例
        compress_ratio = 1.0 - slim_intensity * 0.15  # 最大压缩15%

        # 水平压缩头部区域
        head_h, head_w = head_region.shape[:2]
        new_width = int(head_w * compress_ratio)

        # 确保新宽度合理
        if new_width < 10:
            continue

        # resize压缩
        compressed = cv2.resize(head_region, (new_width, head_h))

        # 计算居中位置
        start_x = (head_w - new_width) // 2

        # 创建新的头部区域（居中放置压缩后的图像）
        new_head = head_region.copy()

        # 用压缩后的图像替换中间部分
        new_head[:, start_x:start_x + new_width] = compressed

        # 处理两侧：使用边缘像素填充或渐变混合
        if start_x > 0:
            # 左侧渐变
            left_edge = compressed[:, 0:1]
            for i in range(start_x):
                alpha = 1.0 - (start_x - i) / start_x * 0.7
                new_head[:, i] = new_head[:, i] * alpha + left_edge[:, 0] * (1 - alpha)

            # 右侧渐变
            right_edge = compressed[:, -1:]
            for i in range(start_x + new_width, head_w):
                alpha = 1.0 - (i - start_x - new_width) / start_x * 0.7
                new_head[:, i] = new_head[:, i] * alpha + right_edge[:, 0] * (1 - alpha)

        # 将处理后的头部区域放回原图
        result[head_y1:head_y2, head_x1:head_x2] = new_head

    return result


# 全局变量用于存储人脸检测器和帧计数
face_cascade = None
frame_count = 0
cached_faces = []


def detect_faces_optimized(image):
    """
    优化的人脸检测：降低检测频率，使用缓存
    """
    global face_cascade, frame_count, cached_faces

    # 初始化人脸检测器
    if face_cascade is None:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    frame_count += 1

    # 每5帧检测一次人脸，其他时候使用缓存
    if frame_count % 5 == 0:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 使用更快的参数
        faces = face_cascade.detectMultiScale(gray, 1.2, 3, minSize=(50, 50))
        if len(faces) > 0:
            cached_faces = faces

    return cached_faces


def nothing(x):
    pass


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 设置较低的分辨率以提高性能
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 创建控制面板
    cv2.namedWindow("Beauty Camera")
    cv2.createTrackbar("Smooth", "Beauty Camera", 3, 20, nothing)  # 降低默认值
    cv2.createTrackbar("Whiten", "Beauty Camera", 5, 30, nothing)
    cv2.createTrackbar("Blush", "Beauty Camera", 2, 10, nothing)
    cv2.createTrackbar("Face Slim", "Beauty Camera", 3, 10, nothing)
    cv2.createTrackbar("Show Detection", "Beauty Camera", 0, 1, nothing)

    print("控制说明:")
    print("- 按 'q' 退出")
    print("- 调节滑动条控制美颜效果")
    print("- Face Slim: 瘦脸强度 (建议1-5)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 优化的人脸检测
        faces = detect_faces_optimized(frame)

        # 从滑动条读取参数
        smooth = cv2.getTrackbarPos("Smooth", "Beauty Camera")
        whiten = cv2.getTrackbarPos("Whiten", "Beauty Camera")
        blush = cv2.getTrackbarPos("Blush", "Beauty Camera")
        face_slim_intensity = cv2.getTrackbarPos("Face Slim", "Beauty Camera") / 10.0
        show_detection = cv2.getTrackbarPos("Show Detection", "Beauty Camera")

        # 先应用瘦脸效果（只在检测到人脸时）
        if len(faces) > 0 and face_slim_intensity > 0:
            frame = face_slim_fast(frame, faces, face_slim_intensity)

        # 应用其他美颜效果（降低处理强度）
        if smooth > 0 or whiten > 0 or blush > 0:
            beauty = beauty_filter(frame, smooth, whiten, blush)
        else:
            beauty = frame

        # 显示检测框
        if show_detection and len(faces) > 0:
            for (x, y, w, h) in faces:
                cv2.rectangle(beauty, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Beauty Camera", beauty)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()