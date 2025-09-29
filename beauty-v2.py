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

def nothing(x):
    pass

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 创建控制面板
    cv2.namedWindow("Beauty Camera")
    cv2.createTrackbar("Smooth", "Beauty Camera", 5, 30, nothing)   # 磨皮强度
    cv2.createTrackbar("Whiten", "Beauty Camera", 5, 30, nothing)   # 美白程度
    cv2.createTrackbar("Blush", "Beauty Camera", 2, 10, nothing)    # 红润程度（更温和）

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 从滑动条读取参数
        smooth = cv2.getTrackbarPos("Smooth", "Beauty Camera")
        whiten = cv2.getTrackbarPos("Whiten", "Beauty Camera")
        blush = cv2.getTrackbarPos("Blush", "Beauty Camera")

        # 应用美颜效果
        beauty = beauty_filter(frame, smooth, whiten, blush)

        cv2.imshow("Beauty Camera", beauty)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
