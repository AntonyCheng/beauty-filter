import cv2
import numpy as np
import mediapipe as mp

mp_face = mp.solutions.face_detection

def beauty_filter(frame, face_box, smooth=5, whiten=5, blush=3):
    x, y, w, h = face_box
    roi = frame[y:y+h, x:x+w]

    # 转换到YCrCb，取肤色掩码
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)

    # -------- 磨皮（轻微） --------
    if smooth > 0:
        smooth_roi = cv2.bilateralFilter(roi, d=5, sigmaColor=smooth, sigmaSpace=15)
        roi = np.where(mask[..., None] > 0, smooth_roi, roi)

    # -------- 美白（轻微提亮） --------
    if whiten > 0:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_, s_, v_ = cv2.split(hsv)
        v_ = cv2.add(v_, whiten)
        v_ = np.clip(v_, 0, 255).astype(np.uint8)
        hsv = cv2.merge([h_, s_, v_])
        roi = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # -------- 红润（轻微增加红色） --------
    if blush > 0:
        blush_layer = roi.copy()
        blush_layer[:, :, 2] = cv2.addWeighted(blush_layer[:, :, 2], 1.0, np.full_like(blush_layer[:, :, 2], 255), 0, blush)
        roi = np.where(mask[..., None] > 0, blush_layer, roi)

    frame[y:y+h, x:x+w] = roi
    return frame

def nothing(x):
    pass

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 创建控制面板（缩小范围）
    cv2.namedWindow("Beauty Face")
    cv2.createTrackbar("Smooth", "Beauty Face", 5, 30, nothing)   # 磨皮强度
    cv2.createTrackbar("Whiten", "Beauty Face", 5, 30, nothing)   # 美白程度
    cv2.createTrackbar("Blush", "Beauty Face", 3, 20, nothing)    # 红润程度

    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6) as face_detection:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # 从滑动条读取参数
            smooth = cv2.getTrackbarPos("Smooth", "Beauty Face")
            whiten = cv2.getTrackbarPos("Whiten", "Beauty Face")
            blush = cv2.getTrackbarPos("Blush", "Beauty Face")

            # 人脸检测
            results = face_detection.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.detections:
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    x = int(bboxC.xmin * w)
                    y = int(bboxC.ymin * h)
                    bw = int(bboxC.width * w)
                    bh = int(bboxC.height * h)

                    # 裁剪边界
                    x = max(0, x)
                    y = max(0, y)
                    bw = min(w - x, bw)
                    bh = min(h - y, bh)

                    # 应用美颜
                    frame = beauty_filter(frame, (x, y, bw, bh), smooth, whiten, blush)

            cv2.imshow("Beauty Face", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
