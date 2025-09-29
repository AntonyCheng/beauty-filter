import cv2
import numpy as np
import mediapipe as mp
from scipy import interpolate


class BeautyCameraEnhanced:
    def __init__(self):
        # 初始化MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 眼部关键点索引 (MediaPipe 468个关键点)
        # 左眼轮廓
        self.left_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        # 右眼轮廓
        self.right_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

    def get_eye_landmarks(self, landmarks, img_shape):
        """获取眼部关键点坐标"""
        h, w = img_shape[:2]

        # 左眼关键点
        left_eye_points = []
        for idx in self.left_eye_indices:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            left_eye_points.append([x, y])

        # 右眼关键点
        right_eye_points = []
        for idx in self.right_eye_indices:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            right_eye_points.append([x, y])

        return np.array(left_eye_points), np.array(right_eye_points)

    def get_eye_center_and_radius(self, eye_points):
        """计算眼睛中心和半径"""
        center_x = int(np.mean(eye_points[:, 0]))
        center_y = int(np.mean(eye_points[:, 1]))

        # 计算眼睛的宽度和高度来确定半径
        width = np.max(eye_points[:, 0]) - np.min(eye_points[:, 0])
        height = np.max(eye_points[:, 1]) - np.min(eye_points[:, 1])
        radius = int(max(width, height) * 0.6)

        return (center_x, center_y), radius

    def enlarge_eye(self, img, center, radius, strength):
        """眼睛放大效果"""
        if strength <= 0:
            return img

        result = img.copy()
        h, w = img.shape[:2]

        # 创建坐标网格
        y, x = np.ogrid[:h, :w]

        # 计算到眼睛中心的距离
        dx = x - center[0]
        dy = y - center[1]
        distance = np.sqrt(dx ** 2 + dy ** 2)

        # 创建变形效果
        mask = distance <= radius
        scale_factor = 1.0 + (strength * 0.1) * (1 - distance / radius) * mask

        # 计算新的坐标
        new_x = center[0] + dx / scale_factor
        new_y = center[1] + dy / scale_factor

        # 边界检查
        new_x = np.clip(new_x, 0, w - 1).astype(np.float32)
        new_y = np.clip(new_y, 0, h - 1).astype(np.float32)

        # 重映射
        result = cv2.remap(result, new_x, new_y, cv2.INTER_LINEAR)

        return result

    def adjust_eye_distance(self, img, left_center, right_center, strength):
        """调整眼距"""
        if strength == 0:
            return img

        result = img.copy()
        h, w = img.shape[:2]

        # 计算眼部中心点
        eye_center_x = (left_center[0] + right_center[0]) // 2
        eye_center_y = (left_center[1] + right_center[1]) // 2

        # 创建正确的坐标网格 (注意：meshgrid的参数顺序)
        x_coords = np.arange(w, dtype=np.float32)
        y_coords = np.arange(h, dtype=np.float32)
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)

        # 初始化新坐标（默认不变形）
        new_x = x_grid.copy()
        new_y = y_grid.copy()

        # 调整眼距：正值增大眼距，负值减小眼距
        offset_factor = strength * 0.03  # 进一步降低调整幅度

        # 定义影响区域
        eye_distance = abs(right_center[0] - left_center[0])
        eye_region_width = eye_distance * 0.8
        eye_region_height = eye_distance * 0.4

        # 左眼区域处理
        left_region_mask = (
                (x_grid >= left_center[0] - eye_region_width / 2) &
                (x_grid <= left_center[0] + eye_region_width / 4) &
                (y_grid >= left_center[1] - eye_region_height / 2) &
                (y_grid <= left_center[1] + eye_region_height / 2)
        )

        # 右眼区域处理
        right_region_mask = (
                (x_grid >= right_center[0] - eye_region_width / 4) &
                (x_grid <= right_center[0] + eye_region_width / 2) &
                (y_grid >= right_center[1] - eye_region_height / 2) &
                (y_grid <= right_center[1] + eye_region_height / 2)
        )

        # 左眼区域：向左移动（减小眼距时向右）
        if np.any(left_region_mask):
            # 计算到左眼中心的距离，用于渐变效果
            left_dx = x_grid - left_center[0]
            left_distance_factor = np.exp(
                -((x_grid - left_center[0]) ** 2 + (y_grid - left_center[1]) ** 2) / (eye_region_width ** 2 / 4))
            left_shift = -offset_factor * eye_distance * left_distance_factor
            new_x[left_region_mask] = x_grid[left_region_mask] + left_shift[left_region_mask]

        # 右眼区域：向右移动（减小眼距时向左）
        if np.any(right_region_mask):
            # 计算到右眼中心的距离，用于渐变效果
            right_dx = x_grid - right_center[0]
            right_distance_factor = np.exp(
                -((x_grid - right_center[0]) ** 2 + (y_grid - right_center[1]) ** 2) / (eye_region_width ** 2 / 4))
            right_shift = offset_factor * eye_distance * right_distance_factor
            new_x[right_region_mask] = x_grid[right_region_mask] + right_shift[right_region_mask]

        # 边界检查
        new_x = np.clip(new_x, 0, w - 1)
        new_y = np.clip(new_y, 0, h - 1)

        # 重映射
        result = cv2.remap(result, new_x, new_y, cv2.INTER_LINEAR)

        return result

    def beauty_filter(self, frame, smooth=5, whiten=5, blush=2):
        """原有的美颜滤镜功能"""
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

    def process_frame(self, frame, smooth=5, whiten=5, blush=2, eye_enlarge=0, eye_distance=0):
        """处理单帧图像"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        processed_frame = frame.copy()

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 获取眼部关键点
                landmarks = face_landmarks.landmark
                left_eye_points, right_eye_points = self.get_eye_landmarks(landmarks, frame.shape)

                # 眼部变形处理
                if eye_enlarge > 0:
                    # 左眼放大
                    left_center, left_radius = self.get_eye_center_and_radius(left_eye_points)
                    processed_frame = self.enlarge_eye(processed_frame, left_center, left_radius, eye_enlarge)

                    # 右眼放大
                    right_center, right_radius = self.get_eye_center_and_radius(right_eye_points)
                    processed_frame = self.enlarge_eye(processed_frame, right_center, right_radius, eye_enlarge)

                if eye_distance != 0:
                    # 调整眼距
                    left_center, _ = self.get_eye_center_and_radius(left_eye_points)
                    right_center, _ = self.get_eye_center_and_radius(right_eye_points)
                    processed_frame = self.adjust_eye_distance(processed_frame, left_center, right_center, eye_distance)

        # 应用原有美颜效果
        processed_frame = self.beauty_filter(processed_frame, smooth, whiten, blush)

        return processed_frame


def nothing(x):
    pass


def main():
    # 初始化美颜相机
    beauty_cam = BeautyCameraEnhanced()

    # 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 创建控制面板
    cv2.namedWindow("Enhanced Beauty Camera")

    # 原有美颜控制
    cv2.createTrackbar("Smooth", "Enhanced Beauty Camera", 5, 30, nothing)  # 磨皮强度
    cv2.createTrackbar("Whiten", "Enhanced Beauty Camera", 5, 30, nothing)  # 美白程度
    cv2.createTrackbar("Blush", "Enhanced Beauty Camera", 2, 10, nothing)  # 红润程度

    # 新增眼部调整控制
    cv2.createTrackbar("Eye Size", "Enhanced Beauty Camera", 0, 10, nothing)  # 眼睛大小 (0-10)
    cv2.createTrackbar("Eye Distance", "Enhanced Beauty Camera", 5, 10, nothing)  # 眼距调整 (0-10, 5为中间值)

    print("控制说明:")
    print("- Eye Size: 0=正常, 1-10=放大眼睛")
    print("- Eye Distance: 0-4=眼距变小, 5=正常, 6-10=眼距变大")
    print("- 按 'q' 键退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 从滑动条读取参数
        smooth = cv2.getTrackbarPos("Smooth", "Enhanced Beauty Camera")
        whiten = cv2.getTrackbarPos("Whiten", "Enhanced Beauty Camera")
        blush = cv2.getTrackbarPos("Blush", "Enhanced Beauty Camera")
        eye_enlarge = cv2.getTrackbarPos("Eye Size", "Enhanced Beauty Camera")
        eye_distance_raw = cv2.getTrackbarPos("Eye Distance", "Enhanced Beauty Camera")

        # 将眼距滑动条值转换为实际调整值 (5为中心点)
        eye_distance = eye_distance_raw - 5

        # 处理帧
        try:
            beauty_frame = beauty_cam.process_frame(
                frame, smooth, whiten, blush, eye_enlarge, eye_distance
            )
            cv2.imshow("Enhanced Beauty Camera", beauty_frame)
        except Exception as e:
            print(f"处理帧时出错: {e}")
            cv2.imshow("Enhanced Beauty Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()