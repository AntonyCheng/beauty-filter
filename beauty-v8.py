import cv2
import mediapipe as mp
import numpy as np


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

        # 鼻子关键点索引
        self.nose_tip = 1  # 鼻尖
        self.nose_bridge = [6, 8, 9, 10, 151]  # 鼻梁
        self.left_nostril = [131, 134, 102]  # 左鼻翼
        self.right_nostril = [360, 363, 331]  # 右鼻翼
        self.nose_bottom = [2]  # 鼻子底部
        self.nose_sides = [48, 115, 131, 134, 102, 49, 220, 305, 278, 344, 360, 363, 331]  # 鼻翼周围

        # 嘴唇关键点索引
        # 上嘴唇外轮廓
        self.upper_lip_outer = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        # 下嘴唇外轮廓
        self.lower_lip_outer = [146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        # 上嘴唇内轮廓
        self.upper_lip_inner = [78, 81, 13, 82, 312, 311, 310, 415, 308, 324, 318]
        # 下嘴唇内轮廓
        self.lower_lip_inner = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]

        # 嘴唇完整轮廓（包含更多关键点以获得更好的效果）
        self.lip_indices = [
            # 外轮廓
            61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318,
            # 内轮廓
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
            # 嘴角和边缘点
            62, 81, 13, 82, 312, 311, 310, 415, 308, 78, 191, 80, 81, 82
        ]

        # 上下嘴唇分离的关键点
        self.upper_lip_all = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 78, 81, 13, 82, 312, 311, 310,
                              415]
        self.lower_lip_all = [146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 78, 95, 88, 178, 87, 14, 317, 402]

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

    def get_nose_landmarks(self, landmarks, img_shape):
        """获取鼻子关键点坐标"""
        h, w = img_shape[:2]

        # 鼻尖
        nose_tip = (int(landmarks[self.nose_tip].x * w), int(landmarks[self.nose_tip].y * h))

        # 左鼻翼
        left_nostril_points = []
        for idx in self.left_nostril:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            left_nostril_points.append([x, y])

        # 右鼻翼
        right_nostril_points = []
        for idx in self.right_nostril:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            right_nostril_points.append([x, y])

        # 鼻梁点
        nose_bridge_points = []
        for idx in self.nose_bridge:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            nose_bridge_points.append([x, y])

        # 鼻子周围点
        nose_side_points = []
        for idx in self.nose_sides:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            nose_side_points.append([x, y])

        return {
            'tip': nose_tip,
            'left_nostril': np.array(left_nostril_points),
            'right_nostril': np.array(right_nostril_points),
            'bridge': np.array(nose_bridge_points),
            'sides': np.array(nose_side_points)
        }

    def apply_lipstick(self, img, lip_landmarks, color_intensity, color_type='red'):
        """应用口红效果（支持多种颜色）"""
        if color_intensity <= 0:
            return img

        result = img.copy()
        h, w = img.shape[:2]

        # 获取嘴唇关键点
        upper_lip = lip_landmarks['upper_lip']
        lower_lip = lip_landmarks['lower_lip']

        # 创建嘴唇掩码
        mask = np.zeros((h, w), dtype=np.uint8)

        # 分别为上下嘴唇创建轮廓
        if len(upper_lip) > 2:
            cv2.fillPoly(mask, [upper_lip], 255)
        if len(lower_lip) > 2:
            cv2.fillPoly(mask, [lower_lip], 255)

        # 形态学操作填充空隙
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 创建渐变边缘
        mask = cv2.GaussianBlur(mask, (7, 7), 0)

        # 定义不同的口红颜色（BGR格式）
        lipstick_colors = {
            'red': (20, 20, 180),  # 经典红色
            'pink': (147, 20, 255),  # 粉色
            'coral': (80, 127, 255),  # 珊瑚色
            'burgundy': (20, 20, 139),  # 酒红色
            'nude': (121, 160, 221),  # 裸色
            'orange': (0, 165, 255),  # 橙色
            'plum': (139, 0, 139)  # 梅子色
        }

        # 获取选定的口红颜色
        lipstick_color = lipstick_colors.get(color_type, lipstick_colors['red'])

        # 创建口红颜色层
        lipstick_layer = result.copy()

        # 获取嘴唇区域的平均颜色（用于更自然的混合）
        lip_region = cv2.bitwise_and(result, result, mask=mask)
        lip_pixels = lip_region[mask > 0]
        if len(lip_pixels) > 0:
            avg_lip_color = np.mean(lip_pixels, axis=0)
        else:
            avg_lip_color = [100, 100, 100]

        # 创建颜色覆盖
        color_overlay = np.zeros_like(result)
        color_overlay[:] = lipstick_color

        # 根据原始嘴唇颜色调整口红颜色，使其更自然
        adjusted_color = (
            lipstick_color[0] * 0.7 + avg_lip_color[0] * 0.3,
            lipstick_color[1] * 0.7 + avg_lip_color[1] * 0.3,
            lipstick_color[2] * 0.7 + avg_lip_color[2] * 0.3
        )
        color_overlay[:] = adjusted_color

        # 使用掩码混合
        mask_normalized = mask.astype(np.float32) / 255.0
        mask_3channel = np.stack([mask_normalized] * 3, axis=2)

        # 根据强度调整混合比例
        blend_factor = min(color_intensity * 0.08, 0.7)  # 最多70%的口红效果

        # 应用口红颜色
        result = (result * (1 - mask_3channel * blend_factor) +
                  color_overlay * mask_3channel * blend_factor).astype(np.uint8)

        # 添加光泽效果（可选）
        if color_intensity > 5:
            # 创建高光层
            highlight = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(highlight)

            # 在嘴唇中心区域增加亮度
            center_mask = cv2.GaussianBlur(mask, (15, 15), 0)
            center_mask = (center_mask.astype(np.float32) / 255.0) * 0.3

            v_ch = cv2.add(v_ch, (center_mask * 30 * (color_intensity / 10)).astype(np.uint8))
            v_ch = np.clip(v_ch, 0, 255).astype(np.uint8)

            highlight = cv2.merge([h_ch, s_ch, v_ch])
            result = cv2.cvtColor(highlight, cv2.COLOR_HSV2BGR)

        return result

    def get_lip_landmarks(self, landmarks, img_shape):
        """获取嘴唇关键点坐标"""
        h, w = img_shape[:2]

        # 上嘴唇关键点
        upper_lip_points = []
        for idx in self.upper_lip_all:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            upper_lip_points.append([x, y])

        # 下嘴唇关键点
        lower_lip_points = []
        for idx in self.lower_lip_all:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            lower_lip_points.append([x, y])

        # 嘴唇中心点（用于定位）
        lip_center_x = int((landmarks[13].x + landmarks[14].x) * w / 2)
        lip_center_y = int((landmarks[13].y + landmarks[14].y) * h / 2)

        # 嘴角点
        left_corner = (int(landmarks[61].x * w), int(landmarks[61].y * h))
        right_corner = (int(landmarks[291].x * w), int(landmarks[291].y * h))

        return {
            'upper_lip': np.array(upper_lip_points),
            'lower_lip': np.array(lower_lip_points),
            'center': (lip_center_x, lip_center_y),
            'left_corner': left_corner,
            'right_corner': right_corner
        }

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

    def adjust_nose_width(self, img, nose_landmarks, strength):
        """调整鼻翼大小"""
        if strength == 0:
            return img

        result = img.copy()
        h, w = img.shape[:2]

        # 获取鼻子关键点
        nose_tip = nose_landmarks['tip']
        left_nostril = nose_landmarks['left_nostril']
        right_nostril = nose_landmarks['right_nostril']

        # 计算鼻翼中心点
        left_nostril_center = np.mean(left_nostril, axis=0).astype(int)
        right_nostril_center = np.mean(right_nostril, axis=0).astype(int)

        # 创建坐标网格
        x_coords = np.arange(w, dtype=np.float32)
        y_coords = np.arange(h, dtype=np.float32)
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)

        # 初始化新坐标
        new_x = x_grid.copy()
        new_y = y_grid.copy()

        # 调整强度
        scale_factor = strength * 0.02  # 控制调整幅度

        # 计算鼻翼宽度
        nostril_distance = abs(right_nostril_center[0] - left_nostril_center[0])
        effect_radius = nostril_distance * 0.8

        # 左鼻翼调整
        left_dx = x_grid - left_nostril_center[0]
        left_dy = y_grid - left_nostril_center[1]
        left_distance = np.sqrt(left_dx ** 2 + left_dy ** 2)
        left_mask = left_distance <= effect_radius

        # 创建渐变效果
        left_weight = np.exp(-(left_distance ** 2) / (effect_radius ** 2 / 2))
        left_shift = scale_factor * nostril_distance * left_weight

        # 左鼻翼：负值向内收缩，正值向外扩张
        new_x[left_mask] = x_grid[left_mask] - left_shift[left_mask]

        # 右鼻翼调整
        right_dx = x_grid - right_nostril_center[0]
        right_dy = y_grid - right_nostril_center[1]
        right_distance = np.sqrt(right_dx ** 2 + right_dy ** 2)
        right_mask = right_distance <= effect_radius

        # 创建渐变效果
        right_weight = np.exp(-(right_distance ** 2) / (effect_radius ** 2 / 2))
        right_shift = scale_factor * nostril_distance * right_weight

        # 右鼻翼：负值向内收缩，正值向外扩张
        new_x[right_mask] = x_grid[right_mask] + right_shift[right_mask]

        # 边界检查
        new_x = np.clip(new_x, 0, w - 1)
        new_y = np.clip(new_y, 0, h - 1)

        # 重映射
        result = cv2.remap(result, new_x, new_y, cv2.INTER_LINEAR)

        return result

    def adjust_nose_position(self, img, nose_landmarks, strength):
        """调整鼻子上下位置"""
        if strength == 0:
            return img

        result = img.copy()
        h, w = img.shape[:2]

        # 获取鼻子关键点
        nose_tip = nose_landmarks['tip']
        nose_bridge = nose_landmarks['bridge']
        nose_sides = nose_landmarks['sides']

        # 计算鼻子中心区域
        all_nose_points = np.vstack([nose_bridge, nose_sides])
        nose_center_x = int(np.mean(all_nose_points[:, 0]))
        nose_center_y = int(np.mean(all_nose_points[:, 1]))

        # 创建坐标网格
        x_coords = np.arange(w, dtype=np.float32)
        y_coords = np.arange(h, dtype=np.float32)
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)

        # 初始化新坐标
        new_x = x_grid.copy()
        new_y = y_grid.copy()

        # 调整强度，正值向上移动，负值向下移动
        move_factor = strength * 2  # 可调节移动幅度

        # 影响区域半径
        nose_height = np.max(all_nose_points[:, 1]) - np.min(all_nose_points[:, 1])
        effect_radius = nose_height * 1.2

        # 计算距离鼻子中心的距离
        dist_to_center = np.sqrt((x_grid - nose_center_x) ** 2 + (y_grid - nose_center_y) ** 2)
        mask = dist_to_center <= effect_radius

        # 创建渐变权重，距离中心越近，权重越大
        weight = np.exp(-(dist_to_center ** 2) / (effect_radius ** 2 / 2))

        # 计算新的y坐标，上移为减小y，所以上移是减去move_factor
        new_y[mask] = y_grid[mask] - move_factor * weight[mask]

        # 边界检查
        new_x = np.clip(new_x, 0, w - 1)
        new_y = np.clip(new_y, 0, h - 1)

        # 重映射变形
        result = cv2.remap(result, new_x, new_y, cv2.INTER_LINEAR)

        return result

    def adjust_lip_thickness(self, img, lip_landmarks, strength):
        """调整嘴唇厚度"""
        if strength == 0:
            return img

        result = img.copy()
        h, w = img.shape[:2]

        # 获取嘴唇关键点
        upper_lip = lip_landmarks['upper_lip']
        lower_lip = lip_landmarks['lower_lip']
        lip_center = lip_landmarks['center']
        left_corner = lip_landmarks['left_corner']
        right_corner = lip_landmarks['right_corner']

        # 创建坐标网格
        x_coords = np.arange(w, dtype=np.float32)
        y_coords = np.arange(h, dtype=np.float32)
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)

        # 初始化新坐标
        new_x = x_grid.copy()
        new_y = y_grid.copy()

        # 计算嘴唇的基本尺寸
        lip_width = abs(right_corner[0] - left_corner[0])
        upper_lip_height = abs(np.max(upper_lip[:, 1]) - np.min(upper_lip[:, 1]))
        lower_lip_height = abs(np.max(lower_lip[:, 1]) - np.min(lower_lip[:, 1]))

        # 调整强度因子
        thickness_factor = strength * 0.015  # 控制厚度调整的强度

        # 影响区域半径
        effect_radius = max(lip_width * 0.6, (upper_lip_height + lower_lip_height) * 1.5)

        # 计算到嘴唇中心的距离
        dist_to_center = np.sqrt((x_grid - lip_center[0]) ** 2 + (y_grid - lip_center[1]) ** 2)
        lip_mask = dist_to_center <= effect_radius

        # 创建渐变权重
        weight = np.exp(-(dist_to_center ** 2) / (effect_radius ** 2 / 3))

        # 上嘴唇调整：正值让嘴唇变厚（向下扩张），负值让嘴唇变薄（向上收缩）
        upper_lip_center_y = np.mean(upper_lip[:, 1])
        upper_lip_region = y_grid <= lip_center[1]  # 上嘴唇区域（y坐标小于嘴唇中心）
        upper_mask = lip_mask & upper_lip_region

        if np.any(upper_mask):
            # 对于上嘴唇，正值向下移动（增加厚度），负值向上移动（减少厚度）
            upper_adjustment = thickness_factor * lip_width * weight
            new_y[upper_mask] = y_grid[upper_mask] + upper_adjustment[upper_mask]

        # 下嘴唇调整：正值让嘴唇变厚（向下扩张），负值让嘴唇变薄（向上收缩）
        lower_lip_center_y = np.mean(lower_lip[:, 1])
        lower_lip_region = y_grid >= lip_center[1]  # 下嘴唇区域（y坐标大于嘴唇中心）
        lower_mask = lip_mask & lower_lip_region

        if np.any(lower_mask):
            # 对于下嘴唇，正值向下移动（增加厚度），负值向上移动（减少厚度）
            lower_adjustment = thickness_factor * lip_width * weight
            new_y[lower_mask] = y_grid[lower_mask] + lower_adjustment[lower_mask]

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
            blush_layer = frame.copy().astype(np.float32)
            blush_layer[:, :, 2] *= (1.0 + blush * 0.03)
            blush_layer = np.clip(blush_layer, 0, 255).astype(np.uint8)
            frame = cv2.addWeighted(frame, 0.85, blush_layer, 0.15, 0)

        return frame

    def process_frame(self, frame, smooth=5.0, whiten=5.0, blush=2.0, eye_enlarge=0.0, eye_distance=0.0,
                      nose_width=0.0, nose_position=0.0, lip_thickness=0.0, lipstick=0.0):
        """处理单帧图像"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        processed_frame = frame.copy()

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                left_eye_points, right_eye_points = self.get_eye_landmarks(landmarks, frame.shape)
                nose_landmarks = self.get_nose_landmarks(landmarks, frame.shape)
                lip_landmarks = self.get_lip_landmarks(landmarks, frame.shape)

                if eye_enlarge > 0:
                    left_center, left_radius = self.get_eye_center_and_radius(left_eye_points)
                    processed_frame = self.enlarge_eye(processed_frame, left_center, left_radius, eye_enlarge)
                    right_center, right_radius = self.get_eye_center_and_radius(right_eye_points)
                    processed_frame = self.enlarge_eye(processed_frame, right_center, right_radius, eye_enlarge)

                if eye_distance != 0:
                    left_center, _ = self.get_eye_center_and_radius(left_eye_points)
                    right_center, _ = self.get_eye_center_and_radius(right_eye_points)
                    processed_frame = self.adjust_eye_distance(processed_frame, left_center, right_center, eye_distance)

                if nose_width != 0:
                    processed_frame = self.adjust_nose_width(processed_frame, nose_landmarks, nose_width)

                if nose_position != 0:
                    processed_frame = self.adjust_nose_position(processed_frame, nose_landmarks, nose_position)

                if lip_thickness != 0:
                    processed_frame = self.adjust_lip_thickness(processed_frame, lip_landmarks, lip_thickness)

                # 添加口红效果
                if lipstick > 0:
                    processed_frame = self.apply_lipstick(processed_frame, lip_landmarks, lipstick)

        # 应用美颜滤镜
        processed_frame = self.beauty_filter(processed_frame, smooth, whiten, blush)

        return processed_frame


def nothing(x):
    pass


def main():
    beauty_cam = BeautyCameraEnhanced()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    cv2.namedWindow("Enhanced Beauty Camera")

    # 基础美颜参数（精度0.01）
    cv2.createTrackbar("Smooth", "Enhanced Beauty Camera", 500, 3000, nothing)  # 0-30.00，默认5.00
    cv2.createTrackbar("Whiten", "Enhanced Beauty Camera", 500, 3000, nothing)  # 0-30.00，默认5.00
    cv2.createTrackbar("Blush", "Enhanced Beauty Camera", 200, 1000, nothing)  # 0-10.00，默认2.00

    # 眼部调整参数（精度0.01）
    cv2.createTrackbar("Eye Size", "Enhanced Beauty Camera", 0, 400, nothing)  # 0-4.00，默认0.00
    cv2.createTrackbar("Eye Distance", "Enhanced Beauty Camera", 500, 600, nothing)  # 4.00-6.00，默认5.00

    # 鼻部调整参数（精度0.01）
    cv2.createTrackbar("Nose Width", "Enhanced Beauty Camera", 0, 500, nothing)  # 0-5.00，默认0.00
    cv2.createTrackbar("Nose Position", "Enhanced Beauty Camera", 500, 700, nothing)  # 3.00-7.00，默认5.00

    # 嘴唇调整参数（精度0.01）
    cv2.createTrackbar("Lip Thickness", "Enhanced Beauty Camera", 500, 600, nothing)  # 4.00-6.00，默认5.00

    # 添加口红参数
    cv2.createTrackbar("Lipstick", "Enhanced Beauty Camera", 0, 1000, nothing)  # 0-10.00，默认0.00

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 获取滑动条数值并转换为0.01精度
        smooth = cv2.getTrackbarPos("Smooth", "Enhanced Beauty Camera") / 100.0
        whiten = cv2.getTrackbarPos("Whiten", "Enhanced Beauty Camera") / 100.0
        blush = cv2.getTrackbarPos("Blush", "Enhanced Beauty Camera") / 100.0
        eye_enlarge = cv2.getTrackbarPos("Eye Size", "Enhanced Beauty Camera") / 100.0
        eye_distance_raw = cv2.getTrackbarPos("Eye Distance", "Enhanced Beauty Camera") / 100.0
        nose_width = cv2.getTrackbarPos("Nose Width", "Enhanced Beauty Camera") / 100.0
        nose_position_raw = cv2.getTrackbarPos("Nose Position", "Enhanced Beauty Camera") / 100.0
        lip_thickness_raw = cv2.getTrackbarPos("Lip Thickness", "Enhanced Beauty Camera") / 100.0
        lipstick = cv2.getTrackbarPos("Lipstick", "Enhanced Beauty Camera") / 100.0

        # 眼距调整：4.00-6.00范围，中值5.00对应调整值0
        eye_distance = eye_distance_raw - 5.0

        # 鼻子位置调整：3.00-7.00范围，中值5.00对应调整值0
        nose_position = nose_position_raw - 5.0

        # 嘴唇厚度调整：4.00-6.00范围，中值5.00对应调整值0
        lip_thickness = lip_thickness_raw - 5.0

        try:
            beauty_frame = beauty_cam.process_frame(
                frame, smooth, whiten, blush, eye_enlarge, eye_distance,
                nose_width, nose_position, lip_thickness, lipstick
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
