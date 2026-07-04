#!/usr/bin/env python3
"""
遥感图像生成系统 V9.1 (论文可视化版)
=============================================
功能：
1. 执行 V9 的全套增强流程。
2. 自动生成论文方法章节所需的 Stage B, C, D 结构图。
"""

import os
import random
import warnings
import math
import argparse
from typing import Tuple, List, Dict

import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageEnhance, ImageOps

# Diffusers
from diffusers import (
    StableDiffusionXLControlNetImg2ImgPipeline,
    ControlNetModel,
    AutoencoderKL,
    DPMSolverMultistepScheduler
)
from controlnet_aux import CannyDetector

warnings.filterwarnings('ignore')


# ============================================================
# 配置类
# ============================================================
class Config:
    base_model_id = "SG161222/RealVisXL_V4.0"
    controlnet_id = "diffusers/controlnet-canny-sdxl-1.0"
    vae_id = "madebyollin/sdxl-vae-fp16-fix"
    img_size = (1024, 1024)
    target_px_min = 18
    target_px_max = 25
    min_objects = 12
    max_objects = 20
    min_distance = 45
    num_steps = 35
    guidance_scale = 6.0
    strength = 0.65
    controlnet_scale = 0.65
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = None


# ============================================================
# [新增] 论文可视化工具类
# ============================================================
class PaperVisualizer:
    """
    专门用于生成论文中 Stage B, C, D 的过程图
    """

    def __init__(self, output_dir):
        self.vis_dir = os.path.join(output_dir, "paper_visualizations")
        os.makedirs(self.vis_dir, exist_ok=True)

    def plot_stage_b(self, scene_rgb, mask, skeleton, positions, idx):
        """
        对应论文 B. 道路拓扑流形与目标初始化
        展示：背景 -> 道路掩码 -> 骨架 -> 采样点
        """
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # 1. 原始背景
        axes[0].imshow(scene_rgb)
        axes[0].set_title("Input Background $I_{bg}$")
        axes[0].axis('off')

        # 2. 道路掩码 (对应公式 1)
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title("Road Mask $M_{road}$ (Eq.1)")
        axes[1].axis('off')

        # 3. 骨架 (对应公式 2)
        axes[2].imshow(skeleton, cmap='jet')
        axes[2].set_title("Skeleton $S$ (Eq.2)")
        axes[2].axis('off')

        # 4. 采样点 (对应公式 3)
        axes[3].imshow(scene_rgb)
        if positions:
            pts = np.array([[p['x'], p['y']] for p in positions])
            axes[3].scatter(pts[:, 0], pts[:, 1], c='red', s=10, marker='x')
        axes[3].set_title("Sampled Points $P$ (Eq.3)")
        axes[3].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, f"{idx}_stage_B_topology.png"), dpi=150)
        plt.close()

    def plot_stage_c(self, obj_orig, obj_hist, shadow_layer, composite_phy, crop_box, idx):
        """
        对应论文 C. 特征自适应融合
        展示：原始物体 -> 直方图匹配 -> 阴影层 -> 物理粘贴效果(Zoom In)
        """
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        # 1. 原始物体
        axes[0].imshow(obj_orig)
        axes[0].set_title("Original Object $I_{obj}$")
        axes[0].axis('off')

        # 2. 直方图匹配后 (对应公式 4-5)
        axes[1].imshow(obj_hist)
        axes[1].set_title("Radiometric Adapt (Eq.4-5)")
        axes[1].axis('off')

        # 3. 阴影层 (对应公式 7)
        axes[2].imshow(shadow_layer, cmap='gray')
        axes[2].set_title("Shadow Layer $I_{shadow}$ (Eq.7)")
        axes[2].axis('off')

        # 4. 物理粘贴效果 (Zoom In)
        # 裁剪出包含车辆的局部区域
        cx, cy, cw, ch = crop_box
        pad = 50
        x1 = max(0, int(cx - cw / 2 - pad))
        y1 = max(0, int(cy - ch / 2 - pad))
        x2 = min(composite_phy.shape[1], int(cx + cw / 2 + pad))
        y2 = min(composite_phy.shape[0], int(cy + ch / 2 + pad))

        crop_phy = composite_phy[y1:y2, x1:x2]
        axes[3].imshow(crop_phy)
        axes[3].set_title("Physical Composite $I_{phy}$ (Eq.6)")
        axes[3].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, f"{idx}_stage_C_adaptation.png"), dpi=150)
        plt.close()

    def plot_stage_d(self, composite_phy, canny_edge, final_res, idx):
        """
        对应论文 D. 边缘约束下的潜在扩散重绘
        展示：物理合成图 -> Canny边缘 -> 最终结果
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. 物理合成图 Input
        axes[0].imshow(composite_phy)
        axes[0].set_title("Physical Input $I_{phy}$")
        axes[0].axis('off')

        # 2. 边缘条件 (对应公式 8)
        axes[1].imshow(canny_edge, cmap='gray')
        axes[1].set_title("Edge Constraint $C_{edge}$ (Eq.8)")
        axes[1].axis('off')

        # 3. 最终结果 (对应公式 9-10)
        axes[2].imshow(final_res)
        axes[2].set_title("Final Output (LDM Inpainting)")
        axes[2].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, f"{idx}_stage_D_diffusion.png"), dpi=150)
        plt.close()


# ============================================================
# 1. 道路检测器 (Stage B)
# ============================================================
class RoadDetector:
    def __init__(self, config: Config):
        self.config = config

    def detect(self, image: np.ndarray) -> Dict:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # [对应论文公式 1]
        road_mask = self._detect_road_mask(image, gray)
        # [对应论文公式 2]
        skeleton = self._extract_skeleton(road_mask)
        segments = self._detect_road_segments(gray, road_mask)

        return {
            'mask': road_mask,
            'skeleton': skeleton,
            'segments': segments
        }

    def _detect_road_mask(self, image: np.ndarray, gray: np.ndarray) -> np.ndarray:
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        # Eq.1: 基于统计阈值
        lower = max(0, mean_val - 0.6 * std_val)
        upper = min(255, mean_val + 1.6 * std_val)
        mask1 = ((gray >= lower) & (gray <= upper)).astype(np.uint8) * 255

        edges = cv2.Canny(gray, 30, 100)
        kernel_fill = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
        mask2 = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_fill)
        mask2 = cv2.bitwise_not(mask2)
        combined = cv2.bitwise_and(mask1, mask1)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        road_mask = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_close)
        return road_mask

    def _extract_skeleton(self, road_mask: np.ndarray) -> np.ndarray:
        # Eq.2: 距离变换 + 骨架提取
        dist = cv2.distanceTransform(road_mask, cv2.DIST_L2, 5)
        skeleton = np.zeros_like(road_mask)
        cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)
        skeleton[dist > 0.4] = 255
        return self._manual_thinning(skeleton)

    def _manual_thinning(self, img):
        skel = np.zeros(img.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        done = False
        while not done:
            eroded = cv2.erode(img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, temp)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded.copy()
            if cv2.countNonZero(img) == 0: done = True
        return skel

    def _detect_road_segments(self, gray: np.ndarray, road_mask: np.ndarray) -> List[Dict]:
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.bitwise_and(edges, edges, mask=road_mask)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=40, maxLineGap=20)
        segments = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                segments.append({'center': ((x1 + x2) / 2, (y1 + y2) / 2), 'angle': angle})
        return segments

    def get_vehicle_positions(self, road_info: Dict, num_vehicles: int, img_size: Tuple[int, int],
                              aspect_ratio: float) -> List[Dict]:
        # [对应论文公式 3] 空间点过程与排斥约束
        h, w = img_size
        skeleton = road_info['skeleton']
        segments = road_info['segments']

        y_idxs, x_idxs = np.where(road_info['mask'] > 0)
        if len(x_idxs) == 0:
            pts = []
        else:
            pts = list(zip(x_idxs, y_idxs))
            random.shuffle(pts)

        positions = []
        max_attempts = num_vehicles * 100
        attempts = 0

        while len(positions) < num_vehicles and attempts < max_attempts:
            attempts += 1
            tgt_w = random.randint(self.config.target_px_min, self.config.target_px_max)
            tgt_h = int(tgt_w / aspect_ratio)
            tgt_h = max(8, tgt_h)

            if pts:
                idx = random.randint(0, len(pts) - 1)
                cy, cx = pts[idx]
            else:
                cx = random.randint(50, w - 50)
                cy = random.randint(50, h - 50)

            if cx < 30 or cx > w - 30 or cy < 30 or cy > h - 30: continue

            angle = 0
            if segments:
                min_d = float('inf')
                for seg in segments:
                    d = math.sqrt((cx - seg['center'][0]) ** 2 + (cy - seg['center'][1]) ** 2)
                    if d < min_d:
                        min_d = d
                        angle = seg['angle']
                    if min_d < 50: break
                if random.random() > 0.5: angle += 180
            else:
                angle = random.uniform(0, 360)

            # Eq.3: 排斥约束 (min_distance)
            collision = False
            for p in positions:
                dist = math.sqrt((cx - p['x']) ** 2 + (cy - p['y']) ** 2)
                if dist < self.config.min_distance:
                    collision = True;
                    break

            if not collision:
                positions.append({'x': int(cx), 'y': int(cy), 'w': tgt_w, 'h': tgt_h, 'angle': angle})

        return positions


# ============================================================
# 2. 图像处理与合成 (Stage C)
# ============================================================
class ImageUtils:
    @staticmethod
    def match_histograms(source, reference, blend_ratio=0.6):
        # [对应论文公式 4 & 5]
        oldshape = source.shape
        source_flat = source.ravel()
        reference_flat = reference.ravel()

        s_values, bin_idx, s_counts = np.unique(source_flat, return_inverse=True, return_counts=True)
        r_values, r_counts = np.unique(reference_flat, return_counts=True)
        s_quantiles = np.cumsum(s_counts).astype(np.float64) / s_counts.sum()
        r_quantiles = np.cumsum(r_counts).astype(np.float64) / r_counts.sum()
        interp_t_values = np.interp(s_quantiles, r_quantiles, r_values)
        matched = interp_t_values[bin_idx].reshape(oldshape).astype('uint8')
        return cv2.addWeighted(source, 1 - blend_ratio, matched, blend_ratio, 0)

    @staticmethod
    def augment_object(img: Image.Image) -> Image.Image:
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0.7, 1.3))
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(random.uniform(0.9, 1.4))
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(random.uniform(0.5, 1.5))
        return img

    @staticmethod
    def sharpen_image(image_pil, factor=2.0):
        enhancer = ImageEnhance.Sharpness(image_pil)
        return enhancer.enhance(factor)


class ImageCompositor:
    def create_shadow(self, obj_img: Image.Image) -> Image.Image:
        # [对应论文公式 7] 阴影生成
        alpha = obj_img.split()[-1]
        shadow = Image.new('RGBA', obj_img.size, (0, 0, 0, 0))
        shadow.paste((0, 0, 0, 200), (0, 0), mask=alpha)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=0.8))
        return shadow

    def feather_mask(self, img: Image.Image, radius=1) -> Image.Image:
        if img.mode != 'RGBA': return img
        alpha = img.split()[-1]
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.3))
        img.putalpha(alpha)
        return img

    def composite(self, scene_img: Image.Image, object_img: Image.Image, positions: List[Dict]) -> Tuple[
        Image.Image, Dict]:
        composite = scene_img.convert('RGBA')
        scene_np = np.array(scene_img)
        h, w, _ = scene_np.shape
        ref_bg = scene_np[h // 2 - 100:h // 2 + 100, w // 2 - 100:w // 2 + 100]

        # 计算直方图匹配 (Stage C Vis Data)
        obj_np = np.array(object_img.convert('RGB'))
        obj_matched_np = np.zeros_like(obj_np)
        for i in range(3):
            obj_matched_np[:, :, i] = ImageUtils.match_histograms(obj_np[:, :, i], ref_bg[:, :, i], blend_ratio=0.5)

        # 收集可视化数据 (只拿第一个物体做演示)
        vis_data_c = {
            'obj_orig': obj_np,
            'obj_hist': obj_matched_np,
            'shadow': None,  # 稍后填充
            'crop_box': None
        }

        obj_base = Image.fromarray(obj_matched_np).convert('RGBA')
        obj_base.putalpha(object_img.split()[-1])

        for idx, pos in enumerate(positions):
            obj_varied = ImageUtils.augment_object(obj_base)
            obj_tiny = obj_varied.resize((pos['w'], pos['h']), Image.LANCZOS)
            obj_tiny = self.feather_mask(obj_tiny)
            shadow_tiny = self.create_shadow(obj_tiny)

            obj_rotated = obj_tiny.rotate(-pos['angle'], expand=True, resample=Image.BICUBIC)
            shadow_rotated = shadow_tiny.rotate(-pos['angle'], expand=True, resample=Image.BICUBIC)

            pos['real_w'] = obj_rotated.width
            pos['real_h'] = obj_rotated.height

            paste_x = pos['x'] - pos['real_w'] // 2
            paste_y = pos['y'] - pos['real_h'] // 2

            shadow_offset = 2
            composite.paste(shadow_rotated, (paste_x + shadow_offset, paste_y + shadow_offset), shadow_rotated)
            composite.paste(obj_rotated, (paste_x, paste_y), obj_rotated)

            # 记录第一个车的可视化信息
            if idx == 0:
                vis_data_c['shadow'] = np.array(shadow_rotated)
                vis_data_c['crop_box'] = (pos['x'], pos['y'], pos['real_w'], pos['real_h'])

        return composite.convert('RGB'), vis_data_c


# ============================================================
# 3. 生成器 (Stage D)
# ============================================================
class RealVisGenerator:
    def __init__(self, config: Config):
        self.cfg = config
        self.pipeline = None
        self.canny_detector = CannyDetector()

    def load_models(self):
        if self.pipeline: return
        print(f"🚀 加载 RealVisXL...")
        vae = AutoencoderKL.from_pretrained(self.cfg.vae_id, torch_dtype=torch.float16)
        controlnet = ControlNetModel.from_pretrained(
            self.cfg.controlnet_id, torch_dtype=torch.float16, use_safetensors=True
        )
        self.pipeline = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            self.cfg.base_model_id, controlnet=controlnet, vae=vae,
            torch_dtype=torch.float16, use_safetensors=True
        )
        self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipeline.scheduler.config, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++"
        )
        self.pipeline.enable_model_cpu_offload()

    def get_canny_image(self, image: Image.Image) -> Image.Image:
        # [对应论文公式 8] Canny 边缘提取
        img_np = np.array(image)
        detected_map = self.canny_detector(img_np, low_threshold=20, high_threshold=80)
        if not isinstance(detected_map, Image.Image):
            detected_map = Image.fromarray(detected_map)
        if detected_map.size != self.cfg.img_size:
            detected_map = detected_map.resize(self.cfg.img_size, Image.NEAREST)
        return detected_map

    def generate(self, composite_image: Image.Image, class_name: str, seed: int = None) -> Tuple[
        Image.Image, Image.Image]:
        self.load_models()
        canny_image = self.get_canny_image(composite_image)
        input_image = ImageUtils.sharpen_image(composite_image, factor=2.5)

        prompt = (f"satellite photo of {class_name}s on asphalt road, top-down view. "
                  f"high contrast, distinct objects, clearly visible, "
                  f"raw photo, realistic lighting, hard shadows, 8k uhd.")
        negative_prompt = ("blur, blending, camouflage, low contrast, washed out, "
                           "cartoon, illustration, painting, plastic, 3d render")

        if seed is None: seed = random.randint(0, 2 ** 32 - 1)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        print(f"⚡ 渲染中... (Strength: {self.cfg.strength})")
        # [对应论文公式 9 & 10] 扩散重绘
        result = self.pipeline(
            prompt=prompt, negative_prompt=negative_prompt, image=input_image,
            control_image=canny_image, controlnet_conditioning_scale=self.cfg.controlnet_scale,
            strength=self.cfg.strength, num_inference_steps=self.cfg.num_steps,
            guidance_scale=self.cfg.guidance_scale, generator=generator,
        ).images[0]

        return result, canny_image


# ============================================================
# 主流程
# ============================================================
class UltimateAugmentation:
    def __init__(self):
        self.cfg = Config()
        self.detector = RoadDetector(self.cfg)
        self.compositor = ImageCompositor()
        self.generator = RealVisGenerator(self.cfg)

    def run(self, obj_path, scene_path, output_dir, count, class_name):
        os.makedirs(output_dir, exist_ok=True)
        # 初始化论文可视化器
        self.vis = PaperVisualizer(output_dir)

        print(f"📦 启动 V9.1 (论文可视化版): {class_name}")

        try:
            obj_img = Image.open(obj_path)
            if obj_img.mode != 'RGBA':
                print("⚠️ 自动转换物体为 RGBA 模式")
                obj_img = obj_img.convert('RGBA')
                datas = obj_img.getdata()
                new_data = []
                for item in datas:
                    if item[0] < 40 and item[1] < 40 and item[2] < 40:
                        new_data.append((255, 255, 255, 0))
                    else:
                        new_data.append(item)
                obj_img.putdata(new_data)
        except Exception as e:
            print(f"❌ 错误: {e}")
            return

        scene_img = Image.open(scene_path).convert('RGB')
        if scene_img.size != self.cfg.img_size:
            scene_img = scene_img.resize(self.cfg.img_size, Image.LANCZOS)

        aspect_ratio = obj_img.width / obj_img.height

        print("🛣️ 正在分析道路结构...")
        scene_np = np.array(scene_img)
        road_info = self.detector.detect(scene_np)

        for i in range(count):
            print(f"\n🎨 生成 {i + 1}/{count}")
            num_to_place = random.randint(self.cfg.min_objects, self.cfg.max_objects)

            # Stage B 逻辑
            positions = self.detector.get_vehicle_positions(road_info, num_to_place, self.cfg.img_size, aspect_ratio)

            if not positions:
                print("⚠️ 未找到有效位置，跳过此张")
                continue

            # 【可视化 Stage B】
            if i == 0:  # 只生成第一张的可视化图，避免刷屏
                print("   📊 生成 Stage B 结构图...")
                self.vis.plot_stage_b(scene_np, road_info['mask'], road_info['skeleton'], positions, i)

            # Stage C 逻辑
            composite_img, vis_data_c = self.compositor.composite(scene_img, obj_img, positions)

            # 【可视化 Stage C】
            if i == 0 and vis_data_c['shadow'] is not None:
                print("   📊 生成 Stage C 结构图...")
                self.vis.plot_stage_c(
                    vis_data_c['obj_orig'],
                    vis_data_c['obj_hist'],
                    vis_data_c['shadow'],
                    np.array(composite_img),
                    vis_data_c['crop_box'],
                    i
                )

            seed = random.randint(0, 1000000)

            # Stage D 逻辑
            final_img, canny_edge = self.generator.generate(composite_img, class_name, seed)

            # 【可视化 Stage D】
            if i == 0:
                print("   📊 生成 Stage D 结构图...")
                self.vis.plot_stage_d(np.array(composite_img), np.array(canny_edge), np.array(final_img), i)

            final_img_sharp = ImageUtils.sharpen_image(final_img, factor=1.2)

            name_base = f"v9_{class_name}_{i + 1}"
            img_out = os.path.join(output_dir, f"{name_base}.jpg")
            txt_out = os.path.join(output_dir, f"{name_base}.txt")

            final_img_sharp.save(img_out, quality=95)
            self.save_labels(positions, self.cfg.img_size, txt_out)
            print(f"  ✅ {txt_out}")

    def save_labels(self, positions, img_size, path):
        w_img, h_img = img_size
        with open(path, 'w') as f:
            for pos in positions:
                real_w = pos.get('real_w', pos['w'])
                real_h = pos.get('real_h', pos['h'])
                cx = pos['x'] / w_img
                cy = pos['y'] / h_img
                w = real_w / w_img
                h = real_h / h_img
                f.write(f"0 {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--object', '-o', required=True, help='物体图片')
    parser.add_argument('--scene', '-s', required=True, help='背景图片')
    parser.add_argument('--class_name', '-c', default='car', help='类别名')
    parser.add_argument('--count', '-n', type=int, default=1)  # 默认生成1张测试
    parser.add_argument('--output', '-O', default='output_vis')

    args = parser.parse_args()

    app = UltimateAugmentation()
    app.run(args.object, args.scene, args.output, args.count, args.class_name)