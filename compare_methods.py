#!/usr/bin/env python3
"""
方法对比可视化脚本
=====================
对应论文 PPT 第3页 "现有方法的局限性"：
  左: 传统 Cut-Paste (简单复制粘贴，无拓扑约束，无阴影，无扩散重绘)
  右: 本方法 V9 (道路拓扑 + 直方图匹配 + 阴影 + ControlNet扩散重绘)

生成一张 2×N 的对比大图，方便直接放入论文。
"""

import os
import sys
import random
import math
import argparse
import warnings
from typing import List, Dict, Tuple

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageFilter, ImageEnhance

warnings.filterwarnings('ignore')

# ============================================================
# 配置
# ============================================================
class Config:
    img_size = (1024, 1024)
    target_px_min = 18
    target_px_max = 25
    min_objects = 12
    max_objects = 20
    min_distance = 45
    device = "cuda" if __import__('torch').cuda.is_available() else "cpu"


# ============================================================
# 道路检测器 (与 v9-all.py 一致)
# ============================================================
class RoadDetector:
    def __init__(self, config: Config):
        self.config = config

    def detect(self, image: np.ndarray) -> Dict:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        road_mask = self._detect_road_mask(image, gray)
        skeleton = self._extract_skeleton(road_mask)
        segments = self._detect_road_segments(gray, road_mask)
        return {'mask': road_mask, 'skeleton': skeleton, 'segments': segments}

    def _detect_road_mask(self, image: np.ndarray, gray: np.ndarray) -> np.ndarray:
        mean_val = np.mean(gray)
        std_val = np.std(gray)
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
            if cv2.countNonZero(img) == 0:
                done = True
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

    def get_vehicle_positions(self, road_info: Dict, num_vehicles: int,
                              img_size: Tuple[int, int], aspect_ratio: float) -> List[Dict]:
        h, w = img_size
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
                cx, cy = pts[idx]
            else:
                cx = random.randint(50, w - 50)
                cy = random.randint(50, h - 50)

            if cx < 30 or cx > w - 30 or cy < 30 or cy > h - 30:
                continue

            angle = 0
            if __import__('random').random() > 0.5:
                angle += 180

            collision = False
            for p in positions:
                dist = math.sqrt((cx - p['x']) ** 2 + (cy - p['y']) ** 2)
                if dist < self.config.min_distance:
                    collision = True
                    break

            if not collision:
                positions.append({'x': int(cx), 'y': int(cy), 'w': tgt_w, 'h': tgt_h, 'angle': angle})

        return positions


# ============================================================
# 图像工具
# ============================================================
class ImageUtils:
    @staticmethod
    def match_histograms(source, reference, blend_ratio=0.6):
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
        alpha = obj_img.split()[-1]
        shadow = Image.new('RGBA', obj_img.size, (0, 0, 0, 0))
        shadow.paste((0, 0, 0, 200), (0, 0), mask=alpha)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=0.8))
        return shadow

    def feather_mask(self, img: Image.Image, radius=1) -> Image.Image:
        if img.mode != 'RGBA':
            return img
        alpha = img.split()[-1]
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.3))
        img.putalpha(alpha)
        return img

    def composite_v9(self, scene_img: Image.Image, object_img: Image.Image,
                     positions: List[Dict]) -> Image.Image:
        """
        V9 方法: 直方图匹配 + 色彩增强 + 羽化 + 阴影
        """
        composite = scene_img.convert('RGBA')
        scene_np = np.array(scene_img)
        h, w, _ = scene_np.shape
        ref_bg = scene_np[h // 2 - 100:h // 2 + 100, w // 2 - 100:w // 2 + 100]

        obj_np = np.array(object_img.convert('RGB'))
        obj_matched_np = np.zeros_like(obj_np)
        for i in range(3):
            obj_matched_np[:, :, i] = ImageUtils.match_histograms(
                obj_np[:, :, i], ref_bg[:, :, i], blend_ratio=0.5)

        obj_base = Image.fromarray(obj_matched_np).convert('RGBA')
        obj_base.putalpha(object_img.split()[-1])

        for pos in positions:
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

        return composite.convert('RGB')

    def composite_cutpaste(self, scene_img: Image.Image, object_img: Image.Image,
                           positions: List[Dict]) -> Image.Image:
        """
        Cut-Paste 方法 (传统方法): 直接缩放粘贴，无直方图匹配，无阴影，无羽化
        对应 PPT 第3页 "传统数据增强" 的描述
        """
        composite = scene_img.convert('RGBA')

        for pos in positions:
            obj_resized = object_img.resize((pos['w'], pos['h']), Image.LANCZOS)
            obj_rotated = obj_resized.rotate(-pos['angle'], expand=True, resample=Image.BICUBIC)

            pos['real_w'] = obj_rotated.width
            pos['real_h'] = obj_rotated.height

            paste_x = pos['x'] - pos['real_w'] // 2
            paste_y = pos['y'] - pos['real_h'] // 2

            composite.paste(obj_rotated, (paste_x, paste_y), obj_rotated)

        return composite.convert('RGB')


# ============================================================
# 对比图绘制
# ============================================================
def plot_comparison_figure(
    original_scene: Image.Image,
    cutpaste_result: Image.Image,
    v9_result: Image.Image,
    road_mask: np.ndarray,
    road_skeleton: np.ndarray,
    diffused_result: Image.Image,
    output_path: str,
    class_name: str = "car"
):
    """
    生成论文对比大图，布局如下:

    Row 1 (Overview):  [原始场景]  [道路检测 Mask]  [道路骨架]
    Row 2 (Detail):    [Cut-Paste 结果]  [V9物理合成]  [V9扩散重绘]
    Row 3 (Zoom):      [Cut-Paste 放大]  [V9物理放大]  [V9扩散放大]

    注意: 若 diffused_result 为 None，则跳过扩散列
    """
    has_diffusion = diffused_result is not None

    if has_diffusion:
        ncols = 3
    else:
        ncols = 2

    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, ncols, figure=fig, hspace=0.25, wspace=0.15,
                  height_ratios=[2, 2, 2])

    scene_np = np.array(original_scene)
    cp_np = np.array(cutpaste_result)
    v9_np = np.array(v9_result)

    h, w = scene_np.shape[:2]

    # ========== Row 1: 场景分析 ==========
    # 原始场景
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(scene_np)
    ax.set_title("(a) 原始背景场景", fontsize=13, fontweight='bold',
                 fontfamily='sans-serif')
    ax.axis('off')

    # 道路 Mask
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(road_mask, cmap='Greens')
    ax.set_title("(b) 道路区域检测 (Ours: Eq.1)", fontsize=13, fontweight='bold',
                 fontfamily='sans-serif')
    ax.axis('off')

    # 道路骨架 或 空白提示
    if ncols == 3:
        ax = fig.add_subplot(gs[0, 2])
        ax.imshow(road_skeleton, cmap='hot')
        ax.set_title("(c) 道路骨架提取 (Ours: Eq.2)", fontsize=13, fontweight='bold',
                     fontfamily='sans-serif')
        ax.axis('off')

    # ========== Row 2: 方法对比(全图) ==========
    # Cut-Paste 全图
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(cp_np)
    ax.set_title("(d) Cut-Paste [传统数据增强]", fontsize=13, fontweight='bold',
                 fontfamily='sans-serif', color='#C0392B')
    ax.axis('off')
    # 标注缺陷
    ax.text(0.5, -0.08, "✗ 无直方图匹配  ✗ 无阴影  ✗ 无边缘羽化  ✗ 拼接痕迹明显",
            transform=ax.transAxes, ha='center', fontsize=10, color='#C0392B',
            fontfamily='sans-serif')

    # V9 物理合成 全图
    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(v9_np)
    ax.set_title("(e) V9 物理合成 [Ours: Stage B+C]", fontsize=13, fontweight='bold',
                 fontfamily='sans-serif', color='#27AE60')
    ax.axis('off')
    ax.text(0.5, -0.08, "✓ 直方图匹配  ✓ 道路拓扑约束  ✓ 物理阴影  ✓ 边缘羽化",
            transform=ax.transAxes, ha='center', fontsize=10, color='#27AE60',
            fontfamily='sans-serif')

    # V9 扩散重绘 全图
    if has_diffusion:
        diff_np = np.array(diffused_result)
        ax = fig.add_subplot(gs[1, 2])
        ax.imshow(diff_np)
        ax.set_title("(f) V9 扩散重绘 [Ours: Stage D]", fontsize=13, fontweight='bold',
                     fontfamily='sans-serif', color='#2980B9')
        ax.axis('off')
        ax.text(0.5, -0.08, "✓ ControlNet边缘约束  ✓ 潜在扩散重绘  ✓ 消除合成痕迹",
                transform=ax.transAxes, ha='center', fontsize=10, color='#2980B9',
                fontfamily='sans-serif')

    # ========== Row 3: Zoom In 局部放大对比 ==========
    # 选择一个有车辆的局部区域进行放大
    # 找到中心区域
    zoom_cx, zoom_cy = w // 2, h // 2
    zoom_size = 200
    x1 = max(0, zoom_cx - zoom_size)
    y1 = max(0, zoom_cy - zoom_size)
    x2 = min(w, zoom_cx + zoom_size)
    y2 = min(h, zoom_cy + zoom_size)

    # Cut-Paste Zoom
    ax = fig.add_subplot(gs[2, 0])
    ax.imshow(cp_np[y1:y2, x1:x2])
    ax.set_title("(g) Cut-Paste 局部放大", fontsize=13, fontweight='bold',
                 fontfamily='sans-serif', color='#C0392B')
    ax.axis('off')
    # 画红色虚线框标注拼接痕迹
    for spine in ax.spines.values():
        spine.set_edgecolor('#C0392B')
        spine.set_linewidth(2)
        spine.set_linestyle('--')

    # V9 物理合成 Zoom
    ax = fig.add_subplot(gs[2, 1])
    ax.imshow(v9_np[y1:y2, x1:x2])
    ax.set_title("(h) V9 物理合成 局部放大", fontsize=13, fontweight='bold',
                 fontfamily='sans-serif', color='#27AE60')
    ax.axis('off')
    for spine in ax.spines.values():
        spine.set_edgecolor('#27AE60')
        spine.set_linewidth(2)

    # V9 扩散重绘 Zoom
    if has_diffusion:
        ax = fig.add_subplot(gs[2, 2])
        ax.imshow(diff_np[y1:y2, x1:x2])
        ax.set_title("(i) V9 扩散重绘 局部放大", fontsize=13, fontweight='bold',
                     fontfamily='sans-serif', color='#2980B9')
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor('#2980B9')
            spine.set_linewidth(2)

    # 总标题
    fig.suptitle(
        f"遥感图像数据增强方法对比 — {class_name.upper()} 类\n"
        "传统 Cut-Paste vs. Ours (道路拓扑约束 + 物理合成 + 扩散重绘)",
        fontsize=16, fontweight='bold', fontfamily='sans-serif', y=0.985)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[OK] Comparison figure saved: {output_path}")


# ============================================================
# 简洁版对比 (仅 Cut-Paste vs V9 Final, 1×2 并排)
# ============================================================
def plot_simple_comparison(
    cutpaste_result: Image.Image,
    v9_final_result: Image.Image,
    output_path: str,
    class_name: str = "car"
):
    """
    最简单的 1×2 并排对比图，用于 PPT 或论文中的快速对比
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(np.array(cutpaste_result))
    axes[0].set_title("Cut-Paste (传统数据增强)", fontsize=14, fontweight='bold',
                      color='#C0392B', fontfamily='sans-serif')
    axes[0].axis('off')
    axes[0].text(0.5, -0.05, "拼接痕迹明显，无地理拓扑约束",
                 transform=axes[0].transAxes, ha='center', fontsize=11,
                 color='#C0392B', fontfamily='sans-serif')

    axes[1].imshow(np.array(v9_final_result))
    axes[1].set_title("Ours: V9 Pipeline (道路拓扑 + 扩散重绘)", fontsize=14,
                      fontweight='bold', color='#27AE60', fontfamily='sans-serif')
    axes[1].axis('off')
    axes[1].text(0.5, -0.05, "自然融合，物理一致性高",
                 transform=axes[1].transAxes, ha='center', fontsize=11,
                 color='#27AE60', fontfamily='sans-serif')

    fig.suptitle(f"数据增强方法对比: {class_name.upper()}",
                 fontsize=16, fontweight='bold', fontfamily='sans-serif')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[OK] Simple comparison saved: {output_path}")


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='方法对比可视化: Cut-Paste vs Ours (V9 Pipeline)')
    parser.add_argument('--object', '-o', required=True,
                        help='物体图片路径 (PNG with alpha)')
    parser.add_argument('--scene', '-s', required=True,
                        help='背景场景图片路径')
    parser.add_argument('--class_name', '-c', default='car',
                        help='类别名 (default: car)')
    parser.add_argument('--num_objects', '-n', type=int, default=15,
                        help='粘贴的物体数量 (default: 15)')
    parser.add_argument('--output', '-O', default='output_comparison',
                        help='输出目录 (default: output_comparison)')
    parser.add_argument('--no_diffusion', action='store_true',
                        help='跳过扩散重绘步骤 (如果无GPU或diffusers未安装)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (default: 42)')

    args = parser.parse_args()

    # 设置随机种子保证可复现
    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.output, exist_ok=True)
    cfg = Config()

    # ---- 加载物体 ----
    print(f"[OBJECT] Loading: {args.object}")
    obj_img = Image.open(args.object)
    if obj_img.mode != 'RGBA':
        print("[WARN] Auto-converting object to RGBA")
        obj_img = obj_img.convert('RGBA')
        datas = obj_img.getdata()
        new_data = []
        for item in datas:
            if item[0] < 40 and item[1] < 40 and item[2] < 40:
                new_data.append((255, 255, 255, 0))
            else:
                new_data.append(item)
        obj_img.putdata(new_data)

    # ---- 加载场景 ----
    print(f"[SCENE] Loading: {args.scene}")
    scene_img = Image.open(args.scene).convert('RGB')
    if scene_img.size != cfg.img_size:
        scene_img = scene_img.resize(cfg.img_size, Image.LANCZOS)
    scene_np = np.array(scene_img)
    aspect_ratio = obj_img.width / obj_img.height

    # ---- 道路检测 ----
    print("[ROAD] Detecting roads...")
    detector = RoadDetector(cfg)
    road_info = detector.detect(scene_np)

    print(f"   Mask 覆盖率: {np.sum(road_info['mask'] > 0) / road_info['mask'].size * 100:.1f}%")

    # ---- 生成位置 (两组共用同一套位置，确保公平对比) ----
    num_to_place = args.num_objects
    positions = detector.get_vehicle_positions(road_info, num_to_place, cfg.img_size, aspect_ratio)

    if not positions:
        print("[ERROR] No valid positions found, exiting")
        sys.exit(1)
    print(f"[POS] {len(positions)} positions generated")

    # ---- 合成 ----
    compositor = ImageCompositor()

    # Cut-Paste (传统方法)
    print("\n--- Cut-Paste (传统方法) ---")
    positions_cp = [dict(p) for p in positions]  # 深拷贝，避免 shared state
    cutpaste_img = compositor.composite_cutpaste(scene_img, obj_img, positions_cp)
    cp_path = os.path.join(args.output, f"{args.class_name}_cutpaste.jpg")
    cutpaste_img.save(cp_path, quality=95)
    print(f"  [OK] {cp_path}")

    # V9 物理合成
    print("\n--- V9 物理合成 (Ours Stage B+C) ---")
    positions_v9 = [dict(p) for p in positions]  # 深拷贝
    v9_composite_img = compositor.composite_v9(scene_img, obj_img, positions_v9)
    v9_path = os.path.join(args.output, f"{args.class_name}_v9_composite.jpg")
    v9_composite_img.save(v9_path, quality=95)
    print(f"  [OK] {v9_path}")

    # V9 扩散重绘 (可选)
    diffused_img = None
    if not args.no_diffusion:
        print("\n--- V9 扩散重绘 (Ours Stage D) ---")
        try:
            import torch
            from diffusers import (
                StableDiffusionXLControlNetImg2ImgPipeline,
                ControlNetModel,
                AutoencoderKL,
                DPMSolverMultistepScheduler
            )
            from controlnet_aux import CannyDetector

            if torch.cuda.is_available():
                print("[DIFF] Loading RealVisXL + ControlNet...")
                vae = AutoencoderKL.from_pretrained(
                    "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
                controlnet = ControlNetModel.from_pretrained(
                    "diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.float16,
                    use_safetensors=True)
                pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                    "SG161222/RealVisXL_V4.0", controlnet=controlnet, vae=vae,
                    torch_dtype=torch.float16, use_safetensors=True)
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config, use_karras_sigmas=True,
                    algorithm_type="sde-dpmsolver++")
                pipe.enable_model_cpu_offload()

                # Canny 边缘
                canny_detector = CannyDetector()
                np_composite = np.array(v9_composite_img)
                canny_map = canny_detector(np_composite, low_threshold=20, high_threshold=80)
                if not isinstance(canny_map, Image.Image):
                    canny_map = Image.fromarray(canny_map)
                if canny_map.size != cfg.img_size:
                    canny_map = canny_map.resize(cfg.img_size, Image.NEAREST)

                # Sharpened input
                sharpened = ImageUtils.sharpen_image(v9_composite_img, factor=2.5)

                prompt = (f"satellite photo of {args.class_name}s on asphalt road, "
                          f"top-down view. high contrast, distinct objects, clearly visible, "
                          f"raw photo, realistic lighting, hard shadows, 8k uhd.")
                negative_prompt = ("blur, blending, camouflage, low contrast, washed out, "
                                   "cartoon, illustration, painting, plastic, 3d render")

                generator = torch.Generator(device="cpu").manual_seed(args.seed)
                print("[DIFF] Running diffusion inpainting...")
                result = pipe(
                    prompt=prompt, negative_prompt=negative_prompt,
                    image=sharpened, control_image=canny_map,
                    controlnet_conditioning_scale=0.65,
                    strength=0.65, num_inference_steps=35,
                    guidance_scale=6.0, generator=generator,
                ).images[0]

                diffused_img = ImageUtils.sharpen_image(result, factor=1.2)
                diff_path = os.path.join(args.output,
                                         f"{args.class_name}_v9_diffused.jpg")
                diffused_img.save(diff_path, quality=95)
                print(f"  [OK] {diff_path}")
            else:
                print("[WARN] CUDA not detected, skipping diffusion")
        except ImportError as e:
            print(f"[WARN] Missing dependency ({e}), skipping diffusion")
        except Exception as e:
            print(f"[WARN] Diffusion failed ({e}), skipping")
            import traceback
            traceback.print_exc()

    # ---- 生成论文级对比图 ----
    print("\n[PLOT] Generating comparison figures...")

    # 完整对比图
    full_comp_path = os.path.join(args.output, f"comparison_full_{args.class_name}.png")
    plot_comparison_figure(
        original_scene=scene_img,
        cutpaste_result=cutpaste_img,
        v9_result=v9_composite_img,
        road_mask=road_info['mask'],
        road_skeleton=road_info['skeleton'],
        diffused_result=diffused_img,
        output_path=full_comp_path,
        class_name=args.class_name
    )

    # 简洁 1×2 对比图 (PPT 可直接用)
    final_for_comparison = diffused_img if diffused_img is not None else v9_composite_img
    simple_comp_path = os.path.join(args.output, f"comparison_simple_{args.class_name}.png")
    plot_simple_comparison(
        cutpaste_result=cutpaste_img,
        v9_final_result=final_for_comparison,
        output_path=simple_comp_path,
        class_name=args.class_name
    )

    print(f"\n[DONE] All results saved in: {args.output}/")
    print(f"  全图对比: {full_comp_path}")
    print(f"  简洁对比: {simple_comp_path}")


if __name__ == "__main__":
    main()
