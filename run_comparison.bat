@echo off
REM ==============================================================
REM 方法对比可视化 — Windows 一键启动脚本
REM 对应论文 PPT 第3页 "现有方法的局限性"
REM Cut-Paste vs Ours (V9 Pipeline)
REM ==============================================================

REM ---------- 配置参数 (按需修改) ----------
set OBJECT_IMG=path\to\your\object.png
set SCENE_IMG=path\to\your\scene.jpg
set CLASS_NAME=car
set NUM_OBJECTS=15
set OUTPUT_DIR=output_comparison
set SEED=42

REM ---------- GPU / CPU 控制 ----------
REM 如果没有 GPU 或 diffusers 未安装，设置 USE_DIFFUSION=--no_diffusion 跳过扩散步骤
set USE_DIFFUSION=

REM ==============================================================
echo ==============================================
echo   方法对比可视化
echo   传统 Cut-Paste vs Ours (V9 Pipeline)
echo ==============================================
echo.
echo 物体图片:  %OBJECT_IMG%
echo 场景图片:  %SCENE_IMG%
echo 类别:      %CLASS_NAME%
echo 物体数量:  %NUM_OBJECTS%
echo 输出目录:  %OUTPUT_DIR%
echo.

python compare_methods.py ^
    --object "%OBJECT_IMG%" ^
    --scene "%SCENE_IMG%" ^
    --class_name "%CLASS_NAME%" ^
    --num_objects %NUM_OBJECTS% ^
    --output "%OUTPUT_DIR%" ^
    --seed %SEED% ^
    %USE_DIFFUSION%

echo.
echo ==============================================
echo   完成! 查看 "%OUTPUT_DIR%\" 目录:
echo   - comparison_full_%CLASS_NAME%.png   (完整对比大图)
echo   - comparison_simple_%CLASS_NAME%.png (简洁1x2对比图)
echo ==============================================
pause
