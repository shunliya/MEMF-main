import yaml
import os
import glob
from pathlib import Path

# ================= 配置区域 =================
yaml_path = 'data/nwpu_poly.yaml'  # 你的 yaml 路径


# ===========================================

def check():
    print(f"正在检查配置文件: {yaml_path}")

    # 1. 读取 YAML 中的类别
    try:
        with open(yaml_path, encoding='utf-8') as f:
            data = yaml.safe_load(f)
        names = data.get('names', [])
        train_path = data.get('train', '')
        print(f"✅ YAML 包含 {len(names)} 个类别: {names}")
        print(f"📂 训练集路径: {train_path}")
    except Exception as e:
        print(f"❌ 读取 YAML 失败: {e}")
        return

    # 2. 寻找一个标签文件
    # 假设标签在图片同级目录的 labelTxt 文件夹，或者替换 images 为 labelTxt
    # 这里尝试一种常见的替换逻辑，你需要根据实际情况调整
    if isinstance(train_path, list):
        check_dir = train_path[0]
    else:
        check_dir = train_path

    # 尝试找到 labelTxt 目录
    label_dir = Path(check_dir).parent / 'labelTxt'
    if not label_dir.exists():
        # 尝试原地查找 txt
        label_files = glob.glob(os.path.join(check_dir, '*.txt'))
    else:
        label_files = glob.glob(os.path.join(label_dir, '*.txt'))

    if not label_files:
        print(f"❌ 在 {check_dir} 附近未找到 .txt 标签文件！请检查路径结构。")
        return

    sample_file = label_files[0]
    print(f"🔎 检查第一个标签文件: {sample_file}")

    # 3. 校验内容
    with open(sample_file, 'r') as f:
        lines = f.readlines()

    if not lines:
        print("❌ 警告：标签文件是空的！")
        return

    print(f"📄 文件内容示例 (第一行): {lines[0].strip()}")

    # DOTA 格式通常是: x1 y1 x2 y2 x3 y3 x4 y4 class difficulty
    parts = lines[0].strip().split()
    if len(parts) < 9:
        print(f"❌ 格式错误：每行应该至少有9列，但这里只有 {len(parts)} 列。")
        return

    class_name = parts[8]  # 第9列是类别名
    print(f"️ 提取到的类别名: '{class_name}'")

    if class_name in names:
        print(f"✅ 匹配成功！类别 '{class_name}' 在 YAML配置中。")
    else:
        print(f"❌ 匹配失败！类别 '{class_name}' 不在 YAML 的 names 列表中。")
        print("   -> 这就是导致报错的原因！请修改 YAML 里的 names。")


if __name__ == '__main__':
    check()