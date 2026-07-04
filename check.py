import os
import glob

# 你的那 2 张图片所在的路径
TARGET_DIR = r"D:\python-code\AOFS-main\datasets2\labels_1c\vehicle_10shot"


def check():
    files = glob.glob(os.path.join(TARGET_DIR, "*.txt"))
    if not files:
        print("❌ 路径下没找到 txt 文件！")
        return

    print(f"🔍 正在检查文件内容: {TARGET_DIR}")
    for f in files:
        with open(f, 'r') as file:
            line = file.readline().strip()
            if not line: continue
            class_id = line.split()[0]

            print(f"\n📄 文件: {os.path.basename(f)}")
            print(f"   -> 第一行内容: {line}")
            print(f"   -> 类别 ID 是: 【 {class_id} 】")

            if class_id == "0":
                print("   ⚠️⚠️⚠️ 警报！ID 是 0！⚠️⚠️⚠️")
                print("   模型期待的是 19 (vehicle)。这就是训练失败的绝对原因。")
                print("   (即使数据集1能跑，但在当前配置下，ID错位是致命的)")
            elif class_id == "19":
                print("   ✅ ID 是 19，完全正确。")
            else:
                print(f"   ❓ ID 是 {class_id}，请确认这是否对应 vehicle。")


if __name__ == "__main__":
    check()