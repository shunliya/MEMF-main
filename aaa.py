import os
import re


def rename_txt_files(root_dir, dry_run=True):
    """
    遍历目录，找到所有 .txt 文件。
    将文件名中的 'training' 替换为 'train'，
    但在 'trainingstation' 组合中的 'training' 除外。
    """

    # 正则解释：
    # training   : 匹配文本 'training'
    # (?!station): 负向先行断言，要求后面紧跟的字符不能是 'station'
    pattern = r"training(?!station)"

    # 统计计数器
    count = 0

    print(f"--- 正在扫描目录: {root_dir} ---")
    if dry_run:
        print("【注意】当前为预览模式 (dry_run=True)，不会实际修改文件。\n")

    for root, dirs, files in os.walk(root_dir):
        for filename in files:
            # 1. 筛选条件：必须是 .txt 文件
            if not filename.endswith(".txt"):
                continue

            # 2. 筛选条件：文件名里必须包含我们要改的模式
            if re.search(pattern, filename):
                # 生成新文件名
                new_filename = re.sub(pattern, "train", filename)

                old_path = os.path.join(root, filename)
                new_path = os.path.join(root, new_filename)

                if dry_run:
                    print(f"[预览] {filename}  --->  {new_filename}")
                else:
                    try:
                        # 检查目标文件是否已存在，防止覆盖
                        if os.path.exists(new_path):
                            print(f"[跳过] 目标文件已存在: {new_filename}")
                        else:
                            os.rename(old_path, new_path)
                            print(f"[成功] {filename}  --->  {new_filename}")
                    except OSError as e:
                        print(f"[错误] 无法重命名 {filename}: {e}")

                count += 1

    if count == 0:
        print("\n没有发现需要修改的 .txt 文件。")
    else:
        print(f"\n扫描结束，共发现 {count} 个文件需要修改。")


# --- 使用说明 ---
if __name__ == "__main__":
    # 1. 请将此处改为存放 .txt 文件的文件夹路径
    # Windows 例子: r"D:\data\logs"
    # Mac/Linux 例子: "/Users/yourname/data"
    target_path = r"D:\python-code\AOFS-main\datasets2\diorlist"

    # 2. 建议先保持 dry_run=True 看看效果
    # 确认无误后，改为 dry_run=False 即可真正执行
    rename_txt_files(target_path, dry_run=False)