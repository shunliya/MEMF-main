# diagnose_gen_dict.py
import os
import sys


def diagnose():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"项目根目录: {project_root}")

    datapath = os.path.join(project_root, 'datasets')
    print(f"数据路径: {datapath}")

    filelistDir = os.path.join(datapath, 'nwpulist')
    print(f"列表文件目录: {filelistDir}")

    if not os.path.exists(filelistDir):
        print("错误: nwpulist目录不存在!")
        return

    # 检查类别文件
    classes = ['airplane', 'ship', 'storage-tank', 'baseball-diamond', 'tennis-court',
               'basketball-court', 'ground-track-field', 'harbor', 'bridge', 'vehicle']

    print("\n检查训练文件:")
    for cls in classes:
        train_file = os.path.join(filelistDir, f'{cls}_training.txt')
        exists = os.path.exists(train_file)
        size = os.path.getsize(train_file) if exists else 0
        print(f"  {cls}_training.txt: {'存在' if exists else '不存在'} ({size} 字节)")

    print("\n检查few-shot文件 (15-shot示例):")
    for cls in classes:
        fewshot_file = os.path.join(filelistDir, f'box_15shot_{cls}_train.txt')
        exists = os.path.exists(fewshot_file)
        size = os.path.getsize(fewshot_file) if exists else 0
        print(f"  box_15shot_{cls}_train.txt: {'存在' if exists else '不存在'} ({size} 字节)")


if __name__ == '__main__':
    diagnose()