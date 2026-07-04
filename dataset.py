#!/usr/bin/python
# encoding: utf-8
import itertools
import os
import random
import time
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
from image import *
from cfg import cfg
from util import is_dict


def topath(p):
    return p.replace('scratch', 'tmp_scratch/basilisk')


def loadlines(root, checkvalid=True):
    if is_dict(root):
        lines = []
        with open(root, 'r') as f:
            files = [line.rstrip().split() for line in f.readlines()]
            if checkvalid:
                files = [topath(line[-1]) for line in files if line[0] in cfg.base_classes]
            else:
                files = [topath(line[-1]) for line in files if line[0] in cfg.classes]
        for file in files:
            with open(file, 'r') as f:
                lines.extend(f.readlines())
        lines = sorted(list(set(lines)))
    else:
        with open(root, 'r') as file:
            lines = file.readlines()

    lines_ = [item.rstrip() for item in lines]
    return lines_


def is_valid(imgpath, withnovel=True):
    labpath = listDataset.get_labpath(imgpath.rstrip())
    if os.path.exists(labpath) and os.path.getsize(labpath):
        try:
            bs = np.loadtxt(labpath)
            if bs is not None and bs.size > 0:
                bs = np.reshape(bs, (-1, 5))
                clsset = set(bs[:, 0].astype(np.int32).tolist())
                if withnovel:
                    if not clsset.isdisjoint(set(cfg.base_ids)):
                        return True
                else:
                    if clsset.isdisjoint(set(cfg.novel_ids)):
                        return True
        except Exception:
            pass
    return False


def build_dataset(dataopt):
    if not cfg.tuning:
        return loadlines(dataopt['train'], checkvalid=False)

    if cfg.repeat == 1:
        return loadlines(dataopt['meta'])
    else:
        if 'dynamic' not in dataopt or int(dataopt['dynamic']) == 0:
            return loadlines(dataopt['meta']) * cfg.repeat
        else:
            metalist, metacnt = load_metadict(dataopt['meta'], cfg.repeat)
            return build_fewset(dataopt['train'], metalist, metacnt, cfg.shot * cfg.repeat)


def load_metadict(metapath, repeat=1):
    with open(metapath, 'r') as f:
        files = []
        for line in f.readlines():
            pair = line.rstrip().split()
            if len(pair) == 2:
                pass
            elif len(pair) == 4:
                pair = [pair[0] + ' ' + pair[1], pair[2] + ' ' + pair[3]]
            else:
                pass
            files.append(pair)

        metadict = {line[0]: loadlines(line[1]) for line in files}

    # Remove base-class images
    for k in list(metadict.keys()):
        if k not in cfg.novel_classes:
            metadict[k] = []
    metalist = set(sum(metadict.values(), []))

    # Count bboxes
    metacnt = {c: 0 for c in metadict.keys()}
    for imgpath in metalist:
        labpath = listDataset.get_labpath(imgpath.strip())
        if os.path.exists(labpath) and os.path.getsize(labpath):
            try:
                bs = np.loadtxt(labpath)
                if bs.size > 0:
                    bs = np.reshape(bs, (-1, 5))
                    bcls = bs[:, 0].astype(np.int32).tolist()
                    for ci in set(bcls):
                        if cfg.classes[ci] in metacnt:
                            metacnt[cfg.classes[ci]] += bcls.count(ci)
            except:
                pass

    for c in metacnt.keys():
        metacnt[c] *= repeat

    metalist = list(metalist) * repeat
    return metalist, metacnt


def build_fewset(imglist, metalist, metacnt, shot, replace=True):
    if isinstance(imglist, str):
        with open(imglist) as f:
            names = f.readlines()
    elif isinstance(imglist, list):
        names = imglist.copy()
    else:
        raise NotImplementedError('imglist type not recognized')

    while min(metacnt.values()) < shot:
        if not names: break
        imgpath = random.sample(names, 1)[0]
        labpath = listDataset.get_labpath(imgpath.strip())

        if not os.path.exists(labpath) or not os.path.getsize(labpath):
            if imgpath in names: names.remove(imgpath)
            continue

        try:
            bs = np.loadtxt(labpath)
            if bs.size == 0:
                if imgpath in names: names.remove(imgpath)
                continue
            bs = np.reshape(bs, (-1, 5))
            bcls = bs[:, 0].astype(np.int32).tolist()

            if bs.shape[0] > 3:
                continue

            if not set(bcls).isdisjoint(set(cfg.novel_ids)):
                if imgpath in names: names.remove(imgpath)
                continue

            overflow = False
            for ci in set(bcls):
                if metacnt[cfg.classes[ci]] + bcls.count(ci) > shot:
                    overflow = True
                    break
            if overflow:
                if imgpath in names: names.remove(imgpath)
                continue

            for ci in set(bcls):
                metacnt[cfg.classes[ci]] += bcls.count(ci)
            metalist.append(imgpath)

            if not replace:
                if imgpath in names: names.remove(imgpath)
        except:
            if imgpath in names: names.remove(imgpath)
            continue

    random.shuffle(metalist)
    return metalist


class listDataset(Dataset):
    def __init__(self, root, shape=None, shuffle=True, transform=None, target_transform=None, train=False, seen=0,
                 batch_size=64, num_workers=4):
        self.train = train
        if isinstance(root, list):
            self.lines = root
        elif is_dict(root):
            lines = []
            with open(root, 'r') as f:
                files = [line.rstrip().split()[-1] for line in f.readlines()]
            for file in files:
                with open(file, 'r') as f:
                    lines.extend(f.readlines())
            self.lines = sorted(list(set(lines)))
        else:
            with open(root, 'r') as file:
                self.lines = [topath(l) for l in file.readlines()]

        if self.train and not isinstance(root, list):
            self.lines = [l for l in self.lines if self.is_valid(l)]

        if shuffle:
            random.shuffle(self.lines)

        self.nSamples = len(self.lines)
        self.transform = transform
        self.target_transform = target_transform
        self.shape = shape
        self.seen = seen
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.init_width = shape[0]

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        assert index <= len(self), 'index range error'
        imgpath = self.lines[index].rstrip()

        seen_step = 4000 * 16
        n = self.init_width // 32
        if self.train and index % self.batch_size == 0 and cfg.multiscale:
            if self.seen < seen_step:
                width = n * 32
                self.shape = (width, width)
            elif self.seen < 2 * seen_step:
                width = (random.randint(-1, 1) + n) * 32
                self.shape = (width, width)
            elif self.seen < 3 * seen_step:
                width = (random.randint(-2, 2) + n) * 32
                self.shape = (width, width)
            elif self.seen < 4 * seen_step:
                width = (random.randint(-3, 3) + n) * 32
                self.shape = (width, width)
            else:
                width = (random.randint(-4, 4) + n) * 32
                self.shape = (width, width)

        jitter = 0.2
        hue = 0.1
        saturation = 1.5
        exposure = 1.5

        labpath = listDataset.get_labpath(imgpath)
        img, label = load_data_detection(imgpath, labpath, self.shape, jitter, hue, saturation, exposure,
                                         data_aug=self.train)
        label = torch.from_numpy(label)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            label = self.target_transform(label)

        self.seen = self.seen + self.num_workers
        return (img, label)

    @staticmethod
    def get_labpath(imgpath):
        subdir = 'labels'
        # [Fix] Support both training/images (NWPU) and train/images (DIOR)
        labpath = imgpath.replace('training/images', subdir) \
            .replace('evaluation/images', subdir) \
            .replace('JPEGImages', subdir) \
            .replace('train/images', subdir) \
            .replace('.jpg', '.txt').replace('.png', '.txt')
        return labpath

    @staticmethod
    def is_valid(imgpath):
        labpath = listDataset.get_labpath(imgpath.rstrip())
        if os.path.exists(labpath) and os.path.getsize(labpath):
            try:
                bs = np.loadtxt(labpath)
                if bs is not None and bs.size > 0:
                    bs = np.reshape(bs, (-1, 5))
                    clsset = set(bs[:, 0].astype(np.int32).tolist())
                    if not clsset.isdisjoint(set(cfg.base_ids)):
                        return True
            except:
                pass
        return False


class MetaDataset(Dataset):
    def __init__(self, metafiles, imgsz=800, train=False, transform=None, target_transform=None, num_workers=0,
                 ensemble=False, with_ids=False):
        # [Fix] Default imgsz changed to 800 for DIOR
        if train:
            # [Fix] 微调模式下，必须加载所有类别(包含新类)，否则模型学不到新类特征
            if cfg.tuning:
                self.classes = cfg.classes  # 加载所有类别
            else:
                self.classes = cfg.base_classes  # Base训练只加载基类
        else:
            if cfg.data == 'coco':
                self.classes = cfg.base_classes
            else:
                self.classes = cfg.classes

        factor = 4 if cfg.data == 'coco' and train else (10 if not train else 1)
        print('num of base classes: ', len(self.classes))

        nbatch = factor * 100 * 64 * cfg.num_gpus // cfg.batch_size
        if cfg.tuning:
            nbatch = factor * 100 * 64 * cfg.num_gpus // cfg.batch_size
        print('-----nbatch-------: ', nbatch)

        metainds = [[]] * len(self.classes)
        with open(metafiles, 'r') as f:
            metafiles_list = []
            for line in f.readlines():
                pair = line.rstrip().split()
                if len(pair) == 4:
                    pair = [pair[0] + ' ' + pair[1], pair[2] + ' ' + pair[3]]
                metafiles_list.append(pair)

            # [Fix] 这里的 topath 实际上没处理 dataset->dataset2，我们要在下面处理
            metafiles_dict = {}
            for k, v in metafiles_list:
                metafiles_dict[k] = topath(v)

            self.metalines = [[]] * len(self.classes)

            # [Fix] 3. 核心修复循环：路径修正 + 智能清洗
            for i, clsname in enumerate(self.classes):
                if clsname in metafiles_dict:
                    # 检查txt文件是否存在
                    txt_path = metafiles_dict[clsname].replace('dataset/', 'dataset2/')  # 尝试修复 txt 路径
                    if not os.path.exists(txt_path):
                        # 如果修复后不存在，尝试原始路径
                        txt_path = metafiles_dict[clsname]

                    if os.path.exists(txt_path):
                        with open(txt_path, 'r') as imgf:
                            # A. 强制修正图片路径：dataset -> dataset2
                            raw_lines = [topath(l).replace('datasets/', 'datasets2/').strip() for l in imgf.readlines()]

                            # B. 智能清洗：剔除无标签的图片
                            # 【核心修复】只要是微调模式 (cfg.tuning)，不管 train 是 True 还是 False，都要过滤！
                            # 这样验证集 (train=False) 也会被过滤，避免加载 1500+ 张无效图片
                            valid_lines = []
                            if cfg.tuning:
                                for img_path in raw_lines:
                                    # 使用 get_labpath 检查标签是否存在
                                    lab_path = self.get_labpath(img_path, clsname)
                                    if os.path.exists(lab_path):
                                        valid_lines.append(img_path)

                                # 强制打印日志，让你看到过滤效果
                                if len(raw_lines) != len(valid_lines):
                                    print(
                                        f"[SMART FILTER] Class {clsname}: {len(raw_lines)} -> {len(valid_lines)} (keeping labeled only)")

                                # 兜底逻辑
                                if len(valid_lines) == 0 and len(raw_lines) > 0:
                                    print(
                                        f"[Warning] Class {clsname}: All images filtered! Please check labels_1c/{clsname}_{cfg.shot}shot")
                                    # 兜底：如果过滤完空了，还是保留原始的，虽然会报错但好过直接崩
                                    self.metalines[i] = raw_lines
                                else:
                                    self.metalines[i] = valid_lines
                            else:
                                # Base训练模式，不需过滤
                                self.metalines[i] = raw_lines
                    else:
                        print(f"[Error] Cannot find meta file: {txt_path}")

                    # 构建索引
                    if ensemble:
                        metainds[i] = list(zip([i] * len(self.metalines[i]), list(range(len(self.metalines[i])))))
                    else:
                        if len(self.metalines[i]) > 0:
                            inds = np.random.choice(range(len(self.metalines[i])), nbatch).tolist()
                            metainds[i] = list(zip([i] * nbatch, inds))
                        else:
                            metainds[i] = []

        self.inds = list(itertools.chain(*metainds)) if ensemble else list(
            itertools.chain.from_iterable(zip(*metainds)))
        self.inds = tuple(self.inds)

        self.meta_cnts = [len(ls) for ls in self.metalines]
        if cfg.randmeta:
            self.inds = list(self.inds)
            random.shuffle(self.inds)
            self.inds = tuple(self.inds)

        self.with_ids = with_ids
        self.ensemble = ensemble
        self.batch_size = len(self.classes) * cfg.num_gpus
        self.meta_shape = (imgsz, imgsz)
        self.mask_shape = (imgsz, imgsz)
        self.transform = transform
        self.target_transform = target_transform
        self.train = train
        self.num_workers = num_workers
        self.meta_transform = transforms.Compose([transforms.ToTensor()])
        self.nSamples = len(self.inds)

    def __len__(self):
        return self.nSamples

    def get_img_mask(self, img, lab, merge=True):
        w, h = self.mask_shape
        points = []
        points.append(lab[0:2])
        points.append(lab[2:4])
        points.append(lab[4:6])
        points.append(lab[6:8])
        points = np.array(points, np.float32)
        points = np.array(points, np.int32)

        mask = np.zeros((h, w, 3))
        cv2.fillPoly(mask, [points], (1, 0, 0))

        mask = np.asarray([mask[:, :, 0]])
        mask = torch.from_numpy(mask)

        img = self.meta_transform(img)

        if merge:
            return torch.cat([img, mask])
        else:
            return img, mask

    def get_metaimg(self, clsid, imgpath):
        if isinstance(imgpath, int):
            imgpath = self.metalines[clsid][imgpath].rstrip()
        elif isinstance(imgpath, str):
            pass
        else:
            raise NotImplementedError("img path not recognized")

        labpath = self.get_labpath(imgpath, self.classes[clsid])
        img, lab = load_data_with_label(imgpath, labpath)
        return img, lab

    def get_metain(self, clsid, metaind):
        meta_img, meta_lab = self.get_metaimg(clsid, metaind)
        if meta_lab:
            for lab in meta_lab:
                img, mask = self.get_img_mask(meta_img, lab, merge=False)
                if mask is None:
                    continue
                return (img, mask)

        while True and not self.ensemble:
            try:
                meta_imgpath = random.sample(self.metalines[clsid], 1)[0].rstrip()
                meta_img, meta_lab = self.get_metaimg(clsid, meta_imgpath)
                if not meta_lab:
                    continue
                for lab in meta_lab:
                    img, mask = self.get_img_mask(meta_img, lab, merge=False)
                    if mask is None:
                        continue
                    return (img, mask)
            except:
                continue
        return (None, None)

    def filter(self, inds):
        newinds = []
        pbar = enumerate(inds)
        nb = len(inds)
        pbar = tqdm(pbar, total=nb, desc='===>filtering')
        for i, (clsid, metaind) in pbar:
            img, mask = self.get_metain(clsid, metaind)
            if img is not None:
                newinds.append((clsid, metaind))
        print('before filtering:', len(inds))
        print('after filtering:', len(newinds))
        return newinds

    def __getitem__(self, index):
        assert index <= len(self), 'index range error'
        clsid, metaind = self.inds[index]
        img, mask = self.get_metain(clsid, metaind)
        if self.with_ids:
            return (img, mask, clsid)
        else:
            return (img, mask)

    @staticmethod
    def get_labpath(imgpath, cls_name):
        # [Fix] Construct path logic safely
        if cfg.tuning:
            tgt = 'labels_1c/{}_{}shot'.format(cls_name, cfg.shot)
        else:
            tgt = 'labels_1c/{}'.format(cls_name)

        labpath = imgpath.replace('training/images', tgt) \
            .replace('train/images', tgt) \
            .replace('.jpg', '.txt').replace('.png', '.txt')
        return labpath