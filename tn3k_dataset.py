import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from PIL import ImageOps, ImageEnhance
import torchvision.transforms.functional as F


class TN3KDataset(Dataset):
    def __init__(self, root_dir, image_size=1024, preprocess=True, normalize_mode='per-image', augment=False):
        """
        Args:
            root_dir: 数据集根目录，例如 E:/code/TN3K/train（必须包含 image/ 和 mask/ 子文件夹）
            image_size: 适配 SAMEncoder 的尺寸 (1024)
            preprocess: 是否应用基础预处理
            normalize_mode: 归一化模式
            augment: 是否开启随机数据增强
        """
        self.image_dir = os.path.join(root_dir, 'image')
        self.mask_dir = os.path.join(root_dir, 'mask')
        self.image_size = image_size
        # whether to apply the small preprocessing pipeline to stabilize training
        self.preprocess = bool(preprocess)
        self.augment = bool(augment)
        # normalize_mode: 'per-image' | 'dataset' | 'imagenet'
        self.normalize_mode = normalize_mode
        self.dataset_mean = None
        self.dataset_std = None
        # if dataset-level normalization requested, try to load cached stats or compute them lazily
        if self.normalize_mode == 'dataset':
            self.stats_path = os.path.join(root_dir, 'dataset_stats.npz')
            if os.path.exists(self.stats_path):
                try:
                    arr = np.load(self.stats_path)
                    self.dataset_mean = torch.tensor(arr['mean']).view(3,1,1)
                    self.dataset_std = torch.tensor(arr['std']).view(3,1,1)
                except Exception:
                    self.dataset_mean = None
                    self.dataset_std = None

        # 检查路径
        if not os.path.isdir(self.image_dir) or not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(f"Expected 'image' and 'mask' subfolders under {root_dir}, but got: {os.listdir(root_dir)}")

        # 过滤并排序文件名，确保 image 和 mask 一一对应
        self.file_names = sorted(
            [f for f in os.listdir(self.image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        fname = self.file_names[idx]
        img_path = os.path.join(self.image_dir, fname)

        # 自动匹配 mask 文件名 (支持多种后缀)
        base = os.path.splitext(fname)[0]
        mask_path = None
        exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']

        # 1) exact base + common extensions
        for ext in exts:
            cand = os.path.join(self.mask_dir, base + ext)
            if os.path.exists(cand):
                mask_path = cand
                break

        # 2) exact same filename (in case image ext differs)
        if mask_path is None:
            cand = os.path.join(self.mask_dir, fname)
            if os.path.exists(cand):
                mask_path = cand

        # 3) try common suffix/prefix variants: base_mask, mask_base, base-gt, etc.
        if mask_path is None:
            patterns = [f"{base}_mask", f"{base}-mask", f"{base}mask", f"mask_{base}", f"gt_{base}", f"{base}_gt"]
            for pat in patterns:
                for ext in exts:
                    cand = os.path.join(self.mask_dir, pat + ext)
                    if os.path.exists(cand):
                        mask_path = cand
                        break
                if mask_path:
                    break

        # 4) any file that contains the base as substring
        if mask_path is None:
            for name in os.listdir(self.mask_dir):
                if base in name:
                    mask_path = os.path.join(self.mask_dir, name)
                    break

        # 5) try to match numeric ids: if image base has digits, find mask filenames containing same digits
        if mask_path is None:
            import re
            digits = re.findall(r"\d+", base)
            if digits:
                for name in os.listdir(self.mask_dir):
                    if all(d in name for d in digits):
                        mask_path = os.path.join(self.mask_dir, name)
                        break

        # 6) index-based fallback: if counts match, assume sorted lists correspond
        if mask_path is None:
            mask_files = sorted([f for f in os.listdir(self.mask_dir) if os.path.isfile(os.path.join(self.mask_dir, f))])
            if len(mask_files) == len(self.file_names):
                try:
                    idx = self.file_names.index(fname)
                    mask_path = os.path.join(self.mask_dir, mask_files[idx])
                except ValueError:
                    mask_path = None

        # final: error with helpful listing
        if mask_path is None:
            sample_masks = sorted(os.listdir(self.mask_dir))[:10]
            raise FileNotFoundError(
                f"Mask for image '{img_path}' not found under '{self.mask_dir}'.\n"
                f"Tried patterns: base+ext, same filename, common suffixes/prefixes, contains(base), digit-match, index-fallback.\n"
                f"Example files in mask dir (first 10): {sample_masks}"
            )

        # 1. 读取
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Optional preprocessing to stabilize Dice loss:
        # - Equalize Y (luminance) channel in YCbCr to improve contrast
        # - Slight contrast enhancement
        # - Per-image per-channel standardization (zero-mean, unit-std)
        if self.preprocess:
            try:
                # Equalize luminance (Y) in YCbCr space, keep color fidelity
                ycbcr = img.convert('YCbCr')
                y, cb, cr = ycbcr.split()
                y = ImageOps.equalize(y)
                img = Image.merge('YCbCr', (y, cb, cr)).convert('RGB')
            except Exception:
                # fallback: equalize each channel independently
                try:
                    r, g, b = img.split()
                    r = ImageOps.equalize(r)
                    g = ImageOps.equalize(g)
                    b = ImageOps.equalize(b)
                    img = Image.merge('RGB', (r, g, b))
                except Exception:
                    pass
            try:
                # small contrast boost
                img = ImageEnhance.Contrast(img).enhance(1.05)
            except Exception:
                pass

        # 2. 调整尺寸 (必须同步)
        img = F.resize(img, (self.image_size, self.image_size))
        mask = F.resize(mask, (self.image_size, self.image_size), interpolation=Image.NEAREST)

        # 3. 数据增强
        if self.augment:
            # --- 空间增强 (同时作用于图像和掩码) ---
            # 随机水平翻转
            if random.random() > 0.5:
                img = F.hflip(img)
                mask = F.hflip(mask)

            # 随机垂直翻转
            if random.random() > 0.5:
                img = F.vflip(img)
                mask = F.vflip(mask)

            # 随机旋转 (合理的默认范围: -15 到 15 度)
            if random.random() > 0.5:
                angle = random.uniform(-15, 15)
                img = F.rotate(img, angle)
                mask = F.rotate(mask, angle, interpolation=Image.NEAREST)

            # --- 外观增强 (仅作用于图像) ---
            # 随机亮度 (合理的默认范围: 0.8 到 1.2)
            if random.random() > 0.5:
                brightness_factor = random.uniform(0.8, 1.2)
                img = F.adjust_brightness(img, brightness_factor)

            # 随机对比度 (合理的默认范围: 0.8 到 1.2)
            if random.random() > 0.5:
                contrast_factor = random.uniform(0.8, 1.2)
                img = F.adjust_contrast(img, contrast_factor)

        # 4. 转为 Tensor
        img_tensor = F.to_tensor(img)  # [3, H, W]
        # normalization modes
        if self.normalize_mode == 'per-image' and self.preprocess:
            # per-image per-channel standardization
            mean = img_tensor.mean(dim=(1, 2), keepdim=True)
            std = img_tensor.std(dim=(1, 2), unbiased=False, keepdim=True)
            img_tensor = (img_tensor - mean) / (std + 1e-6)
        elif self.normalize_mode == 'imagenet':
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
            img_tensor = (img_tensor - mean) / std
        elif self.normalize_mode == 'dataset':
            # lazy compute dataset stats if not loaded
            if self.dataset_mean is None or self.dataset_std is None:
                # compute stats from a sample of images in the dataset
                sample_n = min(500, max(50, len(self.file_names)//10))
                idxs = np.linspace(0, len(self.file_names)-1, sample_n, dtype=int)
                sum_mean = torch.zeros(3)
                sum_sq = torch.zeros(3)
                count = 0
                for i in idxs:
                    p = os.path.join(self.image_dir, self.file_names[i])
                    try:
                        im = Image.open(p).convert('RGB')
                        im = F.resize(im, (self.image_size, self.image_size))
                        t = F.to_tensor(im)
                        # per-image mean/std over HW
                        sum_mean += t.mean(dim=(1,2))
                        sum_sq += (t**2).mean(dim=(1,2))
                        count += 1
                    except Exception:
                        continue
                if count > 0:
                    mean = (sum_mean / count).numpy()
                    mean_sq = (sum_sq / count).numpy()
                    std = np.sqrt(np.maximum(mean_sq - mean**2, 1e-6))
                    # save to disk
                    try:
                        np.savez(self.stats_path, mean=mean, std=std)
                    except Exception:
                        pass
                    self.dataset_mean = torch.tensor(mean).view(3,1,1)
                    self.dataset_std = torch.tensor(std).view(3,1,1)
                else:
                    # fallback to imagenet
                    self.dataset_mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
                    self.dataset_std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
            # apply dataset normalization
            img_tensor = (img_tensor - self.dataset_mean) / (self.dataset_std + 1e-6)

        mask_np = np.array(mask)
        mask_bin = (mask_np > 127).astype('uint8')
        mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0).long()

        return img_tensor, mask_tensor
