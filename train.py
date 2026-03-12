import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import nrrd
import os
import time
import random
import contextlib
from collections import deque, OrderedDict
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# ==================== 1. Dataset ====================
class DIOMEDataset(Dataset):
    def __init__(
        self,
        split_file,
        data_root='DIOME',
        patch_size=(96, 96, 96),
        mode='train',
        num_classes=6,
        fg_sample_prob=0.7,
        repeat_factor=1,
        class_sampling_weights=None,
        cache_size=0
    ):
        with open(split_file, 'r', encoding='utf-8') as f:
            self.samples = [line.strip() for line in f if line.strip()]

        self.data_root = data_root
        self.patch_size = patch_size
        self.mode = mode
        self.num_classes = num_classes
        self.fg_sample_prob = fg_sample_prob
        self.repeat_factor = int(max(1, repeat_factor)) if mode == 'train' else 1
        self.cache_size = int(max(0, cache_size))
        self._sample_cache = OrderedDict()

        if class_sampling_weights is None:
            self.class_sampling_weights = None
        else:
            arr = np.asarray(class_sampling_weights, dtype=np.float64)
            if arr.shape[0] != num_classes:
                raise ValueError(
                    f'class_sampling_weights 长度应为 {num_classes}，当前为 {arr.shape[0]}'
                )
            arr[0] = 0.0
            self.class_sampling_weights = arr

        if mode not in {'train', 'val', 'test'}:
            raise ValueError(f"mode 必须是 'train'/'val'/'test'，当前为: {mode}")

        self._validate_sample_paths()

    def _get_volume_and_label(self, sample_id, vol_path, seg_path):
        if self.cache_size > 0 and sample_id in self._sample_cache:
            volume, label = self._sample_cache.pop(sample_id)
            self._sample_cache[sample_id] = (volume, label)
            return volume, label

        volume, _ = nrrd.read(vol_path)
        label, _ = nrrd.read(seg_path)

        if self.cache_size > 0:
            if len(self._sample_cache) >= self.cache_size:
                self._sample_cache.popitem(last=False)
            self._sample_cache[sample_id] = (volume, label)

        return volume, label

    def _build_paths(self, sample_id):
        sample_num = sample_id.split('_')[1]
        vol_path = os.path.join(self.data_root, sample_id, f'OCT_{sample_num}.nrrd')
        merged_seg_path = os.path.join(
            self.data_root, sample_id, 'annotations', 'merged', 'seg_merged.seg.nrrd'
        )
        fallback_seg_path = os.path.join(self.data_root, sample_id, 'annotations', 'seg_0.seg.nrrd')
        return vol_path, merged_seg_path, fallback_seg_path

    def _resolve_seg_path(self, merged_seg_path, fallback_seg_path):
        if os.path.exists(merged_seg_path):
            return merged_seg_path
        if os.path.exists(fallback_seg_path):
            return fallback_seg_path
        return None

    def _validate_sample_paths(self):
        missing = []
        for sample_id in self.samples:
            vol_path, merged_seg_path, fallback_seg_path = self._build_paths(sample_id)
            seg_path = self._resolve_seg_path(merged_seg_path, fallback_seg_path)
            if not os.path.exists(vol_path):
                missing.append(f'{sample_id} 缺少 OCT 文件: {vol_path}')
            if seg_path is None:
                missing.append(
                    f'{sample_id} 缺少分割文件: {merged_seg_path} 或 {fallback_seg_path}'
                )
        if missing:
            preview = '\n'.join(missing[:5])
            raise FileNotFoundError(f'发现缺失数据文件（最多显示5条）:\n{preview}')

    def _crop_volume_and_label(self, volume, label):
        if self.patch_size is None:
            return volume, label

        d, h, w = volume.shape
        patch_d, patch_h, patch_w = self.patch_size

        if patch_d > d or patch_h > h or patch_w > w:
            raise ValueError(
                f'patch_size={self.patch_size} 大于体数据尺寸 {(d, h, w)}'
            )

        if self.mode == 'train':
            # Foreground-guided crop to reduce all-background patches.
            use_fg_sampling = random.random() < self.fg_sample_prob
            fg_coords = np.argwhere(label > 0) if use_fg_sampling else None

            if fg_coords is not None and len(fg_coords) > 0:
                sample_pool = fg_coords
                if self.class_sampling_weights is not None:
                    present_classes = np.unique(label[label > 0])
                    if len(present_classes) > 0:
                        present_weights = self.class_sampling_weights[present_classes]
                        if present_weights.sum() > 0:
                            present_probs = present_weights / present_weights.sum()
                            target_cls = int(np.random.choice(present_classes, p=present_probs))
                            target_coords = np.argwhere(label == target_cls)
                            if len(target_coords) > 0:
                                sample_pool = target_coords
                fg_idx = sample_pool[random.randint(0, len(sample_pool) - 1)]
                center_d, center_h, center_w = [int(v) for v in fg_idx]
                start_d = max(0, min(center_d - patch_d // 2, d - patch_d))
                start_h = max(0, min(center_h - patch_h // 2, h - patch_h))
                start_w = max(0, min(center_w - patch_w // 2, w - patch_w))
            else:
                start_d = random.randint(0, d - patch_d)
                start_h = random.randint(0, h - patch_h)
                start_w = random.randint(0, w - patch_w)
        else:
            start_d = (d - patch_d) // 2
            start_h = (h - patch_h) // 2
            start_w = (w - patch_w) // 2

        end_d = start_d + patch_d
        end_h = start_h + patch_h
        end_w = start_w + patch_w

        volume = volume[start_d:end_d, start_h:end_h, start_w:end_w]
        label = label[start_d:end_d, start_h:end_h, start_w:end_w]
        return volume, label

    def __len__(self):
        return len(self.samples) * self.repeat_factor

    def __getitem__(self, idx):
        sample_id = self.samples[idx % len(self.samples)]
        vol_path, merged_seg_path, fallback_seg_path = self._build_paths(sample_id)
        seg_path = self._resolve_seg_path(merged_seg_path, fallback_seg_path)

        volume, label = self._get_volume_and_label(sample_id, vol_path, seg_path)

        if volume.ndim != 3:
            raise ValueError(
                f'{sample_id} volume ndim 应为 3，当前为 {volume.ndim}，shape={volume.shape}'
            )
        if label.ndim != 3:
            raise ValueError(
                f'{sample_id} label ndim 应为 3，当前为 {label.ndim}，shape={label.shape}'
            )
        if volume.shape != label.shape:
            raise ValueError(
                f'{sample_id} volume/label shape 不一致: volume={volume.shape}, label={label.shape}'
            )

        volume, label = self._crop_volume_and_label(volume, label)

        label_min = int(label.min())
        label_max = int(label.max())
        if label_min < 0 or label_max >= self.num_classes:
            raise ValueError(
                f'{sample_id} 标签值越界: min={label_min}, max={label_max}, '
                f'num_classes={self.num_classes}'
            )

        volume = torch.from_numpy(
            np.ascontiguousarray(volume, dtype=np.float32)
        ).unsqueeze(0)
        label = torch.from_numpy(
            np.ascontiguousarray(label, dtype=np.int64)
        )

        volume = volume / 255.0
        return volume, label

# ==================== 2. Model ====================
class Simple3DUNet(nn.Module):
    """
    Minimal 3D U-Net for baseline volumetric segmentation.
    """
    def __init__(self, in_channels=1, out_channels=6):
        super(Simple3DUNet, self).__init__()
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool3d(2)

        self.enc2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.upconv1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.final_conv = nn.Conv3d(16, out_channels, kernel_size=1)

    def forward(self, x):
        enc1_out = self.enc1(x)
        x = self.pool1(enc1_out)
        enc2_out = self.enc2(x)

        x = self.upconv1(enc2_out)
        if x.shape[2:] != enc1_out.shape[2:]:
            x = F.interpolate(
                x,
                size=enc1_out.shape[2:],
                mode='trilinear',
                align_corners=False
            )
        x = torch.cat([enc1_out, x], dim=1)
        x = self.dec1(x)

        x = self.final_conv(x)
        return x

class ConvBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.dropout = nn.Dropout3d(p=float(dropout_p)) if float(dropout_p) > 0 else nn.Identity()

        if in_channels != out_channels:
            self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = out + identity
        out = self.act2(out)
        return out

class Enhanced3DUNet(nn.Module):
    """
    Deeper residual 3D U-Net (still lightweight enough for patch-based training).
    """
    def __init__(self, in_channels=1, out_channels=6, base_channels=12, bottleneck_dropout=0.10):
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4

        self.enc1 = ConvBlock3D(in_channels, c1, dropout_p=0.0)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ConvBlock3D(c1, c2, dropout_p=0.0)
        self.pool2 = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock3D(c2, c3, dropout_p=bottleneck_dropout)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 + c2, c2, dropout_p=0.0)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 + c1, c1, dropout_p=0.0)
        self.final_conv = nn.Conv3d(c1, out_channels, kernel_size=1)

    @staticmethod
    def _match_size(x, ref):
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(
                x,
                size=ref.shape[2:],
                mode='trilinear',
                align_corners=False
            )
        return x

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = self._match_size(d2, e2)
        d2 = self.dec2(torch.cat([e2, d2], dim=1))

        d1 = self.up1(d2)
        d1 = self._match_size(d1, e1)
        d1 = self.dec1(torch.cat([e1, d1], dim=1))
        return self.final_conv(d1)

def resolve_seg_path(sample_id, data_root):
    merged_seg_path = os.path.join(
        data_root, sample_id, 'annotations', 'merged', 'seg_merged.seg.nrrd'
    )
    fallback_seg_path = os.path.join(
        data_root, sample_id, 'annotations', 'seg_0.seg.nrrd'
    )
    if os.path.exists(merged_seg_path):
        return merged_seg_path
    if os.path.exists(fallback_seg_path):
        return fallback_seg_path
    return None

def compute_class_weights(split_file, data_root, num_classes, cache_path):
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if cached.shape[0] == num_classes:
            return torch.tensor(cached, dtype=torch.float32)

    with open(split_file, 'r', encoding='utf-8') as f:
        sample_ids = [line.strip() for line in f if line.strip()]

    counts = np.zeros(num_classes, dtype=np.int64)
    for sample_id in sample_ids:
        seg_path = resolve_seg_path(sample_id, data_root)
        if seg_path is None:
            continue
        label, _ = nrrd.read(seg_path)
        binc = np.bincount(label.reshape(-1), minlength=num_classes)
        counts += binc[:num_classes]

    freqs = counts.astype(np.float64) / max(1, counts.sum())
    weights = 1.0 / np.sqrt(np.maximum(freqs, 1e-8))
    weights = weights / max(1e-8, weights.mean())
    # Keep stronger background penalty to suppress foreground false positives.
    weights[0] = weights[0] * 0.80
    # Avoid extreme class weights that can cause unstable class confusion.
    weights = np.clip(weights, 0.05, 12.0).astype(np.float32)
    np.save(cache_path, weights)
    return torch.tensor(weights, dtype=torch.float32)

def compute_train_sample_weights(
    split_file,
    data_root,
    num_classes,
    class_sampling_weights,
    cache_path=None
):
    with open(split_file, 'r', encoding='utf-8') as f:
        sample_ids = [line.strip() for line in f if line.strip()]

    if cache_path and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        cached_ids = cached.get('sample_ids')
        cached_weights = cached.get('weights')
        if cached_ids is not None and cached_weights is not None:
            cached_ids = [str(x) for x in cached_ids.tolist()]
            if cached_ids == sample_ids and int(cached_weights.shape[0]) == len(sample_ids):
                return sample_ids, cached_weights.astype(np.float32)

    class_sampling_weights = np.asarray(class_sampling_weights, dtype=np.float64)
    sample_weights = []

    for sample_id in sample_ids:
        seg_path = resolve_seg_path(sample_id, data_root)
        if seg_path is None:
            sample_weights.append(1.0)
            continue

        label, _ = nrrd.read(seg_path)
        present = np.unique(label)
        fg_present = present[(present > 0) & (present < num_classes)]
        if fg_present.size == 0:
            sample_weights.append(1.0)
            continue

        mean_weight = float(np.mean(class_sampling_weights[fg_present]))
        diversity_bonus = 1.0 + 0.15 * max(0, int(fg_present.size) - 1)
        sample_weights.append(mean_weight * diversity_bonus)

    sample_weights = np.asarray(sample_weights, dtype=np.float64)
    sample_weights = sample_weights / max(1e-8, sample_weights.mean())
    sample_weights = np.clip(sample_weights, 0.25, 6.0)
    sample_weights = sample_weights.astype(np.float32)

    if cache_path:
        np.savez(cache_path, sample_ids=np.asarray(sample_ids), weights=sample_weights)

    return sample_ids, sample_weights

class SoftDiceLoss(nn.Module):
    def __init__(self, num_classes, exclude_background=True, eps=1e-6, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.exclude_background = exclude_background
        self.eps = eps
        self.class_weights = class_weights

    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        target_one_hot = F.one_hot(target, num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * target_one_hot, dim=dims)
        denominator = torch.sum(probs, dim=dims) + torch.sum(target_one_hot, dim=dims)
        dice = (2.0 * intersection + self.eps) / (denominator + self.eps)

        if self.class_weights is not None:
            dice_weights = self.class_weights.to(logits.device, dtype=dice.dtype)
        else:
            dice_weights = torch.ones_like(dice)

        if self.exclude_background and self.num_classes > 1:
            dice = dice[1:]
            dice_weights = dice_weights[1:]

        dice_weights = dice_weights / torch.clamp(dice_weights.sum(), min=self.eps)
        return 1.0 - torch.sum(dice * dice_weights)

class WeightedFocalLoss(nn.Module):
    def __init__(self, class_weights=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits, target):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        target_unsq = target.unsqueeze(1)
        log_pt = log_probs.gather(1, target_unsq).squeeze(1)
        pt = probs.gather(1, target_unsq).squeeze(1)

        focal_factor = (1.0 - pt).pow(self.gamma)
        loss = -focal_factor * log_pt

        if self.class_weights is not None:
            weights = self.class_weights[target]
            loss = loss * weights

        return loss.mean()

class CombinedSegLoss(nn.Module):
    def __init__(
        self,
        ce_weight_tensor,
        num_classes,
        ce_weight=1.0,
        dice_weight=1.0,
        focal_weight=0.15,
        focal_gamma=1.5,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(
            weight=ce_weight_tensor,
            label_smoothing=0.0
        )
        self.dice = SoftDiceLoss(
            num_classes=num_classes,
            exclude_background=True,
            class_weights=ce_weight_tensor
        )
        self.focal = WeightedFocalLoss(
            class_weights=ce_weight_tensor,
            gamma=float(focal_gamma)
        ) if float(focal_weight) > 0.0 else None
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = float(focal_weight)

    def forward(self, logits, target):
        ce_loss = self.ce(logits, target)
        dice_loss = self.dice(logits, target)
        total_loss = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        if self.focal is not None:
            total_loss = total_loss + self.focal_weight * self.focal(logits, target)
        return total_loss

def get_autocast_context(device, use_amp):
    if use_amp:
        return torch.amp.autocast(device_type=device.type)
    return contextlib.nullcontext()

def evaluate(model, data_loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for volumes, labels in data_loader:
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with get_autocast_context(device, use_amp):
                outputs = model(volumes)
                loss = criterion(outputs, labels)
            total_loss += loss.item()

    return total_loss / max(1, len(data_loader))

def compute_batch_dice(preds, labels, num_classes, epsilon=1e-6):
    class_dice = []
    for cls_idx in range(num_classes):
        pred_mask = (preds == cls_idx)
        label_mask = (labels == cls_idx)
        intersection = (pred_mask & label_mask).sum().float()
        denom = pred_mask.sum().float() + label_mask.sum().float()
        if denom.item() == 0:
            class_dice.append(torch.tensor(1.0, device=preds.device))
        else:
            class_dice.append((2.0 * intersection + epsilon) / (denom + epsilon))
    return torch.stack(class_dice)

def evaluate_test_metrics(model, data_loader, criterion, device, use_amp, num_classes):
    model.eval()
    total_loss = 0.0
    class_intersections = torch.zeros(num_classes, dtype=torch.float64)
    class_denominators = torch.zeros(num_classes, dtype=torch.float64)
    num_batches = 0

    with torch.no_grad():
        for volumes, labels in data_loader:
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with get_autocast_context(device, use_amp):
                outputs = model(volumes)
                loss = criterion(outputs, labels)
            total_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            for cls_idx in range(num_classes):
                pred_mask = (preds == cls_idx)
                label_mask = (labels == cls_idx)
                intersection = (pred_mask & label_mask).sum().item()
                denominator = pred_mask.sum().item() + label_mask.sum().item()
                class_intersections[cls_idx] += float(intersection)
                class_denominators[cls_idx] += float(denominator)

            num_batches += 1

    divisor = max(1, num_batches)
    avg_loss = total_loss / divisor

    avg_class_dice = []
    for cls_idx in range(num_classes):
        denom = class_denominators[cls_idx].item()
        if denom <= 0:
            avg_class_dice.append(float('nan'))
        else:
            dice = (2.0 * class_intersections[cls_idx].item() + 1e-6) / (denom + 1e-6)
            avg_class_dice.append(float(dice))

    fg_values = [v for v in avg_class_dice[1:] if not np.isnan(v)] if num_classes > 1 else [avg_class_dice[0]]
    avg_fg_dice = float(np.mean(fg_values)) if len(fg_values) > 0 else float('nan')
    return avg_loss, avg_fg_dice, avg_class_dice

def _dice_from_intersections(class_intersections, class_denominators, num_classes, eps=1e-6):
    avg_class_dice = []
    for cls_idx in range(num_classes):
        denom = float(class_denominators[cls_idx])
        if denom <= 0:
            avg_class_dice.append(float('nan'))
        else:
            dice = (2.0 * float(class_intersections[cls_idx]) + eps) / (denom + eps)
            avg_class_dice.append(float(dice))
    fg_values = [v for v in avg_class_dice[1:] if not np.isnan(v)] if num_classes > 1 else [avg_class_dice[0]]
    avg_fg_dice = float(np.mean(fg_values)) if len(fg_values) > 0 else float('nan')
    return avg_fg_dice, avg_class_dice

def evaluate_patch_diagnostics(model, data_loader, device, use_amp, num_classes):
    model.eval()
    sample_count = 0
    non_finite_batch_count = 0
    empty_fg_pred_count = 0
    single_fg_pred_count = 0
    gt_fg_ratio_sum = 0.0
    pred_fg_ratio_sum = 0.0
    gt_presence = np.zeros(num_classes, dtype=np.int64)
    pred_presence = np.zeros(num_classes, dtype=np.int64)

    with torch.no_grad():
        for volumes, labels in data_loader:
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with get_autocast_context(device, use_amp):
                outputs = model(volumes)

            if not torch.isfinite(outputs).all():
                non_finite_batch_count += 1
                outputs = torch.nan_to_num(outputs, nan=0.0, posinf=0.0, neginf=0.0)

            preds = torch.argmax(outputs, dim=1)
            labels_np = labels.cpu().numpy()
            preds_np = preds.cpu().numpy()

            for b in range(labels_np.shape[0]):
                gt_arr = labels_np[b]
                pred_arr = preds_np[b]
                sample_count += 1

                gt_fg_ratio_sum += float((gt_arr > 0).mean())
                pred_fg_ratio_sum += float((pred_arr > 0).mean())

                gt_classes = np.unique(gt_arr)
                pred_classes = np.unique(pred_arr)
                gt_presence[gt_classes] += 1
                pred_presence[pred_classes] += 1

                pred_fg_classes = pred_classes[pred_classes > 0]
                if pred_fg_classes.size == 0:
                    empty_fg_pred_count += 1
                if pred_fg_classes.size <= 1:
                    single_fg_pred_count += 1

    divisor = max(1, sample_count)
    return {
        'num_samples': sample_count,
        'non_finite_batch_count': non_finite_batch_count,
        'empty_fg_pred_count': empty_fg_pred_count,
        'single_fg_pred_count': single_fg_pred_count,
        'avg_gt_fg_ratio': gt_fg_ratio_sum / divisor,
        'avg_pred_fg_ratio': pred_fg_ratio_sum / divisor,
        'gt_presence_rate': gt_presence.astype(np.float64) / divisor,
        'pred_presence_rate': pred_presence.astype(np.float64) / divisor,
    }

def normalize_to_uint8(image_2d):
    image_2d = image_2d.astype(np.float32)
    min_val = float(image_2d.min())
    max_val = float(image_2d.max())
    if max_val - min_val < 1e-8:
        return np.zeros_like(image_2d, dtype=np.uint8)
    normalized = (image_2d - min_val) / (max_val - min_val)
    return (normalized * 255.0).clip(0, 255).astype(np.uint8)

def show_loss_curve(train_losses, val_losses):
    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker='o', color='tab:blue', label='Train Loss')
    plt.plot(epochs, val_losses, marker='o', color='tab:red', label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

def generate_window_starts(length, window, stride):
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    last_start = length - window
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts

def remove_small_components_binary(mask, min_size):
    """
    Remove connected components smaller than min_size in a 2D binary mask.
    """
    if min_size <= 1:
        return mask

    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    kept = np.zeros((h, w), dtype=np.bool_)

    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue

            q = deque([(y, x)])
            visited[y, x] = True
            component = []

            while q:
                cy, cx = q.popleft()
                component.append((cy, cx))

                if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                    visited[cy - 1, cx] = True
                    q.append((cy - 1, cx))
                if cy < h - 1 and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                    visited[cy + 1, cx] = True
                    q.append((cy + 1, cx))
                if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                    visited[cy, cx - 1] = True
                    q.append((cy, cx - 1))
                if cx < w - 1 and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                    visited[cy, cx + 1] = True
                    q.append((cy, cx + 1))

            if len(component) >= min_size:
                for py, px in component:
                    kept[py, px] = True

    return kept

def postprocess_prediction_slice(pred_slice, min_component_sizes):
    """
    Per-class connected-component filtering to suppress noisy false positives.
    """
    if not min_component_sizes:
        return pred_slice

    out = pred_slice.copy()
    for cls_idx, min_size in min_component_sizes.items():
        if cls_idx <= 0:
            continue
        cls_mask = (out == cls_idx)
        if not cls_mask.any():
            continue
        kept_mask = remove_small_components_binary(cls_mask, int(min_size))
        out[cls_mask & (~kept_mask)] = 0
    return out

def predict_full_slice_with_tiling(
    model,
    volume_np,
    z_idx,
    patch_size,
    device,
    use_amp,
    num_classes,
    stride_hw,
    fg_prob_threshold=0.55,
    min_component_sizes=None,
    class_prob_thresholds=None,
    class_bias=None
):
    patch_d, patch_h, patch_w = patch_size
    depth, height, width = volume_np.shape

    if patch_d > depth:
        raise ValueError(f'patch_depth={patch_d} 大于 volume depth={depth}')

    d_start = min(max(0, z_idx - patch_d // 2), depth - patch_d)
    local_z = z_idx - d_start

    h_starts = generate_window_starts(height, patch_h, stride_hw[0])
    w_starts = generate_window_starts(width, patch_w, stride_hw[1])

    prob_sum = np.zeros((num_classes, height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for h_start in h_starts:
            for w_start in w_starts:
                patch = volume_np[
                    d_start:d_start + patch_d,
                    h_start:h_start + patch_h,
                    w_start:w_start + patch_w
                ]
                patch = (patch.astype(np.float32) / 255.0)
                patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)

                with get_autocast_context(device, use_amp):
                    logits = model(patch_tensor)
                    probs = torch.softmax(logits, dim=1)[0, :, local_z].float().cpu().numpy()

                prob_sum[:, h_start:h_start + patch_h, w_start:w_start + patch_w] += probs
                count_map[h_start:h_start + patch_h, w_start:w_start + patch_w] += 1.0

    prob_avg = prob_sum / np.maximum(count_map[None, :, :], 1e-6)

    # Class-wise bias calibration to reduce single-class collapse.
    if class_bias is not None:
        for cls_idx, bias in class_bias.items():
            cls_idx = int(cls_idx)
            if 0 <= cls_idx < num_classes and float(bias) > 0:
                prob_avg[cls_idx] *= float(bias)
        prob_avg = prob_avg / np.maximum(prob_avg.sum(axis=0, keepdims=True), 1e-8)

    pred_slice = np.argmax(prob_avg, axis=0).astype(np.int32)

    if num_classes > 1 and fg_prob_threshold is not None:
        fg_max_prob = np.max(prob_avg[1:], axis=0)
        pred_slice[(pred_slice > 0) & (fg_max_prob < float(fg_prob_threshold))] = 0

    # Per-class confidence thresholding keeps rare classes while filtering low-confidence noise.
    if class_prob_thresholds is not None:
        for cls_idx, cls_thr in class_prob_thresholds.items():
            cls_idx = int(cls_idx)
            if cls_idx <= 0 or cls_idx >= num_classes:
                continue
            cls_prob = prob_avg[cls_idx]
            pred_slice[(pred_slice == cls_idx) & (cls_prob < float(cls_thr))] = 0

    pred_slice = postprocess_prediction_slice(pred_slice, min_component_sizes)
    return pred_slice

def pick_eval_slices(label_np, num_classes, max_slices_per_sample=3):
    """
    Pick representative Z indices for evaluation:
    - one slice with max overall foreground
    - additional slices with max pixels for each foreground class
    """
    depth = int(label_np.shape[0])
    selected = []

    fg_counts = (label_np > 0).reshape(depth, -1).sum(axis=1)
    if fg_counts.max() > 0:
        selected.append(int(fg_counts.argmax()))
    else:
        selected.append(depth // 2)

    cls_candidates = []
    for cls_idx in range(1, num_classes):
        cls_counts = (label_np == cls_idx).reshape(depth, -1).sum(axis=1)
        peak = int(cls_counts.max())
        if peak > 0:
            cls_candidates.append((peak, int(cls_counts.argmax())))
    cls_candidates.sort(key=lambda x: x[0], reverse=True)

    for _, z_idx in cls_candidates:
        if z_idx not in selected:
            selected.append(z_idx)
        if len(selected) >= int(max_slices_per_sample):
            break
    return selected

def pick_best_visual_slice(label_np, num_classes):
    """
    Choose slice with the richest foreground-class diversity.
    """
    depth = int(label_np.shape[0])
    best_z = depth // 2
    best_score = (-1, -1)  # (num_fg_classes, fg_pixels)

    for z_idx in range(depth):
        binc = np.bincount(label_np[z_idx].reshape(-1), minlength=num_classes)
        score = (int((binc[1:] > 0).sum()), int(binc[1:].sum()))
        if score > best_score:
            best_score = score
            best_z = z_idx
    return int(best_z)

def pick_visual_samples(sample_ids, data_root, num_classes, num_examples):
    """
    Pick samples that contain richer foreground classes first.
    """
    scored = []
    for sample_id in sample_ids:
        seg_path = resolve_seg_path(sample_id, data_root)
        if seg_path is None:
            continue
        label_np, _ = nrrd.read(seg_path)
        present = np.unique(label_np)
        fg_class_count = int(((present > 0) & (present < num_classes)).sum())
        fg_pixels = int((label_np > 0).sum())
        scored.append((fg_class_count, fg_pixels, sample_id))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    picked = [item[2] for item in scored[:max(1, int(num_examples))]]
    return picked

def evaluate_tiled_slice_diagnostics(
    model,
    sample_ids,
    data_root,
    patch_size,
    num_classes,
    device,
    use_amp,
    fg_prob_threshold=0.55,
    min_component_sizes=None,
    class_prob_thresholds=None,
    class_bias=None,
    max_samples=None,
    max_slices_per_sample=3
):
    class_intersections = np.zeros(num_classes, dtype=np.float64)
    class_denominators = np.zeros(num_classes, dtype=np.float64)
    gt_presence = np.zeros(num_classes, dtype=np.int64)
    pred_presence = np.zeros(num_classes, dtype=np.int64)
    gt_fg_ratio_sum = 0.0
    pred_fg_ratio_sum = 0.0
    empty_fg_pred_count = 0
    single_fg_pred_count = 0
    evaluated_samples = 0
    evaluated_slices = 0

    for sample_id in sample_ids:
        if max_samples is not None and evaluated_samples >= int(max_samples):
            break

        sample_num = sample_id.split('_')[1]
        vol_path = os.path.join(data_root, sample_id, f'OCT_{sample_num}.nrrd')
        seg_path = resolve_seg_path(sample_id, data_root)
        if seg_path is None:
            continue

        volume_np, _ = nrrd.read(vol_path)
        label_np, _ = nrrd.read(seg_path)
        if volume_np.ndim != 3 or label_np.ndim != 3 or volume_np.shape != label_np.shape:
            continue

        z_list = pick_eval_slices(
            label_np=label_np,
            num_classes=num_classes,
            max_slices_per_sample=max_slices_per_sample
        )
        evaluated_samples += 1

        for z_idx in z_list:
            pred_slice = predict_full_slice_with_tiling(
                model=model,
                volume_np=volume_np,
                z_idx=z_idx,
                patch_size=patch_size,
                device=device,
                use_amp=use_amp,
                num_classes=num_classes,
                stride_hw=(patch_size[1] // 2, patch_size[2] // 2),
                fg_prob_threshold=fg_prob_threshold,
                min_component_sizes=min_component_sizes,
                class_prob_thresholds=class_prob_thresholds,
                class_bias=class_bias
            )

            gt_slice = label_np[z_idx]
            evaluated_slices += 1

            gt_fg_ratio_sum += float((gt_slice > 0).mean())
            pred_fg_ratio_sum += float((pred_slice > 0).mean())

            gt_classes = np.unique(gt_slice)
            pred_classes = np.unique(pred_slice)
            gt_presence[gt_classes] += 1
            pred_presence[pred_classes] += 1

            pred_fg_classes = pred_classes[pred_classes > 0]
            if pred_fg_classes.size == 0:
                empty_fg_pred_count += 1
            if pred_fg_classes.size <= 1:
                single_fg_pred_count += 1

            for cls_idx in range(num_classes):
                pred_mask = (pred_slice == cls_idx)
                gt_mask = (gt_slice == cls_idx)
                intersection = float(np.logical_and(pred_mask, gt_mask).sum())
                denominator = float(pred_mask.sum() + gt_mask.sum())
                class_intersections[cls_idx] += intersection
                class_denominators[cls_idx] += denominator

    divisor = max(1, evaluated_slices)
    avg_fg_dice, avg_class_dice = _dice_from_intersections(
        class_intersections,
        class_denominators,
        num_classes=num_classes
    )
    return {
        'num_samples': evaluated_samples,
        'num_slices': evaluated_slices,
        'empty_fg_pred_count': empty_fg_pred_count,
        'single_fg_pred_count': single_fg_pred_count,
        'avg_gt_fg_ratio': gt_fg_ratio_sum / divisor,
        'avg_pred_fg_ratio': pred_fg_ratio_sum / divisor,
        'avg_fg_dice': avg_fg_dice,
        'avg_class_dice': avg_class_dice,
        'gt_presence_rate': gt_presence.astype(np.float64) / divisor,
        'pred_presence_rate': pred_presence.astype(np.float64) / divisor,
    }

def show_prediction_examples(
    model,
    sample_ids,
    data_root,
    patch_size,
    num_classes,
    device,
    use_amp,
    num_examples=1,
    fg_prob_threshold=0.55,
    min_component_sizes=None,
    class_prob_thresholds=None,
    class_bias=None
):
    class_names = ['背景', '鼓膜', '锤骨', '砧骨', '镫骨', '鼓岬']
    class_names_plot = ['Background', 'TM', 'Malleus', 'Incus', 'Stapes', 'Promontory']
    structure_colors = [
        (0.90, 0.15, 0.15),  # 鼓膜
        (0.98, 0.55, 0.10),  # 锤骨
        (0.20, 0.70, 0.20),  # 砧骨
        (0.20, 0.45, 0.95),  # 镫骨
        (0.75, 0.30, 0.90),  # 鼓岬
    ]
    structure_cmap = ListedColormap(structure_colors[:max(0, num_classes - 1)])
    structure_norm = BoundaryNorm(
        np.arange(0.5, num_classes + 0.5, 1.0),
        structure_cmap.N
    )
    shown_count = 0

    def class_ratio_text(arr_2d, names):
        total = arr_2d.size
        binc = np.bincount(arr_2d.reshape(-1), minlength=len(names))
        parts = []
        for cls_idx in range(len(names)):
            ratio = 100.0 * float(binc[cls_idx]) / max(1, total)
            if ratio >= 0.01:
                parts.append(f'{names[cls_idx]}:{ratio:.2f}%')
        return ' | '.join(parts) if parts else '无像素'

    for sample_id in sample_ids:
        sample_num = sample_id.split('_')[1]
        vol_path = os.path.join(data_root, sample_id, f'OCT_{sample_num}.nrrd')
        seg_path = resolve_seg_path(sample_id, data_root)
        if seg_path is None:
            continue

        volume_np, _ = nrrd.read(vol_path)  # (D, H, W)
        label_np, _ = nrrd.read(seg_path)   # (D, H, W)

        z_idx = pick_best_visual_slice(label_np=label_np, num_classes=num_classes)

        pred_slice = predict_full_slice_with_tiling(
            model=model,
            volume_np=volume_np,
            z_idx=z_idx,
            patch_size=patch_size,
            device=device,
            use_amp=use_amp,
            num_classes=num_classes,
            stride_hw=(patch_size[1] // 2, patch_size[2] // 2),
            fg_prob_threshold=fg_prob_threshold,
            min_component_sizes=min_component_sizes,
            class_prob_thresholds=class_prob_thresholds,
            class_bias=class_bias
        )
        gt_slice = label_np[z_idx]
        gt_classes = np.unique(gt_slice)
        print(
            f'[{sample_id}] 可视化切片: Z={z_idx} | GT类别数={len(gt_classes[gt_classes > 0])}'
        )
        print(
            f'[{sample_id}] GT类别: {gt_classes.tolist()} | '
            f'预测类别: {np.unique(pred_slice).tolist()}'
        )
        print(f'[{sample_id}] GT占比: {class_ratio_text(gt_slice, class_names)}')
        print(f'[{sample_id}] Pred占比: {class_ratio_text(pred_slice, class_names)}')

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(volume_np[z_idx], cmap='gray')
        axes[0].set_title(f'OCT Slice (sample={sample_id}, Z={z_idx})')
        axes[0].axis('off')

        pred_fg = np.ma.masked_where(pred_slice == 0, pred_slice)
        axes[1].imshow(np.zeros_like(pred_slice), cmap='gray', vmin=0, vmax=1)
        pred_im = axes[1].imshow(pred_fg, cmap=structure_cmap, norm=structure_norm)
        axes[1].set_title(f'Pred Label Slice (Z={z_idx})')
        axes[1].axis('off')

        axes[2].imshow(volume_np[z_idx], cmap='gray', alpha=0.7)
        axes[2].imshow(pred_fg, cmap=structure_cmap, norm=structure_norm, alpha=0.45)
        axes[2].set_title('Pred Overlay')
        axes[2].axis('off')

        cbar = fig.colorbar(pred_im, ax=axes[1], fraction=0.046, pad=0.04, shrink=0.9)
        ticks = list(range(1, num_classes))
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(class_names_plot[1:num_classes])

        plt.tight_layout()
        plt.show()

        shown_count += 1
        if shown_count >= num_examples:
            break

    return shown_count

# ==================== 3. Training ====================
def main():
    data_root = 'DIOME'
    num_classes = 6
    class_names = ['背景', '鼓膜', '锤骨', '砧骨', '镫骨', '鼓岬']
    model_name = 'enhanced'  # 'simple' or 'enhanced'
    model_base_channels = 12
    model_bottleneck_dropout = 0.10
    patch_size = (96, 96, 96)
    batch_size = 1
    num_workers = 0  # auto-tuned below
    learning_rate = 0.0002
    num_epochs = 12
    log_every_n_steps = 10
    best_model_path = 'simple_3dunet_best.pth'
    last_model_path = 'simple_3dunet_last.pth'
    num_visual_examples = 2
    show_loss_plot = True
    train_repeat_factor = 1
    train_fg_sample_prob = 0.80
    train_cache_size = 8
    eval_cache_size = 2
    ce_loss_weight = 1.0
    dice_loss_weight = 1.0
    focal_loss_weight = 0.15
    focal_gamma = 1.5
    class_weight_cache = 'class_weights_v3.npy'
    train_sample_weight_cache = 'train_sample_weights_v3.npz'

    # Keep inference unbiased by default; add thresholds only after model quality improves.
    inference_fg_prob_threshold = None
    inference_class_prob_thresholds = None
    inference_class_bias = None
    inference_min_component_sizes = None

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print(f'训练 patch_size: {patch_size}')
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, 'allow_tf32'):
            torch.backends.cudnn.allow_tf32 = True

    if num_workers <= 0:
        cpu_count = os.cpu_count() or 4
        if device.type == 'cuda':
            # Windows spawn has higher worker overhead; keep workers moderate.
            if os.name == 'nt':
                num_workers = min(4, max(2, cpu_count // 4))
            else:
                num_workers = min(8, max(2, cpu_count // 2))
        else:
            num_workers = max(0, min(2, cpu_count - 1))
    print(f'num_workers: {num_workers}')

    # Dataset object is copied per worker. Disable in-memory sample cache in multi-worker mode.
    if num_workers > 0:
        train_cache_size = 0
        eval_cache_size = 0

    print('正在构建数据集和数据加载器...')
    class_weights = compute_class_weights(
        split_file='train.txt',
        data_root=data_root,
        num_classes=num_classes,
        cache_path=class_weight_cache
    )

    class_sampling_weights = class_weights.cpu().numpy().astype(np.float64)
    class_sampling_weights[0] = 0.0
    class_sampling_weights = np.power(class_sampling_weights, 0.25)
    if num_classes > 1:
        fg_mean = np.mean(class_sampling_weights[1:])
        class_sampling_weights[1:] = class_sampling_weights[1:] / max(1e-8, fg_mean)
    class_sampling_weights = np.clip(class_sampling_weights, 0.0, 1.4)

    train_sample_ids, train_sample_weights = compute_train_sample_weights(
        split_file='train.txt',
        data_root=data_root,
        num_classes=num_classes,
        class_sampling_weights=class_sampling_weights,
        cache_path=train_sample_weight_cache
    )

    train_dataset = DIOMEDataset(
        'train.txt',
        data_root=data_root,
        patch_size=patch_size,
        mode='train',
        num_classes=num_classes,
        fg_sample_prob=train_fg_sample_prob,
        repeat_factor=train_repeat_factor,
        class_sampling_weights=class_sampling_weights,
        cache_size=train_cache_size
    )
    val_dataset = DIOMEDataset(
        'val.txt',
        data_root=data_root,
        patch_size=patch_size,
        mode='val',
        num_classes=num_classes,
        cache_size=eval_cache_size
    )
    print('注意: 当前验证/测试指标基于中心裁块 patch，不是 full-volume 指标。')

    pin_memory = device.type == 'cuda'
    common_loader_kwargs = {}
    if num_workers > 0:
        common_loader_kwargs['persistent_workers'] = True
        common_loader_kwargs['prefetch_factor'] = 2
    expanded_sample_weights = np.tile(train_sample_weights, train_repeat_factor).astype(np.float64)
    train_sampler = WeightedRandomSampler(
        weights=torch.from_numpy(expanded_sample_weights),
        num_samples=len(train_dataset),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **common_loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **common_loader_kwargs
    )

    if model_name == 'enhanced':
        model = Enhanced3DUNet(
            in_channels=1,
            out_channels=num_classes,
            base_channels=model_base_channels,
            bottleneck_dropout=model_bottleneck_dropout
        ).to(device)
    elif model_name == 'simple':
        model = Simple3DUNet(in_channels=1, out_channels=num_classes).to(device)
    else:
        raise ValueError(f'Unknown model_name: {model_name}')
    class_weights = class_weights.to(device)
    print(f'模型: {model_name} | base_channels={model_base_channels} | dropout={model_bottleneck_dropout}')

    print(f'类别权重: {[round(float(x), 4) for x in class_weights.cpu().tolist()]}')
    print(f'类别采样权重(前景): {[round(float(x), 4) for x in class_sampling_weights.tolist()]}')
    top_weight_idx = np.argsort(-train_sample_weights)[:5]
    top_weight_items = [f'{train_sample_ids[i]}:{train_sample_weights[i]:.2f}' for i in top_weight_idx]
    print(f'样本采样权重 Top-5: {top_weight_items}')
    print(f'推理前景阈值: {inference_fg_prob_threshold}')
    print(f'推理分类别阈值: {inference_class_prob_thresholds}')
    print(f'推理分类别偏置: {inference_class_bias}')
    print(f'推理最小连通域: {inference_min_component_sizes}')
    print(f'cache_size(train/val/test): {train_cache_size}/{eval_cache_size}/{eval_cache_size}')
    print(f'loader_kwargs: {common_loader_kwargs}')

    criterion = CombinedSegLoss(
        ce_weight_tensor=class_weights,
        num_classes=num_classes,
        ce_weight=ce_loss_weight,
        dice_weight=dice_loss_weight,
        focal_weight=focal_loss_weight,
        focal_gamma=focal_gamma,
    )
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.6,
        patience=2,
        min_lr=1e-5
    )
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_val_loss = float('inf')
    train_epoch_losses = []
    val_epoch_losses = []

    print('开始训练...')
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        epoch_start_time = time.time()

        for batch_idx, (volumes, labels) in enumerate(train_loader):
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with get_autocast_context(device, use_amp):
                outputs = model(volumes)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            if (batch_idx + 1) % log_every_n_steps == 0:
                print(
                    f'Epoch [{epoch + 1}/{num_epochs}], '
                    f'Step [{batch_idx + 1}/{len(train_loader)}], '
                    f'Loss: {loss.item():.4f}'
                )

        avg_train_loss = running_loss / max(1, len(train_loader))
        avg_val_loss = evaluate(model, val_loader, criterion, device, use_amp)
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        train_epoch_losses.append(avg_train_loss)
        val_epoch_losses.append(avg_val_loss)

        epoch_time = time.time() - epoch_start_time
        print(f'Epoch [{epoch + 1}/{num_epochs}] 完成，耗时: {epoch_time:.2f}秒')
        print(f'  平均训练损失: {avg_train_loss:.4f}')
        print(f'  平均验证损失: {avg_val_loss:.4f}')
        print(f'  当前学习率:   {current_lr:.6f}')
        print('-' * 50)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': best_val_loss,
                    'patch_size': patch_size,
                },
                best_model_path
            )
            print(f'  已更新最佳模型: {best_model_path} (val_loss={best_val_loss:.4f})')

    print('训练完成！')
    torch.save(model.state_dict(), last_model_path)
    print(f'最后一轮模型已保存至: {last_model_path}')

    if show_loss_plot:
        print('弹出 Loss 曲线窗口...')
        show_loss_curve(train_epoch_losses, val_epoch_losses)

    print('\n开始在测试集上评估最终模型...')
    test_dataset = DIOMEDataset(
        'test.txt',
        data_root=data_root,
        patch_size=patch_size,
        mode='test',
        num_classes=num_classes,
        cache_size=eval_cache_size
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **common_loader_kwargs
    )

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f'已加载最佳模型进行测试: {best_model_path}')

    avg_test_loss, avg_fg_dice, avg_class_dice = evaluate_test_metrics(
        model, test_loader, criterion, device, use_amp, num_classes
    )
    print(f'模型在测试集上的平均损失: {avg_test_loss:.4f}')
    print(f'测试集平均前景 Dice(类别1-{num_classes - 1}): {avg_fg_dice:.4f}')
    for class_idx, dice_value in enumerate(avg_class_dice):
        print(f'  类别 {class_idx} Dice: {dice_value:.4f}')

    patch_diag = evaluate_patch_diagnostics(
        model=model,
        data_loader=test_loader,
        device=device,
        use_amp=use_amp,
        num_classes=num_classes
    )
    print('\n[诊断-Patch]')
    print(
        f"  样本数: {patch_diag['num_samples']} | "
        f"非有限输出批次: {patch_diag['non_finite_batch_count']}"
    )
    print(
        f"  平均GT前景占比: {patch_diag['avg_gt_fg_ratio']*100:.2f}% | "
        f"平均Pred前景占比: {patch_diag['avg_pred_fg_ratio']*100:.2f}%"
    )
    print(
        f"  空前景预测样本: {patch_diag['empty_fg_pred_count']}/{patch_diag['num_samples']} | "
        f"单一前景类别样本: {patch_diag['single_fg_pred_count']}/{patch_diag['num_samples']}"
    )
    patch_presence_parts = []
    for cls_idx in range(num_classes):
        patch_presence_parts.append(
            f"{class_names[cls_idx]} GT:{patch_diag['gt_presence_rate'][cls_idx]*100:.1f}%/"
            f"Pred:{patch_diag['pred_presence_rate'][cls_idx]*100:.1f}%"
        )
    print('  类别出现率: ' + ' | '.join(patch_presence_parts))

    slice_diag = evaluate_tiled_slice_diagnostics(
        model=model,
        sample_ids=test_dataset.samples,
        data_root=data_root,
        patch_size=patch_size,
        num_classes=num_classes,
        device=device,
        use_amp=use_amp,
        fg_prob_threshold=inference_fg_prob_threshold,
        min_component_sizes=inference_min_component_sizes,
        class_prob_thresholds=inference_class_prob_thresholds,
        class_bias=inference_class_bias,
        max_slices_per_sample=3
    )
    print('\n[诊断-Tiled Slice]')
    print(
        f"  样本数: {slice_diag['num_samples']} | 切片数: {slice_diag['num_slices']} | "
        f"平均前景Dice(类1-{num_classes-1}): {slice_diag['avg_fg_dice']:.4f}"
    )
    print(
        f"  平均GT前景占比: {slice_diag['avg_gt_fg_ratio']*100:.2f}% | "
        f"平均Pred前景占比: {slice_diag['avg_pred_fg_ratio']*100:.2f}%"
    )
    print(
        f"  空前景预测切片: {slice_diag['empty_fg_pred_count']}/{slice_diag['num_slices']} | "
        f"单一前景类别切片: {slice_diag['single_fg_pred_count']}/{slice_diag['num_slices']}"
    )
    for class_idx, dice_value in enumerate(slice_diag['avg_class_dice']):
        print(f'  Slice 类别 {class_idx} Dice: {dice_value:.4f}')
    slice_presence_parts = []
    for cls_idx in range(num_classes):
        slice_presence_parts.append(
            f"{class_names[cls_idx]} GT:{slice_diag['gt_presence_rate'][cls_idx]*100:.1f}%/"
            f"Pred:{slice_diag['pred_presence_rate'][cls_idx]*100:.1f}%"
        )
    print('  类别出现率: ' + ' | '.join(slice_presence_parts))

    visual_samples = pick_visual_samples(
        sample_ids=test_dataset.samples,
        data_root=data_root,
        num_classes=num_classes,
        num_examples=num_visual_examples
    )
    print(f'本次可视化样本: {visual_samples}')

    shown_count = show_prediction_examples(
        model=model,
        sample_ids=visual_samples,
        data_root=data_root,
        patch_size=patch_size,
        num_classes=num_classes,
        device=device,
        use_amp=use_amp,
        num_examples=len(visual_samples),
        fg_prob_threshold=inference_fg_prob_threshold,
        min_component_sizes=inference_min_component_sizes,
        class_prob_thresholds=inference_class_prob_thresholds,
        class_bias=inference_class_bias
    )
    print(f'已弹出预测可视化窗口，样本数: {shown_count}')

if __name__ == '__main__':
    main()




