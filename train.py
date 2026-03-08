import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nrrd
import os
import time
import random

# ==================== 1. 数据加载Dataset类 ====================
class DIOMEDataset(Dataset):
    def __init__(
        self,
        split_file,
        data_root='DIOME',
        patch_size=(96, 96, 96),
        mode='train',
        num_classes=6
    ):
        """
        参数:
            split_file: 划分文件路径 (如 'train.txt')
            data_root: 数据集根目录
            patch_size: 3D随机/中心裁块大小，格式 (D, H, W)
            mode: 'train' 使用随机裁剪，'val'/'test' 使用中心裁剪
            num_classes: 类别数，用于标签范围检查
        """
        with open(split_file, 'r') as f:
            # 读取样本列表，并去除换行符
            self.samples = [line.strip() for line in f if line.strip()]
        self.data_root = data_root
        self.patch_size = patch_size
        self.mode = mode
        self.num_classes = num_classes

        if mode not in {'train', 'val', 'test'}:
            raise ValueError(f"mode 必须是 'train'/'val'/'test'，当前为: {mode}")

        # 训练前先校验数据路径，避免训练中途才报错
        self._validate_sample_paths()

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
        return len(self.samples)

    def __getitem__(self, idx):
        sample_id = self.samples[idx]  # 例如 'sample_0'
        vol_path, merged_seg_path, fallback_seg_path = self._build_paths(sample_id)
        seg_path = self._resolve_seg_path(merged_seg_path, fallback_seg_path)

        # 使用nrrd读取数据
        volume, _ = nrrd.read(vol_path)    # 形状: (D, H, W)
        label, _ = nrrd.read(seg_path)     # 形状: (D, H, W)

        volume, label = self._crop_volume_and_label(volume, label)

        label_min = int(label.min())
        label_max = int(label.max())
        if label_min < 0 or label_max >= self.num_classes:
            raise ValueError(
                f'{sample_id} 标签值越界: min={label_min}, max={label_max}, '
                f'num_classes={self.num_classes}'
            )

        # 将数据转换为PyTorch张量，并调整维度顺序。
        # PyTorch卷积层期望的格式为: (通道, 深度, 高度, 宽度)
        volume = torch.from_numpy(
            np.ascontiguousarray(volume, dtype=np.float32)
        ).unsqueeze(0)  # (1, patch_D, patch_H, patch_W)
        label = torch.from_numpy(
            np.ascontiguousarray(label, dtype=np.int64)
        )              # (patch_D, patch_H, patch_W)

        # 简单归一化到[0, 1]，有助于模型稳定训练
        volume = volume / 255.0

        return volume, label

# ==================== 2. 定义一个简单的3D UNet模型 ====================
class Simple3DUNet(nn.Module):
    """
    一个极简的3D UNet编码器-解码器结构，用于验证流程。
    注意: 这是一个非常小的模型，实际效果可能有限，主要用于测试。
    """
    def __init__(self, in_channels=1, out_channels=6):
        super(Simple3DUNet, self).__init__()
        # 编码器 (下采样)
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool3d(2) # 下采样后: (250, 512, 250)

        self.enc2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        # 解码器 (上采样)
        self.upconv1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1), # 跳层连接后通道数为32
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        # 最终输出层
        self.final_conv = nn.Conv3d(16, out_channels, kernel_size=1)

    def forward(self, x):
        # 编码路径
        enc1_out = self.enc1(x)   # 保留用于跳层连接
        x = self.pool1(enc1_out)
        enc2_out = self.enc2(x)

        # 解码路径
        x = self.upconv1(enc2_out)
        # 跳层连接：将编码器第一层的输出与上采样结果在通道维度拼接
        # 需要确保空间尺寸一致，这里因为尺寸是整数，所以直接拼接。复杂情况下需要裁剪或插值。
        x = torch.cat([enc1_out, x], dim=1)
        x = self.dec1(x)

        x = self.final_conv(x)
        return x

def evaluate(model, data_loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for volumes, labels in data_loader:
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(volumes)
                loss = criterion(outputs, labels)
            total_loss += loss.item()

    return total_loss / max(1, len(data_loader))

# ==================== 3. 主训练函数 ====================
def main():
    # 可调超参数
    data_root = 'DIOME'
    num_classes = 6
    patch_size = (96, 96, 96)
    batch_size = 1
    num_workers = 0
    learning_rate = 0.001
    num_epochs = 5
    best_model_path = 'simple_3dunet_best.pth'
    last_model_path = 'simple_3dunet_last.pth'

    # 固定随机种子，保证可复现
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"训练 patch_size: {patch_size}")

    # 创建数据集和数据加载器
    print("正在创建数据集和数据加载器...")
    train_dataset = DIOMEDataset(
        'train.txt', data_root=data_root, patch_size=patch_size, mode='train', num_classes=num_classes
    )
    val_dataset = DIOMEDataset(
        'val.txt', data_root=data_root, patch_size=patch_size, mode='val', num_classes=num_classes
    )

    # **重要提醒**：3D数据非常消耗显存，Batch Size通常只能为1或2。
    # 如果你的GPU显存较小（如<8GB），请将batch_size设为1，并可能需要在后续裁剪图像。
    pin_memory = device.type == 'cuda'
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    # 初始化模型、损失函数和优化器
    model = Simple3DUNet(in_channels=1, out_channels=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()  # 用于多分类分割的标准损失函数
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_val_loss = float('inf')

    print("开始训练...")
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        epoch_start_time = time.time()

        for batch_idx, (volumes, labels) in enumerate(train_loader):
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 清零梯度
            optimizer.zero_grad(set_to_none=True)

            # 前向传播
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(volumes) # outputs形状: (B, C, D, H, W)
                # 计算损失
                loss = criterion(outputs, labels) # labels形状: (B, D, H, W)
            # 反向传播和优化
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            # 每处理几个批次打印一次信息
            if (batch_idx + 1) % 5 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

        # 计算平均训练损失
        avg_train_loss = running_loss / max(1, len(train_loader))

        # 验证阶段 (在每个epoch后评估)
        avg_val_loss = evaluate(model, val_loader, criterion, device, use_amp)

        epoch_time = time.time() - epoch_start_time
        print(f'Epoch [{epoch+1}/{num_epochs}] 完成，耗时: {epoch_time:.2f}秒')
        print(f'  平均训练损失: {avg_train_loss:.4f}')
        print(f'  平均验证损失: {avg_val_loss:.4f}')
        print('-' * 50)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'patch_size': patch_size,
                },
                best_model_path
            )
            print(f'  已更新最佳模型: {best_model_path} (val_loss={best_val_loss:.4f})')

    print('训练完成！')

    torch.save(model.state_dict(), last_model_path)
    print(f"最后一轮模型已保存至: {last_model_path}")

    # ==================== 4. (可选) 在测试集上评估 ====================
    print("\n开始在测试集上评估最终模型...")
    test_dataset = DIOMEDataset(
        'test.txt', data_root=data_root, patch_size=patch_size, mode='test', num_classes=num_classes
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"已加载最佳模型进行测试: {best_model_path}")

    avg_test_loss = evaluate(model, test_loader, criterion, device, use_amp)
    print(f'模型在测试集上的平均损失: {avg_test_loss:.4f}')

if __name__ == '__main__':
    main()
