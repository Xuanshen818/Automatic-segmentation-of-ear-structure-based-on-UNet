import nrrd
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取一个样本
data_path = 'DIOME/sample_0/OCT_0.nrrd'
label_path = 'DIOME/sample_0/annotations/merged/seg_merged.seg.nrrd'

volume, header = nrrd.read(data_path)
label, label_header = nrrd.read(label_path)

print(f"图像数据形状 (Z, Y, X): {volume.shape}")
print(f"图像数据类型: {volume.dtype}")
print(f"图像像素值范围: [{volume.min()}, {volume.max()}]")
print(f"标签唯一值: {np.unique(label)}")
print(f"标签含义对应: 0=背景, 1=鼓膜, 2=锤骨, 3=砧骨, 4=镫骨, 5=鼓岬")

# 2. 可视化中间切片
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

slice_idx = volume.shape[0] // 2
axes[0].imshow(volume[slice_idx], cmap='gray')
axes[0].set_title(f'OCT Slice (Z={slice_idx})')
axes[0].axis('off')

axes[1].imshow(label[slice_idx], cmap='jet', vmin=0, vmax=5)
axes[1].set_title(f'Label Slice (Z={slice_idx})')
axes[1].axis('off')

# 叠加显示
axes[2].imshow(volume[slice_idx], cmap='gray', alpha=0.7)
axes[2].imshow(label[slice_idx], cmap='jet', alpha=0.3, vmin=0, vmax=5)
axes[2].set_title('Overlay')
axes[2].axis('off')

plt.show()