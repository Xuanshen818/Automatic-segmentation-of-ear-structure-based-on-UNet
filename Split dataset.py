import os
import random

data_root = 'DIOME'
samples = [f for f in os.listdir(data_root) if f.startswith('sample_')]
samples.sort()

# 随机打乱并划分 (例如: 70%训练, 15%验证, 15%测试)
random.seed(42)
random.shuffle(samples)

split_train = int(0.7 * len(samples))
split_val = int(0.85 * len(samples))

train_samples = samples[:split_train]
val_samples = samples[split_train:split_val]
test_samples = samples[split_val:]

# 保存划分
def save_split(filepath, sample_list):
    with open(filepath, 'w') as f:
        for s in sample_list:
            f.write(s + '\n')

save_split('train.txt', train_samples)
save_split('val.txt', val_samples)
save_split('test.txt', test_samples)

print(f"总计 {len(samples)} 个样本")
print(f"训练集: {len(train_samples)}, 验证集: {len(val_samples)}, 测试集: {len(test_samples)}")