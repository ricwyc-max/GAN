# GAN - 生成对抗网络

基于 PyTorch 实现的生成对抗网络（Generative Adversarial Network），用于手写数字生成（MNIST数据集）。

## 📖 项目简介

本项目实现了一个经典的 GAN 模型，包含生成器（Generator）和判别器（Discriminator）。生成器负责从随机噪声中生成手写数字图片，判别器则负责区分真实图片和生成图片。两者通过对抗训练相互博弈，最终生成器能够生成逼真的手写数字。

## ✨ 特性

- **简洁实现**：使用 PyTorch 构建，代码结构清晰易懂
- **标签平滑**：采用标签平滑技术防止模式崩溃
- **梯度裁剪**：支持梯度裁剪，增强训练稳定性
- **训练可视化**：实时打印损失，定期保存生成样本
- **潜空间可视化**：2维潜空间设计，便于观察和可视化

## 📁 项目结构

```
GAN/
├── GAN.py                 # 主程序文件
├── README.md              # 项目说明文档
├── 为啥判别器容易训练而生成器却很难训练？.md  # 技术解析文档
├── data/                  # 数据目录（自动下载）
├── gan_samples_1/         # 生成样本保存目录
│   ├── real_image.png     # 真实图片样本
│   └── fake_image-*.png   # 各轮次生成的假图片
├── G.ckpt                 # 生成器模型权重
└── D.ckpt                 # 判别器模型权重
```
# GAN 版本更新说明

## Version 1.1.0 (2026-03-30)

### 🚀 新增特性

#### 1. 反卷积生成器架构
- **新增** `build_deconv_generator`：基于转置卷积（ConvTranspose2d）的生成器
- 相比原MLP生成器，反卷积架构能更好地捕捉图像空间结构
- 生成图像质量显著提升，细节更丰富

**架构对比：**
| 组件 | 原MLP版本 | 新反卷积版本 |
|------|-----------|--------------|
| 特征提取 | 全连接层 | 卷积+反卷积层 |
| 空间结构 | 忽略（展平处理） | 保留（2D特征图） |
| 参数量 | ~500K | ~2.5M |
| 生成质量 | 模糊 | 清晰 |

#### 2. 多样性增强机制
- **新增** `lambda_div` 超参数（默认0.5）：控制生成图像的多样性权重
- **新增** `batch_pairwise_difference_fast()`：批量计算批次内图像差异
- **改进** 生成器损失函数：`L_G = L_gan + lambda_div * (-diff_score)`

**效果说明：**
- `lambda_div = 0`：仅追求逼真，易模式崩溃
- `lambda_div = 0.5`：平衡逼真与多样性（推荐）
- `lambda_div = 1.0`：多样性权重增加
- `lambda_div = 10.0`：多样性主导，可能牺牲质量

#### 3. 标签平滑
- **新增** `get_labels(batch, smooth=True)` 函数
- 使用平滑标签（真实图→0.9，假图→0.1）替代硬标签（1/0）
- 有效防止判别器过于自信，缓解模式崩溃

#### 4. 梯度裁剪
- 添加 `torch.nn.utils.clip_grad_norm_()` 调用（默认max_norm=1.0）
- 增强训练稳定性，防止梯度爆炸

### 🔧 优化改进

#### 训练流程优化
- 分离 `reset_grad()` 函数统一管理梯度清零
- 支持MLP和反卷积两种生成器的独立优化器
- 优化器学习率统一调整为 `0.0001`（原为0.001）

#### 代码结构优化
- 删除冗余的 `import` 语句（`netron`, `OrderedDict`等）
- 统一 `device` 定义位置
- 增加详细的代码注释

### 📊 参数变更

| 参数 | 原值 | 新值 | 说明 |
|------|------|------|------|
| `learning_rate` | 0.001 | 0.0001 | 降低学习率，训练更稳定 |
| `lambda_div` | - | 0.5 | 新增多样性权重 |
| `n_critic` | - | 2 | 新增判别器训练频率（预留） |
| 生成器层数 | 4层 | 9层 | MLP版本加深 |

### 🔄 兼容性说明

- **向后兼容**：保留原MLP生成器代码（已注释），可快速切换
- **模型权重**：新版本生成器权重保存为 `G.ckpt`，与旧版本不兼容
- **推荐使用**：反卷积生成器版本

### 📁 文件变更

```
GAN/
├── GAN.py                 # 重构：反卷积生成器、多样性损失、标签平滑
├── README.md              # 更新：反映新特性
├── G.ckpt                 # 新格式：反卷积生成器权重
└── D.ckpt                 # 判别器权重（格式不变）
```

### 📝 使用示例

#### 切换生成器版本
```python
# 使用MLP版本（注释取消）
fake_images = G(z)
g_optimizer.step()

# 使用反卷积版本（当前默认）
fake_images = build_deconv_generator(z)
build_deconv_generator_optimizer.step()
```

#### 调整多样性
```python
# 文件开头修改 lambda_div 值
lambda_div = 0.5   # 平衡
lambda_div = 0     # 关闭多样性增强
lambda_div = 1.0   # 强多样性
```

### ⚠️ 已知问题

1. `n_critic` 参数当前未启用（预留用于后续优化）
2. 反卷积生成器训练较慢（参数量增加约5倍）
3. `build_deconv_generator` 与 `D` 的输入输出格式需要手动 `view` 展平

### 🔜 下版本计划

- [ ] 启用 `n_critic` 动态训练策略
- [ ] 实现 WGAN-GP 损失函数
- [ ] 添加 FID 评估指标
- [ ] 支持多GPU训练

---

**升级建议**：建议所有用户升级到 v1.1.0，反卷积架构能显著提升生成质量。如有特殊需求（如极简模型），可切换回MLP版本。

---

## 🎨 生成图片演化过程  （让我们康康生成器为了骗过判别器做了哪些努力？😕）

### Epoch 10
![Epoch 10](gan_samples_1/fake_image-10.png)

### Epoch 20
![Epoch 20](gan_samples_1/fake_image-20.png)

### Epoch 30
![Epoch 30](gan_samples_1/fake_image-30.png)

### Epoch 40
![Epoch 40](gan_samples_1/fake_image-40.png)

### Epoch 50
![Epoch 50](gan_samples_1/fake_image-50.png)

### Epoch 60
![Epoch 60](gan_samples_1/fake_image-60.png)

### Epoch 70
![Epoch 70](gan_samples_1/fake_image-70.png)

### Epoch 80
![Epoch 80](gan_samples_1/fake_image-80.png)

### Epoch 90
![Epoch 90](gan_samples_1/fake_image-90.png)

### Epoch 100
![Epoch 100](gan_samples_1/fake_image-100.png)

### Epoch 140
![Epoch 140](gan_samples_1/fake_image-140.png)

### Epoch 150
![Epoch 150](gan_samples_1/fake_image-150.png)

### Epoch 160
![Epoch 160](gan_samples_1/fake_image-160.png)

### Epoch 170
![Epoch 170](gan_samples_1/fake_image-170.png)

### Epoch 180
![Epoch 180](gan_samples_1/fake_image-180.png)

### Epoch 190
![Epoch 190](gan_samples_1/fake_image-190.png)

### Epoch 210
![Epoch 210](gan_samples_1/fake_image-220.png)

### Epoch 220
![Epoch 220](gan_samples_1/fake_image-220.png)

### Epoch 220
![Epoch 220](gan_samples_1/fake_image-230.png)

### Epoch 220
![Epoch 220](gan_samples_1/fake_image-240.png)

### 最终结果（剩下的自己看文件夹）
### Epoch 500
![Epoch 500](gan_samples_1/fake_image-500.png)

---

## 🚀 快速开始

### 环境要求

- Python 3.6+
- PyTorch 1.0+
- torchvision
- numpy
- matplotlib
- pandas
- tqdm

### 安装依赖

```bash
pip install torch torchvision numpy matplotlib pandas tqdm
```

### 运行训练

```bash
python GAN.py
```

首次运行会自动下载 MNIST 数据集到 `./data` 目录。

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_epoch` | 500 | 训练轮数 |
| `batch_size` | 128 | 批次大小 |
| `learning_rate` | 0.0002 | 学习率 |
| `latent_size` | 2 | 潜空间维度 |
| `hidden_size` | 256 | 隐藏层维度 |

## 🏗️ 模型架构

### 生成器（Generator）

```
Linear(2 → 256) + BatchNorm + LeakyReLU
Linear(256 → 256) + BatchNorm + LeakyReLU  (重复多次)
Linear(256 → 784) + Tanh
```

- 输入：2维随机噪声（标准正态分布）
- 输出：784维图片像素（28×28）

### 判别器（Discriminator）

```
Linear(784 → 256) + LeakyReLU
Linear(256 → 256) + LeakyReLU
Linear(256 → 1) + Sigmoid
```

- 输入：784维图片向量
- 输出：0-1之间的概率值（真/假）

## 📊 训练策略

### 标签平滑

使用平滑标签替代硬标签（1→0.9，0→0.1），防止判别器过于自信：

```python
real_labels = torch.full((batch_size, 1), 0.9, device=device)
fake_labels = torch.full((batch_size, 1), 0.1, device=device)
```

### 损失函数

- 判别器损失：`L_D = BCE(D(real), 0.9) + BCE(D(fake), 0.1)`
- 生成器损失：`L_G = BCE(D(G(z)), 0.9)`

### 训练流程

1. 固定生成器，训练判别器区分真假图片
2. 固定判别器，训练生成器生成更逼真的图片
3. 循环交替训练

## 📈 训练过程

训练过程中会打印以下信息：

```
Epoch[1/500],step[200/469],d_loss:1.2500,g_loss:1.3000,D(x):0.75,D(G(z)):0.25
```

- `d_loss`：判别器损失（越小越好）
- `g_loss`：生成器损失（越小越好）
- `D(x)`：判别器对真实图片的输出（期望接近0.9）
- `D(G(z))`：判别器对生成图片的输出（期望接近0.9）

### 定期保存

- 每10个epoch保存一次生成图片样本到 `gan_samples_1/` 目录
- 训练结束后保存模型权重 `G.ckpt` 和 `D.ckpt`

## 🔍 可视化

### 损失曲线

训练结束后会显示判别器和生成器的损失曲线（半对数坐标）：

```python
plt.semilogy(x_axis, D_loss_list, label='D_loss')
plt.semilogy(x_axis, G_loss_list, label='G_loss')
```

### 生成图片

- `real_image.png`：真实图片样本
- `fake_image-{epoch}.png`：各轮次生成的图片

## 📸 真实图片示例

![真实图片](gan_samples/real_image.png)

## 🎨 生成图片演化过程  （让我们康康生成器为了骗过判别器做了哪些努力？😕）

### Epoch 10
![Epoch 10](gan_samples/fake_image-10.png)

### Epoch 20
![Epoch 20](gan_samples/fake_image-20.png)

### Epoch 30
![Epoch 30](gan_samples/fake_image-30.png)

### Epoch 40
![Epoch 40](gan_samples/fake_image-40.png)

### Epoch 50
![Epoch 50](gan_samples/fake_image-50.png)

### Epoch 60
![Epoch 60](gan_samples/fake_image-60.png)

### Epoch 70
![Epoch 70](gan_samples/fake_image-70.png)

### Epoch 80
![Epoch 80](gan_samples/fake_image-80.png)

### Epoch 90
![Epoch 90](gan_samples/fake_image-90.png)

### Epoch 100
![Epoch 100](gan_samples/fake_image-100.png)

### Epoch 140
![Epoch 140](gan_samples/fake_image-140.png)

### Epoch 150
![Epoch 150](gan_samples/fake_image-150.png)

### Epoch 160
![Epoch 160](gan_samples/fake_image-160.png)

### Epoch 170
![Epoch 170](gan_samples/fake_image-170.png)

### Epoch 180
![Epoch 180](gan_samples/fake_image-180.png)

### Epoch 190
![Epoch 190](gan_samples/fake_image-190.png)

### Epoch 200
![Epoch 200](gan_samples/fake_image-200.png)

## 💡 常见问题与解决

### 判别器损失接近0，生成器损失很高

- 原因：判别器太强，生成器梯度消失
- 解决：降低判别器学习率，或增加生成器训练频率

### 模式崩溃（生成图片单一）

- 原因：生成器只学习生成某类数字
- 解决：使用标签平滑、调整潜空间维度、增加生成器容量

### 生成图片模糊

- 原因：模型容量不足或训练不充分
- 解决：增加隐藏层维度、延长训练轮数、将多层感知机换成卷积

## 📚 技术解析

更多技术细节请参考：[为啥判别器容易训练而生成器却很难训练？.md](./为啥判别器容易训练而生成器却很难训练？.md)

该文档详细解释了：
- 判别器与生成器任务难度的差异
- 梯度消失问题
- 模式崩溃原因
- 生成器需要更多层的原因

## 📝 待改进方向

- [ ] 添加 WGAN-GP 损失函数
- [ ] 实现 DCGAN 卷积架构
- [ ] 支持更多数据集（CIFAR-10、CelebA）
- [ ] 添加 FID 评估指标
- [ ] 实现潜空间插值可视化

## 📄 许可证

MIT License

## 🙏 致谢

本项目基于 MNIST 数据集和 PyTorch 框架实现，参考了 GAN 原始论文和经典实现。

