__author__ = 'Eric'

#=================================导包=======================================
import numpy as np
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,random_split
from torchvision import datasets
from torchvision import transforms
import matplotlib.pyplot as plt
import pandas as pd
import netron
from collections import OrderedDict
import os
from torchvision.utils import save_image

# 在文件开头定义
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


"""
GAN生成对抗网络
"""
# =================================设置超参数=================================
# 查看当前环境是否有GPU，有则使用，否则使用CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')

# 定义超参数
random_seed = 456
learning_rate = 0.001
num_epoch = 500
batch_size = 128
latent_size = 100  # 使用2维潜空间便于可视化
image_size = 28 * 28  # 784
hidden_size = 256
#优化GAN的G
lambda_div = 0.5 #差异性权重，权重越大，损失中越同质损失越大，生成的图越多样性
'''
lambda_div = 0：完全不考虑多样性，只追求图像逼真（容易导致 mode collapse，生成器只会生成几种相同的图像）
lambda_div = 0.1：多样性占 10% 的权重，主要追求逼真，稍微鼓励多样性
lambda_div = 1.0：逼真和多样性同等重要
lambda_div = 10.0：多样性占主导，可能生成完全不同的图像但质量很差
'''

# 设置随机种子（确保可重复性）
torch.manual_seed(random_seed)
np.random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 创建保存目录
sample_dir = './gan_samples_1'
os.makedirs(sample_dir, exist_ok=True)

#==================================00加载数据=================================
from torchvision import datasets, transforms

# 定义数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),           # 转为Tensor，归一化到[0,1]
    # transforms.Normalize((0.5,), (0.5,))  # 可选：归一化到[-1,1]
])

# 加载训练集
train_dataset = datasets.MNIST(
    root='./data',           # 数据保存路径
    train=True,              # True=训练集，False=测试集
    transform=transform,     # 数据预处理
    download=True            # 自动下载
)

# 加载测试集
test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    transform=transform,
    download=True
)

# 划分训练集和验证集
m = len(train_dataset)
train_data, val_data = random_split(
    train_dataset, [int(m - m*0.2), int(m*0.2)]
)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(val_data, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

print(f"Train samples: {len(train_data)}")
print(f"Validation samples: {len(val_data)}")
print(f"Test samples: {len(test_dataset)}")


#==================================01构建判别器=================================
#使用LeakyReLU作为激活函数，经过两个全连接层，输出一个节点，最后经过Sigmoid输出，用于真假二分类
# D = nn.Sequential(
#     nn.Linear(image_size,hidden_size),
#     nn.LeakyReLU(0.2),
#     nn.Linear(hidden_size,hidden_size),
#     nn.LeakyReLU(0.2),
#     nn.Linear(hidden_size,hidden_size),
#     nn.LeakyReLU(0.2),
#     nn.Linear(hidden_size,hidden_size),
#     nn.LeakyReLU(0.2),
#     nn.Linear(hidden_size,1),
#     nn.Sigmoid()
# )
D = nn.Sequential(
    nn.Linear(image_size,hidden_size),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,1),
    nn.Sigmoid()
)
#==================================02构建生成器=================================
#GAN的生成器与VAE的生成器类似，不同的是GAN的输出为nn.tanh，它可以使得数据分布在[-1,1]之间。
#其输入是潜在空间的向量z，输出维度与真图像的维度相同
G = nn.Sequential(
    nn.Linear(latent_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,hidden_size),
    nn.BatchNorm1d(hidden_size,momentum=0.8),
    nn.LeakyReLU(0.2),
    nn.Linear(hidden_size,image_size),
    nn.Tanh()

)


# ================================== 02 构建生成器（反卷积版本，适配 MNIST 28x28） =================================
# 基于反卷积（转置卷积）的生成器
# 输入：潜在向量 z [batch, latent_size]
# 输出：图像 [batch, img_channels, 28, 28]，值范围 [-1, 1]

img_size = 28                      # MNIST 图像尺寸 28x28
img_channels = 1                   # 灰度图通道数
feature_dim = 64                   # 基础特征维度

# 计算初始特征图大小和上采样次数
# 更好的方案：从 7x7 开始，7 -> 14 -> 28 (2次上采样)

init_size = 7                      # 初始特征图大小 7x7
num_upsample = 2                   # 上采样次数：7 -> 14 -> 28

build_deconv_generator = nn.Sequential(
    # ========== 全连接层：将潜在向量映射到初始特征图空间 ==========
    # 输入：latent_size 维的潜在向量 (默认 100)
    # 输出：feature_dim * 4 * 7 * 7 维的向量（因为要经过2次上采样，通道数减半2次：64*4 -> 64*2 -> 64）
    nn.Linear(latent_size, feature_dim * 4 * init_size * init_size),
    nn.BatchNorm1d(feature_dim * 4 * init_size * init_size),
    nn.ReLU(True),

    # ========== 重塑操作：将一维向量变为 4D 特征图 ==========
    # 输入形状：[batch, feature_dim*4*7*7]
    # 输出形状：[batch, feature_dim*4, 7, 7]
    nn.Unflatten(dim=1, unflattened_size=(feature_dim * 4, init_size, init_size)),

    # ========== 反卷积块 1: 7x7 → 14x14 ==========
    nn.Conv2d(feature_dim * 4, feature_dim * 4, kernel_size=3, stride=1, padding=1),
    nn.ConvTranspose2d(feature_dim * 4, feature_dim * 2, kernel_size=4, stride=2, padding=1),
    nn.BatchNorm2d(feature_dim * 2),
    nn.ReLU(True),

    # ========== 反卷积块 2: 14x14 → 28x28 ==========
    nn.Conv2d(feature_dim * 2, feature_dim * 2, kernel_size=3, stride=1, padding=1),
    nn.ConvTranspose2d(feature_dim * 2, feature_dim, kernel_size=4, stride=2, padding=1),
    nn.BatchNorm2d(feature_dim),
    nn.ReLU(True),

    # ========== 输出层: 28x28 → 28x28 (调整通道数) ==========
    nn.Conv2d(feature_dim, img_channels, kernel_size=3, stride=1, padding=1),
    nn.Tanh()
)

#==================================03定义损失函数，优化器等=================================
#通常在深度学习中，图像数据可能经过了标准化处理，取值范围从[0,1]或者[-1,1]
#denorm函数的作用就是将输入数据范围从[-1,1]转回到[0,1]，即逆标准化的过程
#clamp(0,1)是限制（clamp）操作，确保返回的数据不会超出0到1的范围
#把判别器和生成器迁移到GPU上
D = D.to(device)
G = G.to(device)
build_deconv_generator = build_deconv_generator.to(device)

#定义判别器的损失函数交叉熵及优化器
criterion = nn.BCELoss()
d_optimizer = torch.optim.Adam(D.parameters(),lr=0.0001)
g_optimizer = torch.optim.Adam(G.parameters(),lr=0.0001)
build_deconv_generator_optimizer = torch.optim.Adam(build_deconv_generator.parameters(),lr=0.0001)

#Clamp函数x限制在区间[min,max]内
def denorm(x):
    out = (x+1)/2
    return out.clamp(0,1)

def reset_grad():
    d_optimizer.zero_grad()
    g_optimizer.zero_grad()
    build_deconv_generator_optimizer.zero_grad()

def batch_pairwise_difference_fast(fake_images):
    """
    结果：一个介于 0 到 1（或 0 到 2，取决于像素范围）的标量数值。
    例如：
    如果所有图像完全相同 → normalized_diff = 0
    如果所有图像完全相反（如一张全0，一张全1）→ normalized_diff ≈ 1（当像素值在 [0,1] 范围时）
    向量化版本，计算效率更高
    """
    batch_size = fake_images.size(0)

    if batch_size < 2:
        return torch.tensor(0.0, device=fake_images.device)

    # 展平: [batch, C*H*W]
    flat = fake_images.view(batch_size, -1)
    num_pixels = flat.size(1)

    # 计算所有两两组合的差异矩阵
    # 方法: 利用广播，计算所有点对之间的 L1 距离
    # 扩展维度: [batch, 1, D] 和 [1, batch, D] -> [batch, batch, D]
    diff_matrix = torch.abs(flat.unsqueeze(1) - flat.unsqueeze(0))  # [batch, batch, D]

    # 提取上三角部分（不包括对角线）
    mask = torch.triu(torch.ones(batch_size, batch_size, device=fake_images.device), diagonal=1).bool()
    upper_tri_diffs = diff_matrix[mask]  # [num_pairs, D]

    # 对每个 pair 求和，然后求平均
    total_diff = upper_tri_diffs.sum()
    num_pairs = mask.sum().item()

    normalized_diff = total_diff / (num_pairs * num_pixels)

    return normalized_diff

#开始训练
total_step = len(train_loader)

#==================================04训练模型=================================
#============================防止出现模式崩溃策略========================
# 添加标签平滑
def get_labels(batch_size, smooth=True):
    if smooth:
        real_labels = torch.full((batch_size, 1), 0.9, device=device)  # 标签平滑 1->0.9
        fake_labels = torch.full((batch_size, 1), 0.1, device=device)  # 标签平滑 0->0.1
    else:
        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)
    return real_labels, fake_labels

# 训练参数
n_critic = 2  # 每训练2次生成器，训练1次判别器
#=================================================================

for epoch in range(num_epoch):
    D_loss_list,G_loss_list = [],[]
    for i,(images,_) in enumerate(train_loader):
        #[batch_size, 1, 28, 28]--------->[batch_size, 784]
        images = images.reshape(images.size(0), -1).to(device)

        #定义图像是真或假的标签
        batch = images.size(0)  # 实际批次大小
        # real_labels = torch.ones(batch,1).to(device)# 真 = 1
        # fake_labels = torch.zeros(batch,1).to(device)# 假 = 0

        # 获取平滑标签
        real_labels, fake_labels = get_labels(batch, smooth=True)


        #====================================================
        #                   训练判别器
        #           冷启动，先慢训练，后快训练
        #====================================================
        # 关键修改：不是每个batch都训练判别器
        # if (i % n_critic == 0) and (i<(375/2)):  # 每训练2次生成器，训练1次判别器（只在前1/2个batch中起效）
        # 训练判别器（不是每次都训练）
        # d_optimizer.zero_grad()  # 只清零判别器的梯度

        #定义判别器对真图片的损失函数
        outputs = D(images)
        d_loss_real = criterion(outputs,real_labels)
        real_score = outputs

        #定义判别器对假图片（即由潜在空间点生成的图片）的损失函数
        z = torch.randn(batch,latent_size).to(device)
        #==================================================
        #1、使用MLP版本
        # with torch.no_grad():  # 训练D时G不更新
        #     fake_images = G(z)
        #==================================================
        #2、使用反卷积版本
        with torch.no_grad():  # 训练D时G不更新
            fake_images = build_deconv_generator(z)
            fake_images = fake_images.view(batch_size, -1)#展平
        #==================================================
        outputs = D(fake_images)
        d_loss_fake = criterion(outputs,fake_labels)
        fake_score = outputs

        #得到判别器总的损失函数
        d_loss = d_loss_real+d_loss_fake
        D_loss_list.append(d_loss.item())

        #对生成器、判别器的梯度清零
        reset_grad()#梯度清零
        d_loss.backward()#反向传播
        # 添加梯度裁剪
        # torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
        d_optimizer.step()#参数更新

        #对判别器的权重进行截取(不重要，可以不做)
        # for p in D.parameters():
        #     p.detach().clamp_(-0.01,0.01)

        #Train the generator every n_critic iterations
        #if i%5 == 0:

        # elif i>=(375/2):#在后1/2个batch，每次都更新！
        #                 # 训练判别器（不是每次都训练）
        #     # d_optimizer.zero_grad()  # 只清零判别器的梯度
        #
        #     #定义判别器对真图片的损失函数
        #     outputs = D(images)
        #     d_loss_real = criterion(outputs,real_labels)
        #     real_score = outputs
        #
        #     #定义判别器对假图片（即由潜在空间点生成的图片）的损失函数
        #     z = torch.randn(batch,latent_size).to(device)
        #     with torch.no_grad():  # 训练D时G不更新
        #         fake_images = G(z)
        #     outputs = D(fake_images)
        #     d_loss_fake = criterion(outputs,fake_labels)
        #     fake_score = outputs
        #
        #     #得到判别器总的损失函数
        #     d_loss = d_loss_real+d_loss_fake
        #     D_loss_list.append(d_loss.item())
        #
        #     #对生成器、判别器的梯度清零
        #     reset_grad()#梯度清零
        #     d_loss.backward()#反向传播
        #     # 添加梯度裁剪
        #     # torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
        #     d_optimizer.step()#参数更新



        #====================================================
        #                   训练生成器
        #====================================================
        # # 关键修改：不是每个batch都训练生成器
        # if i % n_critic == 0:  # 每训练5次判别器，训练1次生成器
        #定义生成器对假图片的损失函数，这里我们要求
        #判别器生成的图片越来越像真的图片，故损失函数中
        #的标签改为真图片的标签，即希望生成的假图片，
        #越来越靠近真图片
        # g_optimizer.zero_grad()  # 只清零生成器的梯度
        z = torch.randn(batch,latent_size).to(device)
        #==================================================
        #1、使用MLP版本
        # fake_images = G(z)
        #==================================================
        #2、使用反卷积版本
        fake_images = build_deconv_generator(z)
        fake_images = fake_images.view(batch_size, -1)#展平
        #==================================================

        outputs = D(fake_images)

        # 生成器的目标是让判别器认为假图片是真图片
        g_loss_gan = criterion(outputs,real_labels)# 使用real_labels (0.9)
        # 计算批次内图像差异（标量）
        diff_score = batch_pairwise_difference_fast(fake_images)
        # 作为损失项（让生成器最大化这个差异）
        g_loss_diversity = -diff_score  # 因为我们要最小化损失
        g_loss = g_loss_gan + lambda_div * g_loss_diversity

        G_loss_list.append(g_loss.item())

        #对生成器、判别器的梯度清零
        #进行反向传播及运行生成器的优化器
        reset_grad()
        g_loss.backward()
        # torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
        #==================================================
        #1、使用MLP版本
        g_optimizer.step()
        #==================================================
        #2、使用反卷积版本
        build_deconv_generator_optimizer.step()
        #==================================================

        #打印训练信息
        if (i+1)%200 == 0:
            print('Epoch[{}/{}],step[{}/{}],d_loss:{:.4f},g_loss:{:.4f},D(x):{:.2f},D(G(z)):{:.2f}'
                  .format(epoch+1,num_epoch,i+1,total_step,d_loss.item(),g_loss.item(),
                          real_score.mean().item(),fake_score.mean().item()))

    #保存真图片
    if (epoch+1) == 1:
        images = images.reshape(images.size(0),1,28,28)
        save_image(denorm(images),os.path.join(sample_dir,'real_image.png'))

    #保存假图片
    if (epoch+1)%10 == 0:
        fake_images = fake_images.reshape(fake_images.size(0),1,28,28)
        save_image(denorm(fake_images),os.path.join(sample_dir,'fake_image-{}.png'.format(epoch+1)))


#保存模型
#==================================================
#1、使用MLP版本
# torch.save(G.state_dict(),'G.ckpt')
#==================================================
#2、使用反卷积版本
torch.save(build_deconv_generator.state_dict(),'G.ckpt')
#==================================================
torch.save(D.state_dict(),'D.ckpt')


#x_axis = np.linspace(0,5,len(D_loss_list),endpoint=True)
x_axis = np.linspace(0, num_epoch, len(D_loss_list), endpoint=True)  # 不是 0-5
plt.semilogy(x_axis,D_loss_list,label='D_loss')
plt.semilogy(x_axis,G_loss_list,label='G_loss')
plt.legend(loc='best')
plt.show()

#==================================05可视化结果=================================
from matplotlib.image import imread

reconsPath = './gan_samples_1/real_image.png'
Image = imread(reconsPath)
plt.imshow(Image)
plt.axis('off')
plt.show()

reconsPath = './gan_samples_1/fake_image-500.png'
Image = imread(reconsPath)
plt.imshow(Image)
plt.axis('off')
plt.show()



