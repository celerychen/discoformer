# DiScoFormer

**Plug-In Density and Score Estimation with Transformers**

论文复现项目：[DiScoFormer: Plug-In Density and Score Estimation with Transformers (arXiv:2511.05924v2)](https://arxiv.org/abs/2511.05924)

DiScoFormer 是一个置换等变且仿射等变的 Transformer，从 i.i.d. 样本同时估计概率密度 $f$ 和分数函数 $\nabla \log f$。训练一次后，可对任意输入分布进行推理，无需重新训练。

---

## 目录

- [核心特性](#核心特性)
- [项目结构](#项目结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [模型架构](#模型架构)
- [API 参考](#api-参考)
- [验证结果](#验证结果)
- [与论文的差异](#与论文的差异)
- [故障排查](#故障排查)

---

## 核心特性

- **同时估计密度与分数**：一个模型两个输出头，共享 Transformer 编码器
- **仿射等变性**：白化层保证模型对平移、旋转、缩放等仿射变换具有等变性（结构保证，无需训练）
- **置换等变性**：Transformer 注意力机制天然满足样本排列不变性
- **SD-KDE（Score-Debiased KDE）**：利用学习到的分数函数锐化 KDE 样本，将密度估计偏差从 $O(h^2)$ 降至 $O(h^4)$
- **TTT（Test-Time Training）**：推理时通过自监督一致性损失微调模型，提升分布外性能
- **五种密度估计方法**：KDE、Emp-SD-KDE、SD-KDE（学习分数）、SD-KDE（autograd 分数）、直接 Transformer 输出

---

## 项目结构

```
KDETransformer/
├── discoformer.py                          # 主模型代码（模型定义、训练、KDE/SD-KDE、TTT）
├── test_discoformer.py                     # 端到端测试（2D 可视化、密度对比、高维测试、TTT）
├── verify_correctness.py                   # 正确性验证（7 项测试）
├── discoformer.md                          # 算法总结文档
├── REVIEW_REPORT.md                        # 代码审阅报告（含 bug 修复记录和验证结果）
├── score_comparison_2d.png                 # 2D 分数场可视化对比图
├── discoformer_d2.pth                      # 预训练模型（d=2）
├── discoformer_d5.pth                      # 预训练模型（d=5）
└── DiScoFormer-Plug-In Density and Score Estimation with Transformers.pdf
```

---

## 环境要求

### 依赖项

| 包 | 版本 | 说明 |
|----|------|------|
| Python | >= 3.10 | 推荐 3.13 |
| PyTorch | >= 2.0 | 需 CUDA 支持 |
| NumPy | >= 1.24 | |
| tqdm | >= 4.65 | 训练进度条 |
| matplotlib | >= 3.7 | 可视化（仅测试脚本需要） |

### 硬件

- **GPU**：NVIDIA GPU（推荐 >= 12GB 显存）
- **已验证环境**：RTX 3060 12GB, PyTorch 2.11.0+cu128, Python 3.13.12

### 安装

```bash
# 使用 conda
conda install pytorch pytorch-cuda numpy tqdm matplotlib -c pytorch -c nvidia

# 或使用 pip
pip install torch numpy tqdm matplotlib
```

### 低显存适配

RTX 3060 (12GB) 上需减小训练参数：

```python
# 论文原始参数（需 >= 48GB 显存）
train_model(d=2, batch_size=32, n_samples=2048, steps=20000)

# RTX 3060 适配参数
train_model(d=2, batch_size=4, n_samples=512, steps=2000)
```

---

## 快速开始

### 1. 训练模型

```python
from discoformer import train_model

# 训练 2 维模型
model, loss_history = train_model(
    d=2,
    steps=2000,
    batch_size=4,       # 低显存用 4，高显存用 32
    n_samples=512,      # 低显存用 512，高显存用 2048
    save_path="discoformer_d2.pth"
)
```

### 2. 估计密度和分数

```python
import torch
from discoformer import load_model, generate_gmm_batch

# 加载预训练模型
model = load_model(d=2)

# 生成测试数据（X 为上下文，Y 为查询点）
X, Y, true_dens, true_score = generate_gmm_batch(1, 512, d=2, k_min=3, k_max=3)

# 前向推理
with torch.no_grad():
    pred_dens, pred_score = model(X, Y)

print(f"密度: {pred_dens.shape}")    # (1, 512)
print(f"分数: {pred_score.shape}")   # (1, 512, 2)
```

### 3. 对比五种密度估计方法

```python
from discoformer import load_model, generate_gmm_batch, compare_density_methods

model = load_model(d=2)
X, Y, true_dens, _ = generate_gmm_batch(1, 512, d=2, k_min=3, k_max=3)

results = compare_density_methods(model, X, Y, true_dens)
# 输出: KDE, Emp-SD-KDE, SD-KDE(学习分数), SD-KDE(autograd分数), DiScoFormer 直接输出
# 每种方法的 MSE 对比
```

### 4. TTT 分布外微调

```python
import numpy as np
from discoformer import load_model, ttt_finetune

model = load_model(d=2)

# 生成分布外数据（拉普拉斯分布）
ood_samples = torch.tensor(
    np.random.laplace(0, 1, size=(512, 2)),
    dtype=torch.float32
)

# 6 步 TTT 微调
model_ttt = ttt_finetune(model, ood_samples, steps=6, lr=1e-3)
```

### 5. 运行验证

```bash
# 正确性验证（7 项测试）
python verify_correctness.py

# 端到端测试（4 项测试 + 可视化）
python test_discoformer.py
```

---

## 模型架构

```
输入: X (B, n, d), Y (B, m, d)
         │
         ▼
  ┌──────────────────┐
  │  AffineWhitening  │  ← 均值中心化 → 协方差 → eigh → 逆平方根 → 白化
  │  (对 X 和 Y)      │     保证仿射等变性 (Proposition 3.1)
  └──────┬───────────┘
         │  X_white (B, n, d), Y_white (B, m, d)
         ▼
  ┌──────────────────┐
  │  DiScoFormerCore  │  ← 4 层 Transformer 编码器 (128 维, 8 头)
  │  交叉注意力:       │     X → Key/Value, Y → Query
  │  无位置编码         │     GELU, 预归一化
  └──────┬───────────┘
         │  features (B, m, hidden_dim)
    ┌────┴────┐
    ▼         ▼
 密度头      分数头
 (softplus)  (linear)
    │         │
    ▼         ▼
 dens_white  score_white
    │         │
    ▼         ▼
 逆变换      逆变换
 ×|det A|    × A^T
    │         │
    ▼         ▼
 dens (B,m)  score (B,m,d)
```

### 关键设计

| 组件 | 说明 |
|------|------|
| 白化层 | 使用 `torch.linalg.eigh` 计算协方差矩阵的逆平方根，保证仿射等变性 |
| 交叉注意力 | X 作 Key/Value（上下文），Y 作 Query（查询点），实现"用 X 估计 Y 处的密度" |
| 密度头 | `softplus` 激活保证非负，逆变换乘以 $|\det A|$ |
| 分数头 | 线性投影，逆变换乘以 $A^\top$ |
| 训练损失 | $\alpha \cdot \text{MSE}(\log \hat{f}, \log f) + (1-\alpha) \cdot \text{MSE}(\hat{s}, s)$ |
| SD-KDE | $X' = X + \frac{h^2}{2} \nabla \log f(X)$，锐化后的样本用于 KDE |
| TTT | 一致性损失 $\frac{1}{n}\sum \|S(X) - \nabla_x \log T(X)\|^2$，自监督微调 |

---

## API 参考

### 数据生成

```python
generate_gmm_batch(batch_size, n_samples, d, k_min=1, k_max=10)
```
生成对角高斯混合模型训练批次。每批次采样一次 $k$，X 和 Y 来自**不同的 GMM**（相同 $k$，不同参数）。

**返回**: `(X, Y, true_dens, true_score)` — 形状分别为 `(B,n,d)`, `(B,m,d)`, `(B,m)`, `(B,m,d)`

### 模型

```python
DiScoFormer(d, hidden_dim=128, num_layers=4, num_heads=8)
```
- `forward(X, Y)` → `(pred_dens, pred_score)`，形状 `(B,m)`, `(B,m,d)`

### 训练

```python
train_model(d=2, steps=20000, batch_size=32, n_samples=2048,
            lr=1e-4, alpha=0.5, save_path=None)
```
返回 `(model, loss_history)`。内含 LR 预热（200 步）、余弦退火、梯度裁剪（0.5）、NaN 批次跳过。

### KDE 工具

| 函数 | 说明 |
|------|------|
| `silverman_bandwidth(samples)` | 逐维度 Silverman 带宽 $h_\ell = \sigma_\ell n^{-1/(d+4)}$ |
| `silverman_kde_score(samples, query)` | Silverman KDE 分数估计 |
| `sd_kde_density(samples, score, query, h=None)` | Score-Debiased KDE 密度估计 |
| `compare_density_methods(model, X, Y, true_dens)` | 五种方法对比 |

### TTT

```python
ttt_finetune(model, X, steps=4, lr=1e-3)
```
测试时训练。强制使用 math attention 后端以支持二阶自动微分。返回微调后的模型。

### 模型加载

```python
load_model(d, model_path=None)
```
加载预训练模型。默认路径为 `discoformer_d{d}.pth`。

---

## 验证结果

### verify_correctness.py — 7/7 通过

| 测试 | 结果 | 关键指标 |
|------|------|----------|
| 形状正确性 | ✅ | 密度 `(B,m)`, 分数 `(B,m,d)` |
| GMM 解析正确性 | ✅ | 标准正态密度=0.3989, 积分≈1.0 |
| 置换等变性 | ✅ | 最大差异 < 1e-6 |
| 仿射等变性 | ✅ | 平移/缩放误差 < 1e-3 |
| 训练收敛性 | ✅ | 损失下降 81.4% (38.4→7.1) |
| 密度估计精度 | ✅ | SD-KDE 0.000052 < KDE 0.000065 |
| TTT 分布外微调 | ✅ | 拉普拉斯分布 MSE 改善 31.4% |

### test_discoformer.py — 4/4 完成

| 测试 | 结果 | 关键指标 |
|------|------|----------|
| 2D 分数场可视化 | ✅ | DiScoFormer 比 KDE 精度提升 15.5% |
| 五种密度方法对比 | ✅ | SD-KDE(学习分数) 0.000062 < KDE 0.000080 |
| 高维(d=5)定量测试 | ✅ | n=512 时 DiScoFormer 4.29 < KDE 4.88 |
| TTT 分布外微调 | ✅ | 拉普拉斯分布 MSE 改善 23.4% |

### 论文核心结论复现

1. **SD-KDE 优于 vanilla KDE** — DiScoFormer 学习的分数函数有效降低了 KDE 的偏差
2. **TTT 提升分布外性能** — 仅 6 步自监督微调即可显著改善
3. **等变性是结构保证** — 未训练的模型即满足置换和仿射等变性
4. **高维可扩展性** — d=5 维度下 DiScoFormer 仍优于 KDE

---

## 与论文的差异

### 非功能性差异

| 方面 | 论文 | 代码 | 说明 |
|------|------|------|------|
| 协方差归一化 | $S = X_c^\top X_c$ | $\Sigma = X_c^\top X_c / n$ | 仅尺度约定不同 |
| 协方差范围 | $[0, 1]$ | $[0.1, 1.0]$ | 避免零方差数值问题 |
| 训练规模 | batch=32, n=2048, 20K 步 | batch=4, n=512, 2K 步 | RTX 3060 显存限制 |

### 功能性改进

| 改进 | 原因 |
|------|------|
| 密度头添加 `softplus` | 论文用纯线性层，训练中可能输出负密度导致 `log(负数)=NaN` |
| 训练改用 log-density MSE | GMM 密度值跨度数个数量级，直接 MSE 梯度爆炸 |
| NaN/Inf 批次跳过 | 防止不稳定批次梯度中毒 |
| LR 预热 + 余弦退火 | 训练初期梯度方差大，预热稳定起步 |
| 梯度裁剪 0.5（论文未指定） | 防止梯度爆炸 |
| TTT 强制 math attention | PyTorch flash/mem_efficient 后端不支持 double backward |

---

## 故障排查

### CUDA OOM

```
torch.OutOfMemoryError: CUDA out of memory
```

减小 `batch_size` 和 `n_samples`：
```python
train_model(d=2, batch_size=2, n_samples=256, steps=1000)
```

### 训练 loss 变为 NaN

代码已内置 NaN 检测和批次跳过。如果仍然出现：
1. 确认密度头使用了 `softplus` 激活
2. 确认训练损失使用 log-density MSE（而非直接密度 MSE）
3. 降低学习率（如 `lr=5e-5`）

### TTT 报错 "double backward"

TTT 需要二阶梯度。确保 `ttt_finetune` 中使用了 `sdpa_kernel([SDPBackend.MATH])` 强制 math 后端：
```python
from torch.nn.attention import sdpa_kernel, SDPBackend
with sdpa_kernel([SDPBackend.MATH]):
    pred_dens, pred_score = model(X_ttt.unsqueeze(0), X_ttt.unsqueeze(0))
```

### eigh 分解失败

白化层中 `torch.linalg.eigh` 在协方差矩阵接近奇异时可能失败。代码中协方差范围设为 $[0.1, 1.0]$ 以避免此问题。如仍出现，可增大协方差下界。

---

## 引用

```bibtex
@article{discoformer2025,
  title={DiScoFormer: Plug-In Density and Score Estimation with Transformers},
  author={Anonymous},
  journal={arXiv preprint arXiv:2511.05924},
  year={2025}
}
```

## 许可

本项目代码仅用于学术研究复现目的。
