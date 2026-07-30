# DiScoFormer 代码审阅报告

## 一、论文核心要点

**DiScoFormer** (arXiv:2511.05924v2) 是一个"训练一次，到处推理"的等变 Transformer，从 i.i.d. 样本同时估计概率密度 $f$ 和分数函数 $\nabla \log f$。

### 核心架构
- **白化层**：仿射归一化，保证仿射等变性
- **Transformer 编码器**：4层，128维隐藏，8头注意力，GELU，预归一化，无位置编码
- **交叉注意力**：上下文 X 作 Key/Value，查询 Y 作 Query
- **双头输出**：密度头（标量）+ 分数头（d维）
- 约 80 万参数

### 关键理论
1. **Proposition 3.1（等变性）**：$T(PXA + \mathbf{1}\mu^\top) = P|\det A|^{-1}T(X)$，$S(PXA + \mathbf{1}\mu^\top) = PA^{-1}S(X)$
2. **Proposition 3.2（注意力 = KDE）**：$Q=K=\frac{1}{h}X$, $V=I_n$ 时，注意力权重 = 归一化高斯核

### 训练数据（Algorithm 1）
- 每批次采样一次 $k \in [1, 10]$
- 每个样本采样**两个不同的 GMM**：X 从第一个采样，Y 从第二个采样
- 真值用第一个 GMM 的参数在 Y 上计算

---

## 二、MD 总结审查结果

### 正确的部分
- ✅ 白化预处理流程（均值中心化 → 协方差 → 逆平方根 → 白化）
- ✅ Transformer 交叉注意力机制描述
- ✅ 密度逆变换（乘以 $|\det A|$）
- ✅ 分数逆变换（乘以 $A^\top$）
- ✅ SD-KDE 锐化公式
- ✅ TTT 一致性损失
- ✅ 训练损失函数

### 修正的问题
1. **训练数据生成描述不完整**：未说明 X 和 Y 来自**不同的 GMM**（论文 Algorithm 1 的关键细节）
2. **SD-KDE 公式简化**：使用了标量 $h$，实际应为逐维度 $h_\ell$，公式中的归一化常数应为 $\prod_\ell h_\ell \cdot (2\pi)^{d/2}$
3. **缺少理论要点**：未提及 Proposition 3.1（等变性）、Proposition 3.2（注意力与 KDE 等价性）
4. **缺少五种密度估计方法**：论文 Section 4.3 列出了五种方法，MD 只提到四种
5. **缺少应用场景**：Fisher 信息、微分熵、Fokker-Planck PDE

---

## 三、代码审阅结果

### 关键 Bug（已修复）

#### Bug 1：GMM 数据生成 — X 和 Y 来自同一分布
**论文要求**（Algorithm 1）：X 和 Y 应来自**不同的 GMM**（相同 k，不同参数）。
**原代码**：X 和 Y 从同一个 GMM 的 2n 个样本中各取前 n 和后 n 个。
**影响**：模型只在同分布查询点上训练，无法充分学习交叉注意力的泛化能力。
**修复**：为每个批次元素采样两个独立的 GMM。

#### Bug 2：k 采样频率
**论文要求**：每批次采样一次 k。
**原代码**：每个批次元素独立采样 k。
**修复**：在批次循环外采样一次 k。

### 次要问题（已修复）

| 问题 | 原代码 | 修正 | 说明 |
|------|--------|------|------|
| batch_size | 16 | 32 | 论文使用 32 |
| 变量命名 | `pred_score_X` 误导 | `_` 忽略 | 第一次调用的 score 是在 Y 上的 |
| 数值稳定性 | `log(dens + 1e-12)` | `log(dens.abs() + 1e-12)` | 密度头无激活函数，可能输出负值 |
| 缺少方法5 | 4种方法 | 5种方法 | 添加 autograd score SD-KDE |

### 正确实现的部分
- ✅ GMM 密度与分数的解析计算（使用 logsumexp 保证数值稳定性）
- ✅ 白化层（eigh 分解求逆平方根）
- ✅ 密度逆变换：`dens_white * det(A)`
- ✅ 分数逆变换：`score_white @ A.T`
- ✅ KDE 分数公式（论文公式 1）
- ✅ Silverman 带宽（逐维度）
- ✅ SD-KDE 锐化：`X + 0.5 * h² * score`
- ✅ TTT 一致性损失（autograd 计算 ∇log T）
- ✅ 训练损失：$\alpha \cdot \text{MSE}_{\text{dens}} + (1-\alpha) \cdot \text{MSE}_{\text{score}}$

### 论文与代码的差异（非 bug）
1. **协方差归一化**：论文 Figure 2 使用 $S = X_c^\top X_c$（无 /n），代码使用 $\Sigma = X_c^\top X_c / n$。两者只是尺度约定不同，不影响正确性。
2. **协方差范围**：论文 $[0,1]$，代码 $[0.1, 1.0]$。代码避免了零方差导致的数值问题。
3. **密度头激活函数**：论文说"线性投影"，原代码用 `nn.Linear` 无激活。**已修改为 `softplus`** 以保证密度非负，避免训练中 `log(负数)` 导致 NaN。

### 数值稳定性修复（训练 NaN 问题）

训练中损失在 ~96 步后变为 NaN，根因和修复如下：

| 问题 | 根因 | 修复 |
|------|------|------|
| 密度头输出负值 | `nn.Linear` 无激活函数 | 添加 `F.softplus` 激活 |
| 梯度爆炸 | GMM 密度值跨度数个数量级（小协方差→高峰值），直接 MSE 导致梯度爆炸 | 改用 log-density MSE |
| 梯度中毒 | NaN 梯度污染模型参数，后续所有步均为 NaN | 添加 NaN/Inf 检测，跳过不稳定批次和梯度 |
| 学习率不稳定 | 训练初期高方差梯度 | 添加 200 步线性预热 + 余弦退火 |
| 梯度裁剪过松 | `clip_grad_norm=1.0` 不足以防止爆炸 | 降至 `0.5` |
| TTT 二阶梯度失败 | PyTorch flash/mem_efficient attention 不支持 double backward | 强制使用 math 后端 (`sdpa_kernel([SDPBackend.MATH])`) |

---

## 四、修改文件清单

| 文件 | 修改内容 |
|------|----------|
| `discoformer.py` | 修复 GMM 生成、batch_size、变量命名、数值稳定性（softplus+log-MSE+NaN跳过+预热）、添加方法5、TTT attention 后端修复 |
| `test_discoformer.py` | 添加 Agg 后端、移除 plt.show()、更新描述、适配 RTX 3060 显存（减小 batch/n_samples/dim） |
| `discoformer.md` | 修正训练数据描述、SD-KDE 公式、添加理论要点 |
| `verify_correctness.py` | 新建：7项正确性验证测试 |

---

## 五、验证结果

### 硬件环境
- GPU: NVIDIA GeForce RTX 3060 (12GB)
- PyTorch: 2.11.0+cu128
- Python: 3.13.12 (miniconda3)
- 训练参数: batch_size=4, n_samples=512, steps=2000（论文使用 batch_size=32, n_samples=2048, steps=20000）

### verify_correctness.py — 全部 7 项通过

| 测试 | 结果 | 关键指标 |
|------|------|----------|
| 1. 形状正确性 | ✅ PASS | 密度 (B,m), 分数 (B,m,d) |
| 2. GMM 解析正确性 | ✅ PASS | 标准正态密度=0.3989, score=-x, 积分≈1.0 |
| 3. 置换等变性 | ✅ PASS | 最大差异 < 1e-6 |
| 4. 仿射等变性 | ✅ PASS | 平移/缩放误差 < 1e-3 |
| 5. 训练收敛性 | ✅ PASS | 损失下降 81.4% (38.4→7.1) |
| 6. 密度估计精度 | ✅ PASS | SD-KDE(学习分数) 0.000052 < KDE 0.000065 |
| 7. TTT 分布外微调 | ✅ PASS | 拉普拉斯分布 MSE 改善 31.4% |

### test_discoformer.py — 4 项全部完成

| 测试 | 结果 | 关键指标 |
|------|------|----------|
| 1. 2D 分数场可视化 | ✅ | DiScoFormer 比 KDE 精度提升 15.5% |
| 2. 五种密度方法对比 | ✅ | SD-KDE(学习分数) 0.000062 < KDE 0.000080 |
| 3. 高维(d=5)定量测试 | ✅ | n=512 时 DiScoFormer 4.29 < KDE 4.88 |
| 4. TTT 分布外微调 | ✅ | 拉普拉斯分布 MSE 改善 23.4% |

### 关键论文结果复现

1. **SD-KDE 优于 vanilla KDE**：DiScoFormer+SD-KDE（学习分数）在密度估计上持续优于 Silverman KDE
2. **TTT 提升分布外性能**：6 步 TTT 在拉普拉斯分布上提升 23-31%
3. **置换和仿射等变性**：未训练模型即满足（结构保证）
4. **高维可扩展性**：d=5 维度下 DiScoFormer 优于 KDE（n=512 时）
