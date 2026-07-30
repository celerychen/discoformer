import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

# ===================== 全局配置 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 默认超参数
DEFAULT_HIDDEN_DIM = 128
DEFAULT_NUM_LAYERS = 4
DEFAULT_NUM_HEADS = 8
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_SAMPLES = 2048
DEFAULT_LR = 1e-4
DEFAULT_ALPHA = 0.5
DEFAULT_K_MIN = 1
DEFAULT_K_MAX = 10


# ===================== 1. GMM 数据生成工具 =====================
def gmm_density_and_score(points, means, covs, weights):
    """
    计算对角协方差GMM在给定点的密度和分数（对数密度梯度）
    points: (..., d) 查询点
    means: (k, d) 分量均值
    covs: (k, d) 分量对角协方差（方差）
    weights: (k,) 分量权重，已归一化
    返回: density (...,), score (..., d)
    """
    d = points.shape[-1]
    k = means.shape[0]
    
    points_exp = points.unsqueeze(0)
    means_exp = means.view(k, *([1]*len(points.shape[:-1])), d)
    covs_exp = covs.view(k, *([1]*len(points.shape[:-1])), d)
    
    diff = points_exp - means_exp
    log_norm = -0.5 * torch.sum(diff**2 / covs_exp, dim=-1)
    log_det = -0.5 * torch.sum(torch.log(covs_exp), dim=-1)
    log_const = -0.5 * d * np.log(2 * np.pi)
    log_comp_density = log_const + log_det + log_norm
    
    log_weights = torch.log(weights.view(k, *([1]*len(points.shape[:-1]))))
    log_density = torch.logsumexp(log_weights + log_comp_density, dim=0)
    density = torch.exp(log_density)
    
    comp_density = torch.exp(log_comp_density)
    weighted_density = weights.view(k, *([1]*len(points.shape[:-1]))) * comp_density
    comp_score = -diff / covs_exp
    weighted_score = weighted_density.unsqueeze(-1) * comp_score
    score = torch.sum(weighted_score, dim=0) / density.unsqueeze(-1)
    
    return density, score


def _sample_from_gmm(n_samples, d, k, means, covs, weights):
    """从单个对角GMM采样，返回 (n_samples, d) numpy 数组"""
    component_idx = np.random.choice(k, size=n_samples, p=weights)
    samples = np.zeros((n_samples, d))
    for i in range(k):
        mask = component_idx == i
        count = mask.sum()
        if count > 0:
            samples[mask] = np.random.normal(means[i], np.sqrt(covs[i]), size=(count, d))
    return samples


def _random_gmm(k, d):
    """随机生成一个 k 分量对角 GMM 的参数"""
    means = np.random.uniform(-3, 3, size=(k, d))
    covs = np.random.uniform(0.1, 1.0, size=(k, d))
    weights = np.random.dirichlet(np.ones(k))
    return means, covs, weights


def generate_gmm_batch(batch_size, n_samples, d, k_min=1, k_max=10):
    """
    生成一个批次的GMM训练数据（对应论文 Algorithm 1）：
      - 每批次采样一次 k
      - 每个样本采样两个不同的 k 分量 GMM
      - X 从第一个 GMM 采样，Y 从第二个 GMM 采样
      - 真值密度/分数用第一个 GMM（X 的分布）在 Y 上计算
    返回: X (B, n, d), Y (B, n, d), true_dens (B, n), true_score (B, n, d)
    """
    X_all = []
    Y_all = []
    dens_all = []
    score_all = []

    # 论文 Algorithm 1: 每批次采样一次 k
    k = np.random.randint(k_min, k_max + 1)

    for _ in range(batch_size):
        # 采样两个不同的 GMM（相同 k，不同参数）
        means_X, covs_X, weights_X = _random_gmm(k, d)
        means_Y, covs_Y, weights_Y = _random_gmm(k, d)

        X = _sample_from_gmm(n_samples, d, k, means_X, covs_X, weights_X)
        Y = _sample_from_gmm(n_samples, d, k, means_Y, covs_Y, weights_Y)

        # 用 X 的分布参数计算 Y 处的真值密度和分数
        means_t = torch.tensor(means_X, dtype=torch.float32, device=device)
        covs_t = torch.tensor(covs_X, dtype=torch.float32, device=device)
        weights_t = torch.tensor(weights_X, dtype=torch.float32, device=device)
        Y_t = torch.tensor(Y, dtype=torch.float32, device=device)

        dens, score = gmm_density_and_score(Y_t, means_t, covs_t, weights_t)

        X_all.append(X)
        Y_all.append(Y)
        dens_all.append(dens.cpu().numpy())
        score_all.append(score.cpu().numpy())

    X = torch.tensor(np.array(X_all), dtype=torch.float32, device=device)
    Y = torch.tensor(np.array(Y_all), dtype=torch.float32, device=device)
    true_dens = torch.tensor(np.array(dens_all), dtype=torch.float32, device=device)
    true_score = torch.tensor(np.array(score_all), dtype=torch.float32, device=device)

    return X, Y, true_dens, true_score


# ===================== 2. DiScoFormer 模型定义 =====================
class AffineWhitening(nn.Module):
    """仿射白化层：保证仿射等变性，对应论文图2"""
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    
    def forward(self, X, Y):
        B, n, d = X.shape
        mean = X.mean(dim=1, keepdim=True)
        Xc = X - mean
        Yc = Y - mean
        
        cov = torch.bmm(Xc.transpose(1, 2), Xc) / n
        cov = cov + self.eps * torch.eye(d, device=device).unsqueeze(0)
        
        eigvals, eigvecs = torch.linalg.eigh(cov)
        inv_sqrt_eigvals = 1.0 / torch.sqrt(eigvals)
        A = torch.bmm(eigvecs * inv_sqrt_eigvals.unsqueeze(1), eigvecs.transpose(1, 2))
        
        X_white = torch.bmm(Xc, A)
        Y_white = torch.bmm(Yc, A)
        det_A = torch.det(A)
        
        return X_white, Y_white, A, det_A


class DiScoFormerCore(nn.Module):
    """Transformer核心网络：无位置编码，交叉注意力机制"""
    def __init__(self, d, hidden_dim=128, num_layers=4, num_heads=8):
        super().__init__()
        self.input_proj = nn.Linear(d, hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            activation='gelu',
            batch_first=True,
            norm_first=True,
            dropout=0.1
        )
        self.context_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )
        self.norm = nn.LayerNorm(hidden_dim)
        
        self.density_head = nn.Linear(hidden_dim, 1)
        self.score_head = nn.Linear(hidden_dim, d)
    
    def forward(self, X_white, Y_white):
        X_emb = self.input_proj(X_white)
        Y_emb = self.input_proj(Y_white)
        
        context = self.context_encoder(X_emb)
        attn_out, _ = self.cross_attn(query=Y_emb, key=context, value=context)
        features = self.norm(attn_out + Y_emb)
        
        # softplus 保证密度非负，避免 log(负数) 导致 NaN
        density_white = F.softplus(self.density_head(features)).squeeze(-1)
        score_white = self.score_head(features)
        
        return density_white, score_white


class DiScoFormer(nn.Module):
    """完整DiScoFormer模型：白化 + 核心网络 + 逆变换"""
    def __init__(self, d, hidden_dim=128, num_layers=4, num_heads=8):
        super().__init__()
        self.d = d
        self.whitening = AffineWhitening()
        self.core = DiScoFormerCore(d, hidden_dim, num_layers, num_heads)
    
    def forward(self, X, Y):
        X_white, Y_white, A, det_A = self.whitening(X, Y)
        dens_white, score_white = self.core(X_white, Y_white)
        density = dens_white * det_A.unsqueeze(-1)
        score = torch.bmm(score_white, A.transpose(1, 2))
        return density, score


# ===================== 3. 训练函数 =====================
def train_model(d=2, steps=20000, batch_size=DEFAULT_BATCH_SIZE, n_samples=DEFAULT_N_SAMPLES, lr=DEFAULT_LR, alpha=DEFAULT_ALPHA, save_path=None):
    """训练指定维度的DiScoFormer模型"""
    if save_path is None:
        save_path = f"discoformer_d{d}.pth"
    
    print(f"开始训练 d={d} 维 DiScoFormer，训练步数：{steps}")
    model = DiScoFormer(d, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_LAYERS, DEFAULT_NUM_HEADS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # 学习率预热 + 余弦退火：防止训练初期梯度爆炸
    warmup_steps = min(200, steps // 10)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps - warmup_steps)
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps]
    )
    
    loss_history = []
    pbar = tqdm(range(steps), desc=f"Training d={d}")

    for step in pbar:
        model.train()
        optimizer.zero_grad()

        X, Y, true_dens, true_score = generate_gmm_batch(
            batch_size, n_samples, d, DEFAULT_K_MIN, DEFAULT_K_MAX
        )

        pred_dens, pred_score = model(X, Y)

        # 使用 log-density MSE 提高数值稳定性：
        # GMM 密度值跨度可达数个数量级（小协方差 → 高峰值），
        # 直接 MSE 会导致梯度爆炸。log-MSE 将损失限制在合理范围。
        log_pred = torch.log(pred_dens + 1e-12)
        log_true = torch.log(true_dens + 1e-12)
        loss_dens = F.mse_loss(log_pred, log_true)
        loss_score = F.mse_loss(pred_score, true_score)
        loss = alpha * loss_dens + (1 - alpha) * loss_score

        # NaN/Inf 检测：跳过不稳定批次，防止梯度中毒
        if torch.isnan(loss) or torch.isinf(loss):
            loss_history.append(float('nan'))
            continue

        loss.backward()
        # 检查梯度是否包含 NaN/Inf
        has_bad_grad = False
        for p in model.parameters():
            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                has_bad_grad = True
                break
        if has_bad_grad:
            optimizer.zero_grad()
            loss_history.append(loss.item())
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()

        loss_history.append(loss.item())
        if step % 100 == 0:
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "dens_loss": f"{loss_dens.item():.4f}",
                "score_loss": f"{loss_score.item():.4f}"
            })
    
    torch.save(model.state_dict(), save_path)
    print(f"训练完成，模型已保存至: {save_path}")
    return model, loss_history


def load_model(d, model_path=None):
    """加载预训练模型"""
    if model_path is None:
        model_path = f"discoformer_d{d}.pth"
    model = DiScoFormer(d, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_LAYERS, DEFAULT_NUM_HEADS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"模型加载成功: {model_path}")
    return model


# ===================== 4. KDE 与 SD-KDE 工具 =====================
def silverman_bandwidth(samples):
    """计算逐维度的 Silverman 带宽 h (d,)"""
    n, d = samples.shape
    std = samples.std(dim=0)
    h = std * (n ** (-1.0 / (d + 4)))
    return h


def kde_density_with_bandwidth(samples, query, h):
    """指定带宽的高斯 KDE 密度估计"""
    n, d = samples.shape
    diff = query.unsqueeze(1) - samples.unsqueeze(0)
    norm_diff = diff / h.unsqueeze(0).unsqueeze(0)
    kernel = torch.exp(-0.5 * torch.sum(norm_diff**2, dim=-1))
    norm_const = torch.prod(h) * (2 * np.pi) ** (d / 2)
    density = kernel.mean(dim=1) / norm_const
    return density


def silverman_kde_score(samples, query):
    """Silverman带宽KDE的分数估计，对应论文公式(1)"""
    n, d = samples.shape
    std = samples.std(dim=0)
    h = std * (n ** (-1.0 / (d + 4)))
    
    diff = query.unsqueeze(1) - samples.unsqueeze(0)
    norm_diff = diff / h.unsqueeze(0).unsqueeze(0)
    kernel = torch.exp(-0.5 * torch.sum(norm_diff**2, dim=-1))
    
    kernel_sum = kernel.sum(dim=1, keepdim=True)
    weighted_samples = torch.bmm(
        kernel.unsqueeze(1),
        samples.unsqueeze(0).expand(len(query), -1, -1)
    ).squeeze(1)
    mean_point = weighted_samples / kernel_sum
    
    score = (mean_point - query) / (h**2)
    return score


def sd_kde_density(samples, score, query, h=None):
    """
    分数去偏 KDE (SD-KDE) 密度估计
    对应论文公式: X' = X + (h²/2) * ∇log f(X)
    """
    if h is None:
        h = silverman_bandwidth(samples)
    
    h_squared = h ** 2
    X_sharpened = samples + 0.5 * h_squared.unsqueeze(0) * score
    sd_density = kde_density_with_bandwidth(X_sharpened, query, h)
    return sd_density


def compare_density_methods(model, X, Y, true_dens):
    """对比五种密度估计方法的 MSE（对应论文 Section 4.3 的五种方法）"""
    model.eval()
    h = silverman_bandwidth(X)

    # 1. Silverman KDE
    kde_dens = kde_density_with_bandwidth(X, Y, h)
    kde_mse = torch.mean((kde_dens - true_dens)**2).item()

    # 2. Emp-SD-KDE（用 Silverman KDE 近似分数）
    emp_score = silverman_kde_score(X, X)
    emp_sd_dens = sd_kde_density(X, emp_score, Y, h)
    emp_sd_mse = torch.mean((emp_sd_dens - true_dens)**2).item()

    # 3. DiScoFormer 直接密度输出
    with torch.no_grad():
        pred_dens_Y, _ = model(X.unsqueeze(0), Y.unsqueeze(0))
        pred_dens_Y = pred_dens_Y.squeeze(0)
        # 在 X 上预测分数，用于 SD-KDE
        _, pred_score_X = model(X.unsqueeze(0), X.unsqueeze(0))
        pred_score_X = pred_score_X.squeeze(0)
    model_direct_mse = torch.mean((pred_dens_Y - true_dens)**2).item()

    # 4. DiScoFormer + SD-KDE（学习分数）
    model_sd_dens = sd_kde_density(X, pred_score_X, Y, h)
    model_sd_mse = torch.mean((model_sd_dens - true_dens)**2).item()

    # 5. DiScoFormer + SD-KDE（自动微分分数）
    X_ad = X.clone().detach().requires_grad_(True)
    pred_dens_ad, _ = model(X_ad.unsqueeze(0), X_ad.unsqueeze(0))
    pred_dens_ad = pred_dens_ad.squeeze(0)
    log_dens_ad = torch.log(pred_dens_ad + 1e-12)
    autograd_score = torch.autograd.grad(
        outputs=log_dens_ad,
        inputs=X_ad,
        grad_outputs=torch.ones_like(log_dens_ad),
        create_graph=False,
        retain_graph=False
    )[0]
    autograd_sd_dens = sd_kde_density(X, autograd_score.detach(), Y, h)
    autograd_sd_mse = torch.mean((autograd_sd_dens - true_dens)**2).item()

    results = {
        "Silverman KDE": kde_mse,
        "Emp-SD-KDE": emp_sd_mse,
        "DiScoFormer直接输出": model_direct_mse,
        "DiScoFormer+SD-KDE(学习分数)": model_sd_mse,
        "DiScoFormer+SD-KDE(自动微分分数)": autograd_sd_mse,
    }

    print("\n" + "=" * 60)
    print("密度估计 MSE 对比（越小越好）")
    print("-" * 60)
    for name, mse in results.items():
        print(f"  {name:30s} | MSE = {mse:.6f}")
    print("=" * 60 + "\n")

    return results


# ===================== 5. TTT 测试时训练 =====================
def ttt_finetune(model, X, steps=4, lr=1e-3):
    """
    测试时训练 (Test-Time Training) 自监督微调
    一致性损失: L_con = (1/n) * || S(X) - ∇_x log T(X) ||²

    注意：一致性损失需要二阶梯度（create_graph=True），
    PyTorch 的 flash/mem_efficient attention 后端不支持 double backward，
    因此在此函数内强制使用 math 后端。
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_ttt = X.clone().detach().to(device)

    # 强制使用 math attention 后端，支持二阶自动微分
    # PyTorch 的 flash/mem_efficient 后端不支持 double backward
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        _has_sdpa = True
    except (ImportError, AttributeError):
        _has_sdpa = False

    for step in range(steps):
        optimizer.zero_grad()
        X_ttt.requires_grad_(True)

        # 每次迭代创建新的 context manager（Python 3.13 兼容）
        if _has_sdpa:
            ctx = sdpa_kernel([SDPBackend.MATH])
        else:
            import contextlib
            ctx = contextlib.nullcontext()

        with ctx:
            pred_dens, pred_score = model(X_ttt.unsqueeze(0), X_ttt.unsqueeze(0))
            pred_dens = pred_dens.squeeze(0)
            pred_score = pred_score.squeeze(0)

            log_dens = torch.log(pred_dens + 1e-12)
            autograd_score = torch.autograd.grad(
                outputs=log_dens,
                inputs=X_ttt,
                grad_outputs=torch.ones_like(log_dens),
                create_graph=True,
                retain_graph=True
            )[0]

            loss_con = F.mse_loss(pred_score, autograd_score)

        loss_con.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        X_ttt = X_ttt.detach()

    model.eval()
    return model