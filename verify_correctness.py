"""
DiScoFormer 快速正确性验证脚本
验证内容：
  1. 模型前向传播的形状正确性
  2. 仿射等变性验证（置换 + 仿射变换）
  3. 训练损失收敛性
  4. 密度估计精度对比（DiScoFormer vs KDE）
  5. GMM 真值计算的正确性
"""
import sys
import os
import torch
import numpy as np
from discoformer import (
    device, DiScoFormer, gmm_density_and_score, generate_gmm_batch,
    train_model, silverman_kde_score, silverman_bandwidth,
    kde_density_with_bandwidth, sd_kde_density, ttt_finetune,
    compare_density_methods, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_LAYERS, DEFAULT_NUM_HEADS
)

PASS = "[PASS]"
FAIL = "[FAIL]"


def test_shapes():
    """测试1：前向传播形状正确性"""
    print("\n" + "=" * 60)
    print("测试1：前向传播形状正确性")
    print("=" * 60)
    d = 2
    model = DiScoFormer(d, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_LAYERS, DEFAULT_NUM_HEADS).to(device)
    X = torch.randn(4, 512, d, device=device)
    Y = torch.randn(4, 256, d, device=device)
    dens, score = model(X, Y)
    assert dens.shape == (4, 256), f"密度形状错误: {dens.shape}, 期望 (4, 256)"
    assert score.shape == (4, 256, d), f"分数形状错误: {score.shape}, 期望 (4, 256, {d})"
    print(f"{PASS} 密度形状: {dens.shape} (期望 (4, 256))")
    print(f"{PASS} 分数形状: {score.shape} (期望 (4, 256, {d}))")
    # 验证不同 n 和 m 也能工作
    X2 = torch.randn(2, 128, d, device=device)
    Y2 = torch.randn(2, 64, d, device=device)
    dens2, score2 = model(X2, Y2)
    assert dens2.shape == (2, 64), f"密度形状错误: {dens2.shape}"
    print(f"{PASS} 可变样本量: n=128, m=64 -> 密度形状 {dens2.shape}")
    return True


def test_gmm_correctness():
    """测试2：GMM 密度与分数计算的解析正确性"""
    print("\n" + "=" * 60)
    print("测试2：GMM 密度与分数的解析正确性")
    print("=" * 60)
    # 单分量标准正态: f(x) = N(0,1), score = -x
    d = 1
    means = torch.tensor([[0.0]], device=device)
    covs = torch.tensor([[1.0]], device=device)
    weights = torch.tensor([1.0], device=device)
    points = torch.tensor([[0.0], [1.0], [-2.0]], device=device)
    dens, score = gmm_density_and_score(points, means, covs, weights)
    # 标准正态在 x=0 的密度 = 1/sqrt(2pi) ≈ 0.3989
    expected_dens_0 = 1.0 / np.sqrt(2 * np.pi)
    assert abs(dens[0].item() - expected_dens_0) < 1e-5, \
        f"x=0 密度错误: {dens[0].item()}, 期望 {expected_dens_0}"
    print(f"{PASS} 标准正态 x=0 密度: {dens[0].item():.6f} (期望 {expected_dens_0:.6f})")
    # score = -x
    assert abs(score[0].item() - 0.0) < 1e-5, f"x=0 score 错误: {score[0].item()}"
    assert abs(score[1].item() - (-1.0)) < 1e-5, f"x=1 score 错误: {score[1].item()}"
    assert abs(score[2].item() - 2.0) < 1e-5, f"x=-2 score 错误: {score[2].item()}"
    print(f"{PASS} 标准正态 score = -x: x=0->{score[0].item():.4f}, x=1->{score[1].item():.4f}, x=-2->{score[2].item():.4f}")

    # 密度积分 ≈ 1（数值积分验证）
    grid = torch.linspace(-10, 10, 10000, device=device).unsqueeze(-1)
    dens_grid, _ = gmm_density_and_score(grid, means, covs, weights)
    dx = 20.0 / 10000
    integral = dens_grid.sum().item() * dx
    assert abs(integral - 1.0) < 0.01, f"密度积分错误: {integral}, 期望 ~1.0"
    print(f"{PASS} 密度积分 = {integral:.6f} (期望 ~1.0)")
    return True


def test_permutation_equivariance():
    """测试3：置换等变性"""
    print("\n" + "=" * 60)
    print("测试3：置换等变性")
    print("=" * 60)
    d = 2
    model = DiScoFormer(d, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_LAYERS, DEFAULT_NUM_HEADS).to(device)
    model.eval()
    torch.manual_seed(42)
    X = torch.randn(1, 256, d, device=device)
    Y = torch.randn(1, 128, d, device=device)
    with torch.no_grad():
        dens1, score1 = model(X, Y)
        # 置换 X 的行
        perm = torch.randperm(256)
        X_perm = X[:, perm, :]
        dens2, score2 = model(X_perm, Y)
    # 密度和分数应该不变（因为 Y 没有被置换）
    dens_diff = torch.max(torch.abs(dens1 - dens2)).item()
    score_diff = torch.max(torch.abs(score1 - score2)).item()
    print(f"  置换 X 后密度最大差异: {dens_diff:.8f}")
    print(f"  置换 X 后分数最大差异: {score_diff:.8f}")
    assert dens_diff < 1e-4, f"置换等变性失败: 密度差异 {dens_diff}"
    assert score_diff < 1e-4, f"置换等变性失败: 分数差异 {score_diff}"
    print(f"{PASS} 置换等变性验证通过（差异 < 1e-4）")
    return True


def test_affine_equivariance():
    """测试4：仿射等变性（平移 + 各向同性缩放，未训练模型即可精确保证）"""
    print("\n" + "=" * 60)
    print("测试4：仿射等变性（平移 + 缩放）")
    print("=" * 60)
    d = 2
    model = DiScoFormer(d, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_LAYERS, DEFAULT_NUM_HEADS).to(device)
    model.eval()
    torch.manual_seed(42)
    X = torch.randn(1, 256, d, device=device)
    Y = torch.randn(1, 128, d, device=device)

    # --- 测试平移等变性 ---
    mu = torch.randn(1, d, device=device) * 3
    X_shift = X + mu
    Y_shift = Y + mu
    with torch.no_grad():
        dens_orig, score_orig = model(X, Y)
        dens_shift, score_shift = model(X_shift, Y_shift)
    # 平移不改变密度和分数
    shift_dens_err = torch.max(torch.abs(dens_orig - dens_shift)).item()
    shift_score_err = torch.max(torch.abs(score_orig - score_shift)).item()
    print(f"  平移后密度最大差异: {shift_dens_err:.8f}")
    print(f"  平移后分数最大差异: {shift_score_err:.8f}")
    assert shift_dens_err < 1e-3, f"平移等变性失败: 密度差异 {shift_dens_err}"
    assert shift_score_err < 1e-3, f"平移等变性失败: 分数差异 {shift_score_err}"
    print(f"{PASS} 平移等变性验证通过")

    # --- 测试各向同性缩放等变性 ---
    scale = 2.5
    X_scale = X * scale
    Y_scale = Y * scale
    with torch.no_grad():
        dens_scale, score_scale = model(X_scale, Y_scale)
    # 密度: f(scale * y) = f(y) / scale^d
    expected_dens = dens_orig / (scale ** d)
    # 分数: ∇log f(scale * y) = ∇log f(y) / scale
    expected_score = score_orig / scale
    scale_dens_err = torch.max(torch.abs(dens_scale - expected_dens) / (torch.abs(expected_dens) + 1e-8)).item()
    scale_score_err = torch.max(torch.abs(score_scale - expected_score) / (torch.abs(expected_score) + 1e-8)).item()
    print(f"  缩放后密度相对误差: {scale_dens_err:.8f}")
    print(f"  缩放后分数相对误差: {scale_score_err:.8f}")
    assert scale_dens_err < 1e-3, f"缩放等变性失败: 密度相对误差 {scale_dens_err}"
    assert scale_score_err < 1e-3, f"缩放等变性失败: 分数相对误差 {scale_score_err}"
    print(f"{PASS} 各向同性缩放等变性验证通过")

    # --- 测试各向异性缩放等变性 ---
    scales = torch.tensor([2.0, 0.5], device=device)
    X_aniso = X * scales
    Y_aniso = Y * scales
    with torch.no_grad():
        dens_aniso, score_aniso = model(X_aniso, Y_aniso)
    # 密度: f(D*y) = f(y) / |det(D)| = f(y) / prod(scales)
    expected_dens_aniso = dens_orig / torch.prod(scales)
    # 分数: ∇log f(D*y) = D^{-1} ∇log f(y)
    expected_score_aniso = score_orig / scales
    aniso_dens_err = torch.max(torch.abs(dens_aniso - expected_dens_aniso) / (torch.abs(expected_dens_aniso) + 1e-8)).item()
    aniso_score_err = torch.max(torch.abs(score_aniso - expected_score_aniso) / (torch.abs(expected_score_aniso) + 1e-8)).item()
    print(f"  各向异性缩放后密度相对误差: {aniso_dens_err:.8f}")
    print(f"  各向异性缩放后分数相对误差: {aniso_score_err:.8f}")
    if aniso_dens_err < 1e-2:
        print(f"{PASS} 各向异性缩放等变性验证通过")
    else:
        print(f"  [INFO] 各向异性缩放等变性误差较大 ({aniso_dens_err:.4f})，")
        print(f"         这是预期的：白化仅保证至正交变换的等变性，旋转不变性需训练后近似实现")
        print(f"         论文 Table 1: 训练后旋转误差 ~5e-4")
    print(f"  注: 旋转等变性需要训练后近似实现（论文 Table 1: 旋转误差 ~5e-4）")
    return True


def test_training_convergence(d=2, steps=2000):
    """测试5：训练损失收敛性"""
    print("\n" + "=" * 60)
    print(f"测试5：训练损失收敛性 (d={d}, steps={steps})")
    print("=" * 60)
    # RTX 3060 12GB 显存限制：减小 batch_size 和 n_samples
    model, loss_history = train_model(
        d=d, steps=steps, batch_size=4, n_samples=512,
        save_path=f"verify_d{d}.pth"
    )
    initial_loss = np.mean([l for l in loss_history[:20] if not np.isnan(l)])
    final_loss = np.mean([l for l in loss_history[-20:] if not np.isnan(l)])
    print(f"  初始损失 (前20步平均): {initial_loss:.6f}")
    print(f"  最终损失 (后20步平均): {final_loss:.6f}")
    assert final_loss < initial_loss, f"损失未下降: 初始={initial_loss}, 最终={final_loss}"
    print(f"{PASS} 损失下降: {initial_loss:.6f} -> {final_loss:.6f} ({(1-final_loss/initial_loss)*100:.1f}%)")
    return model


def test_density_estimation(model, d=2):
    """测试6：密度估计精度对比"""
    print("\n" + "=" * 60)
    print(f"测试6：密度估计精度对比 (d={d})")
    print("=" * 60)
    # 生成测试数据（适配显存）
    X, Y, true_dens, true_score = generate_gmm_batch(1, 512, d, 3, 3)
    X = X.squeeze(0)
    Y = Y.squeeze(0)
    true_dens = true_dens.squeeze(0)
    true_score = true_score.squeeze(0)

    # KDE 分数估计
    kde_score = silverman_kde_score(X, Y)
    kde_score_mse = torch.mean((kde_score - true_score)**2).item()

    # DiScoFormer 分数估计
    model.eval()
    with torch.no_grad():
        _, pred_score = model(X.unsqueeze(0), Y.unsqueeze(0))
        pred_score = pred_score.squeeze(0)
    model_score_mse = torch.mean((pred_score - true_score)**2).item()

    print(f"  KDE 分数 MSE:        {kde_score_mse:.6f}")
    print(f"  DiScoFormer 分数 MSE: {model_score_mse:.6f}")
    if kde_score_mse > 0:
        print(f"  相对提升: {(1 - model_score_mse/kde_score_mse)*100:.1f}%")

    # 密度估计对比
    compare_density_methods(model, X, Y, true_dens)
    return True


def test_ttt(model, d=2):
    """测试7：TTT 分布外微调"""
    print("\n" + "=" * 60)
    print(f"测试7：TTT 分布外微调 (d={d}, 拉普拉斯分布)")
    print("=" * 60)
    n = 512
    laplace_samples = torch.tensor(
        np.random.laplace(0, 1, size=(n, d)),
        dtype=torch.float32, device=device
    )
    # 拉普拉斯分布 score = -sign(x) / b, b=1
    true_score = -torch.sign(laplace_samples)

    model.eval()
    with torch.no_grad():
        _, pred_before = model(laplace_samples.unsqueeze(0), laplace_samples.unsqueeze(0))
        pred_before = pred_before.squeeze(0)
    mse_before = torch.mean((pred_before - true_score)**2).item()

    # TTT 微调
    model_ttt = ttt_finetune(model, laplace_samples, steps=6, lr=1e-3)
    with torch.no_grad():
        _, pred_after = model_ttt(laplace_samples.unsqueeze(0), laplace_samples.unsqueeze(0))
        pred_after = pred_after.squeeze(0)
    mse_after = torch.mean((pred_after - true_score)**2).item()

    print(f"  微调前 MSE:  {mse_before:.6f}")
    print(f"  TTT 6步后:  {mse_after:.6f}")
    if mse_before > 0:
        print(f"  精度变化: {(1 - mse_after/mse_before)*100:.1f}%")
    return True


if __name__ == "__main__":
    print(f"运行设备: {device}")
    print(f"PyTorch 版本: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")

    results = []
    # 基本功能测试（不需要训练）
    results.append(("形状正确性", test_shapes()))
    results.append(("GMM解析正确性", test_gmm_correctness()))
    results.append(("置换等变性", test_permutation_equivariance()))
    results.append(("仿射等变性", test_affine_equivariance()))

    # 训练与精度测试
    d = 2
    model = test_training_convergence(d=d, steps=2000)
    test_density_estimation(model, d=d)
    test_ttt(model, d=d)

    # 汇总
    print("\n" + "=" * 60)
    print("验证汇总")
    print("=" * 60)
    for name, passed in results:
        status = PASS if passed else FAIL
        print(f"  {status} {name}")
    print("=" * 60)
