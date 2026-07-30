import matplotlib
matplotlib.use('Agg')  # 无头模式
import torch
import numpy as np
import matplotlib.pyplot as plt
from discoformer import (
    device, generate_gmm_batch, train_model, load_model,
    silverman_kde_score, compare_density_methods, ttt_finetune
)

# RTX 3060 12GB 显存限制：使用减小的批次和样本量
SMALL_BATCH = 4
SMALL_N = 512
SMALL_STEPS = 3000


def test_2d_score_visualization():
    """测试1：2D分数场可视化对比 DiScoFormer vs KDE"""
    print("=" * 60)
    print("测试1：2D 分数场可视化对比")
    print("=" * 60)
    
    d = 2
    # 加载或训练模型
    try:
        model = load_model(d)
    except:
        print("未找到预训练模型，开始训练2D模型...")
        model, _ = train_model(d=d, steps=20000)
    
    model.eval()
    
    # 生成测试数据
    X, Y, true_dens, true_score = generate_gmm_batch(1, SMALL_N, d, 3, 3)
    X = X.squeeze(0)
    Y = Y.squeeze(0)
    true_score = true_score.squeeze(0)
    
    # 模型预测
    with torch.no_grad():
        _, pred_score = model(X.unsqueeze(0), Y.unsqueeze(0))
        pred_score = pred_score.squeeze(0)
    
    # KDE预测
    kde_score = silverman_kde_score(X, Y)
    
    # 计算MSE
    model_mse = torch.mean((pred_score - true_score)**2).item()
    kde_mse = torch.mean((kde_score - true_score)**2).item()
    print(f"DiScoFormer 分数MSE: {model_mse:.6f}")
    print(f"Silverman KDE 分数MSE: {kde_mse:.6f}")
    print(f"相对精度提升: {(1 - model_mse/kde_mse)*100:.2f}%\n")
    
    # 绘制网格分数场
    x = np.linspace(-4, 4, 20)
    y = np.linspace(-4, 4, 20)
    xx, yy = np.meshgrid(x, y)
    grid = torch.tensor(np.stack([xx.ravel(), yy.ravel()], axis=1), dtype=torch.float32, device=device)
    
    with torch.no_grad():
        _, grid_score = model(X.unsqueeze(0), grid.unsqueeze(0))
        grid_score = grid_score.squeeze(0).cpu().numpy()
    
    grid_kde_score = silverman_kde_score(X, grid).cpu().numpy()
    X_np = X.cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].quiver(xx, yy, grid_score[:,0], grid_score[:,1], color='red', scale=20)
    axes[0].scatter(X_np[:,0], X_np[:,1], s=1, alpha=0.3, c='gray')
    axes[0].set_title("DiScoFormer Score Field")
    axes[0].set_aspect('equal')
    
    axes[1].quiver(xx, yy, grid_kde_score[:,0], grid_kde_score[:,1], color='blue', scale=20)
    axes[1].scatter(X_np[:,0], X_np[:,1], s=1, alpha=0.3, c='gray')
    axes[1].set_title("Silverman KDE Score Field")
    axes[1].set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig("score_comparison_2d.png", dpi=150)
    print("可视化结果已保存为 score_comparison_2d.png")
    plt.close()


def test_density_comparison():
    """测试2：五种密度估计方法对比"""
    print("=" * 60)
    print("测试2：密度估计方法对比 (KDE / Emp-SD-KDE / DiScoFormer / DiScoFormer+SD-KDE)")
    print("=" * 60)
    
    d = 2
    try:
        model = load_model(d)
    except:
        print("未找到预训练模型，开始训练2D模型...")
        model, _ = train_model(d=d, steps=20000)
    
    # 生成2模态GMM测试数据
    X, Y, true_dens, _ = generate_gmm_batch(1, SMALL_N, d, 2, 2)
    X = X.squeeze(0)
    Y = Y.squeeze(0)
    true_dens = true_dens.squeeze(0)
    
    compare_density_methods(model, X, Y, true_dens)


def test_high_dimension(d=5, n_list=[128, 256, 512, 1024], test_k=3):
    """测试3：高维定量测试，复现论文缩放曲线"""
    print("=" * 60)
    print(f"测试3：高维定量测试 d={d}, k={test_k}")
    print("=" * 60)

    # 加载或训练高维模型
    try:
        model = load_model(d)
    except:
        print(f"未找到d={d}预训练模型，开始训练...")
        model, _ = train_model(d=d, steps=SMALL_STEPS, batch_size=SMALL_BATCH, n_samples=SMALL_N)
    
    model.eval()
    score_results = []
    density_results = []
    
    for n in n_list:
        print(f"\n--- 样本量 n = {n} ---")
        X, Y, true_dens, true_score = generate_gmm_batch(1, n, d, k_min=test_k, k_max=test_k)
        X = X.squeeze(0)
        Y = Y.squeeze(0)
        true_score = true_score.squeeze(0)
        true_dens = true_dens.squeeze(0)
        
        # 分数估计对比
        kde_score = silverman_kde_score(X, Y)
        kde_score_mse = torch.mean((kde_score - true_score)**2).item()
        
        with torch.no_grad():
            _, pred_score = model(X.unsqueeze(0), Y.unsqueeze(0))
            pred_score = pred_score.squeeze(0)
        model_score_mse = torch.mean((pred_score - true_score)**2).item()
        
        # TTT微调后（保存原始权重，避免污染后续迭代）
        import copy
        model_backup = copy.deepcopy(model)
        model_ttt = ttt_finetune(model, X, steps=4, lr=1e-3)
        with torch.no_grad():
            _, pred_score_ttt = model_ttt(X.unsqueeze(0), Y.unsqueeze(0))
            pred_score_ttt = pred_score_ttt.squeeze(0)
        ttt_score_mse = torch.mean((pred_score_ttt - true_score)**2).item()
        # 恢复原始模型
        model.load_state_dict(model_backup.state_dict())
        
        score_results.append([n, kde_score_mse, model_score_mse, ttt_score_mse])
        
        # 密度估计对比
        from discoformer import silverman_bandwidth, sd_kde_density, kde_density_with_bandwidth
        h = silverman_bandwidth(X)
        kde_dens = kde_density_with_bandwidth(X, Y, h)
        kde_dens_mse = torch.mean((kde_dens - true_dens)**2).item()
        
        with torch.no_grad():
            _, score_X = model(X.unsqueeze(0), X.unsqueeze(0))
            score_X = score_X.squeeze(0)
        sd_dens = sd_kde_density(X, score_X, Y, h)
        sd_dens_mse = torch.mean((sd_dens - true_dens)**2).item()
        
        density_results.append([n, kde_dens_mse, sd_dens_mse])
        
        print(f"KDE 分数MSE:       {kde_score_mse:.6f}")
        print(f"DiScoFormer 分数MSE: {model_score_mse:.6f}")
        print(f"+TTT 4步 分数MSE:  {ttt_score_mse:.6f}")
        print(f"KDE 密度MSE:       {kde_dens_mse:.6f}")
        print(f"DiScoFormer+SD-KDE: {sd_dens_mse:.6f}")
    
    # 汇总表格
    print("\n" + "=" * 65)
    print("分数估计 MSE 汇总")
    print(f"{'n':>6s} | {'KDE':>14s} | {'DiScoFormer':>14s} | {'+TTT 4步':>14s}")
    print("-" * 65)
    for row in score_results:
        n, kde, model, ttt = row
        print(f"{n:6d} | {kde:14.6f} | {model:14.6f} | {ttt:14.6f}")
    
    print("\n密度估计 MSE 汇总")
    print(f"{'n':>6s} | {'KDE':>14s} | {'SD-KDE':>14s}")
    print("-" * 40)
    for row in density_results:
        n, kde, sd = row
        print(f"{n:6d} | {kde:14.6f} | {sd:14.6f}")
    print("=" * 65 + "\n")
    
    return score_results, density_results


def test_ttt_out_of_distribution():
    """测试4：分布外数据的TTT微调效果（拉普拉斯分布）"""
    print("=" * 60)
    print("测试4：分布外数据（拉普拉斯分布）TTT 微调效果")
    print("=" * 60)
    
    d = 2
    try:
        model = load_model(d)
    except:
        print("未找到预训练模型，开始训练2D模型...")
        model, _ = train_model(d=d, steps=20000)
    
    # 生成拉普拉斯分布样本（训练分布是GMM，属于分布外）
    n = SMALL_N
    laplace_samples = torch.tensor(
        np.random.laplace(0, 1, size=(n, d)),
        dtype=torch.float32, device=device
    )
    
    # 用数值方法近似拉普拉斯的真实分数（中心差分）
    def laplace_score(x):
        # 拉普拉斯分布: f(x) = 1/(2b)^d * exp(-||x||_1 / b)
        # ∇log f = - sign(x) / b
        return -torch.sign(x) / 1.0
    
    true_score = laplace_score(laplace_samples)
    
    # 微调前
    model.eval()
    with torch.no_grad():
        _, pred_score_before = model(laplace_samples.unsqueeze(0), laplace_samples.unsqueeze(0))
        pred_score_before = pred_score_before.squeeze(0)
    mse_before = torch.mean((pred_score_before - true_score)**2).item()
    
    # TTT微调6步
    model_ttt = ttt_finetune(model, laplace_samples, steps=6, lr=1e-3)
    with torch.no_grad():
        _, pred_score_after = model_ttt(laplace_samples.unsqueeze(0), laplace_samples.unsqueeze(0))
        pred_score_after = pred_score_after.squeeze(0)
    mse_after = torch.mean((pred_score_after - true_score)**2).item()
    
    print(f"拉普拉斯分布分数估计MSE")
    print(f"微调前: {mse_before:.6f}")
    print(f"TTT 6步后: {mse_after:.6f}")
    print(f"精度提升: {(1 - mse_after/mse_before)*100:.2f}%\n")


if __name__ == "__main__":
    print(f"运行设备: {device}\n")
    
    # 可按需注释/开启不同测试
    test_2d_score_visualization()    # 测试1：2D分数可视化
    test_density_comparison()        # 测试2：四种密度方法对比
    test_high_dimension(d=5)         # 测试3：5维定量测试（适配显存）
    test_ttt_out_of_distribution()   # 测试4：分布外TTT效果