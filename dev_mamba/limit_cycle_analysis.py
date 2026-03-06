#!/usr/bin/env python3
"""
Limit Cycle Analysis for Meta-RL Recurrent Policies

综合脚本：数据收集 + 可视化 + 质量评估
关键：使用 meta-RL 模式，hidden state 跨 trial 保持，只在 task_switch 时重置
"""
import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
import argparse
import json
from datetime import datetime

sys.path.append("/root/backup/kinematics")

from level_replay.model import Policy
from level_replay.envs import make_lr_venv


# ============ Model Building ============

def build_recurrent_policy(args, envs, device):
    """Build policy from args"""
    obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n
    recurrent_type = getattr(args, "recurrent_type", "gru")
    
    base_kwargs = dict(
        recurrent=True,
        hidden_size=args.hidden_size,
        recurrent_type=recurrent_type,
    )
    
    if recurrent_type == "mamba":
        base_kwargs.update(
            mamba_d_state=getattr(args, "mamba_d_state", 4),
            mamba_d_conv=getattr(args, "mamba_d_conv", 4),
            mamba_n_layers=getattr(args, "mamba_n_layers", 1),
            mamba_dt_min=getattr(args, "mamba_dt_min", 1e-3),
            mamba_dt_max=getattr(args, "mamba_dt_max", 1e-1),
        )

    actor_critic = Policy(
        obs_shape,
        num_actions,
        arch=args.arch,
        base_kwargs=base_kwargs,
    )
    actor_critic.to(device)
    return actor_critic


# ============ Data Collection (Meta-RL Mode) ============

def collect_meta_episode(actor_critic, envs, num_steps, device, meta_trials_per_task=10):
    """
    收集完整的 meta-episode hidden states 轨迹
    
    关键：hidden state 跨 trial 保持，只在 task_switch 时重置 mask
    这样才能观察到极限环（RNN 记住了路线）
    
    Returns:
        hidden_states: (N, hidden_dim)
        episode_lengths: 每个 episode 的长度列表
        rewards: 每步的 reward
        trial_ids: 每步所属的 trial id
    """
    hidden_states = []
    rewards_list = []
    trial_ids = []
    episode_lengths = []
    
    obs = envs.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    
    recurrent_hidden_states = torch.zeros(1, actor_critic.recurrent_hidden_state_size).to(device)
    masks = torch.zeros(1, 1).to(device)  # 初始 mask=0 表示新 meta-episode
    
    current_episode_length = 0
    current_trial = 0
    
    for step in range(num_steps):
        with torch.no_grad():
            value, action, _, recurrent_hidden_states = actor_critic.act(
                obs, recurrent_hidden_states, masks, deterministic=True
            )
        
        hidden_states.append(recurrent_hidden_states[0].cpu().numpy())
        obs, reward, done, infos = envs.step(action)
        
        rewards_list.append(reward.item() if hasattr(reward, 'item') else reward[0])
        trial_ids.append(current_trial)
        current_episode_length += 1
        
        if done[0]:
            episode_lengths.append(current_episode_length)
            current_episode_length = 0
            
            # 检查是否是 task_switch
            task_switch = infos[0].get("task_switch", False)
            
            if task_switch:
                # Task 切换：重置 hidden state
                masks = torch.zeros(1, 1).to(device)
                current_trial = 0
            else:
                # 同一 task 的新 trial：保持 hidden state
                masks = torch.ones(1, 1).to(device)
                current_trial += 1
        else:
            masks = torch.ones(1, 1).to(device)
    
    return (np.array(hidden_states), episode_lengths, 
            np.array(rewards_list), np.array(trial_ids))


def render_env_image(env_name, seed, output_path, distribution_mode="easy"):
    """渲染并保存环境图像"""
    from procgen import ProcgenEnv
    
    render_env = ProcgenEnv(
        num_envs=1,
        env_name=env_name,
        num_levels=1,
        start_level=seed,
        distribution_mode=distribution_mode,
    )
    obs = render_env.reset()
    rgb_obs = obs["rgb"][0]  # (64, 64, 3)
    
    plt.figure(figsize=(3, 3))
    plt.imshow(rgb_obs)
    plt.axis('off')
    plt.title(f'{env_name} seed={seed} ({distribution_mode})', fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    render_env.close()
    return rgb_obs


# ============ Quality Metrics ============

def compute_closure_score(trajectory):
    """闭合度：终点与起点的距离 / 轨迹总长度。值越小越闭合"""
    if len(trajectory) < 2:
        return float('inf')
    start, end = trajectory[0], trajectory[-1]
    closure_dist = np.linalg.norm(end - start)
    diffs = np.diff(trajectory, axis=0)
    total_length = np.sum(np.linalg.norm(diffs, axis=1))
    return closure_dist / (total_length + 1e-8)


def estimate_periodicity(trajectory_1d):
    """通过自相关估计周期，返回主周期长度"""
    from scipy.signal import correlate, find_peaks
    
    centered = trajectory_1d - trajectory_1d.mean()
    autocorr = correlate(centered, centered, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    autocorr = autocorr / (autocorr[0] + 1e-8)
    
    peaks, _ = find_peaks(autocorr, height=0.3)
    if len(peaks) > 0:
        return int(peaks[0])
    return None


def compute_metrics(hidden_states, pca_states, pca, episode_lengths):
    """计算所有质量指标"""
    metrics = {
        "num_steps": len(hidden_states),
        "hidden_dim": hidden_states.shape[1],
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "pca_cumulative_variance": np.cumsum(pca.explained_variance_ratio_).tolist(),
        "hidden_std_mean": float(np.std(hidden_states, axis=0).mean()),
        "hidden_norm_mean": float(np.linalg.norm(hidden_states, axis=1).mean()),
    }
    
    # Episode 统计
    if episode_lengths:
        metrics["num_episodes"] = len(episode_lengths)
        metrics["episode_length_mean"] = float(np.mean(episode_lengths))
        metrics["episode_length_std"] = float(np.std(episode_lengths))
        metrics["episode_length_min"] = int(np.min(episode_lengths))
        metrics["episode_length_max"] = int(np.max(episode_lengths))
    
    # 闭合度
    metrics["closure_score"] = float(compute_closure_score(pca_states))
    
    # 周期性（对 PC1）
    period = estimate_periodicity(pca_states[:, 0])
    metrics["estimated_period_pc1"] = period
    
    # PC ranges
    for i, name in enumerate(["pc1", "pc2", "pc3"]):
        metrics[f"{name}_range"] = [float(pca_states[:, i].min()), float(pca_states[:, i].max())]
    
    return metrics


# ============ Visualization ============

def plot_2d_trajectories(pca_states, explained_variance, title_prefix="", trial_ids=None):
    """绘制 2D 轨迹图 (3 个子图)，可选按 trial 着色"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    pairs = [(0, 1, 'b'), (1, 2, 'r'), (0, 2, 'g')]
    labels = ['PC1', 'PC2', 'PC3']
    
    for ax, (i, j, default_color) in zip(axes, pairs):
        if trial_ids is not None:
            # 按 trial 着色
            unique_trials = np.unique(trial_ids)
            cmap = plt.cm.viridis(np.linspace(0, 1, len(unique_trials)))
            for t_idx, t in enumerate(unique_trials):
                mask = trial_ids == t
                idx = np.where(mask)[0]
                if len(idx) > 1:
                    ax.plot(pca_states[idx, i], pca_states[idx, j], 
                           color=cmap[t_idx], alpha=0.7, linewidth=1.0,
                           label=f'trial {t}' if t_idx < 5 else None)
        else:
            ax.plot(pca_states[:, i], pca_states[:, j], color=default_color, alpha=0.5, linewidth=0.8)
        
        # 标记起点和终点
        ax.scatter(pca_states[0, i], pca_states[0, j], c='green', s=100, marker='o', label='Start', zorder=5)
        ax.scatter(pca_states[-1, i], pca_states[-1, j], c='red', s=100, marker='x', label='End', zorder=5)
        
        ax.set_xlabel(f'{labels[i]} ({explained_variance[i]:.3f})')
        ax.set_ylabel(f'{labels[j]} ({explained_variance[j]:.3f})')
        ax.set_title(f'{title_prefix} ({labels[i]}-{labels[j]})')
        ax.grid(True, alpha=0.3)
    
    axes[0].legend(loc='upper right', fontsize=7)
    plt.tight_layout()
    return fig


def plot_3d_trajectory(pca_states, explained_variance, title="", trial_ids=None):
    """绘制 3D 轨迹图"""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    if trial_ids is not None:
        # 按 trial 着色
        unique_trials = np.unique(trial_ids)
        cmap = plt.cm.viridis(np.linspace(0, 1, len(unique_trials)))
        for t_idx, t in enumerate(unique_trials):
            mask = trial_ids == t
            idx = np.where(mask)[0]
            if len(idx) > 1:
                ax.plot(pca_states[idx, 0], pca_states[idx, 1], pca_states[idx, 2],
                       color=cmap[t_idx], linewidth=1.0, alpha=0.7,
                       label=f'trial {t}' if t_idx < 5 else None)
    else:
        # 按时间着色
        colors = plt.cm.viridis(np.linspace(0, 1, len(pca_states)))
        for i in range(len(pca_states) - 1):
            ax.plot(pca_states[i:i+2, 0], pca_states[i:i+2, 1], pca_states[i:i+2, 2],
                    color=colors[i], linewidth=1.0, alpha=0.7)
    
    # 标记起点和终点
    ax.scatter(*pca_states[0], c='green', s=100, marker='o', label='Start')
    ax.scatter(*pca_states[-1], c='red', s=100, marker='x', label='End')
    
    ax.set_xlabel(f'PC1 ({explained_variance[0]:.3f})')
    ax.set_ylabel(f'PC2 ({explained_variance[1]:.3f})')
    ax.set_zlabel(f'PC3 ({explained_variance[2]:.3f})')
    ax.set_title(title)
    ax.legend(loc='upper right', fontsize=7)
    
    return fig


def plot_multi_task_overlay(all_pca_states, all_seeds, explained_variance, env_name):
    """多 task 叠加图"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    pairs = [(0, 1), (1, 2), (0, 2)]
    labels = ['PC1', 'PC2', 'PC3']
    cmap = plt.cm.tab10
    
    for ax, (i, j) in zip(axes, pairs):
        for idx, (pca_states, seed) in enumerate(zip(all_pca_states, all_seeds)):
            color = cmap(idx % 10)
            ax.plot(pca_states[:, i], pca_states[:, j], 
                   color=color, alpha=0.5, linewidth=0.8, label=f'seed {seed}')
        
        ax.set_xlabel(f'{labels[i]} ({explained_variance[i]:.3f})')
        ax.set_ylabel(f'{labels[j]} ({explained_variance[j]:.3f})')
        ax.set_title(f'{env_name} Multi-Task ({labels[i]}-{labels[j]})')
        ax.grid(True, alpha=0.3)
    
    axes[-1].legend(loc='upper right', fontsize=7, ncol=2)
    plt.tight_layout()
    return fig


def create_summary_figure(all_pca_states, all_seeds, all_env_images, explained_variance, env_name, output_path):
    """创建汇总图：环境图像 + 轨迹"""
    n_seeds = len(all_seeds)
    fig = plt.figure(figsize=(4 * n_seeds, 8))
    
    for idx, (pca_states, seed, env_img) in enumerate(zip(all_pca_states, all_seeds, all_env_images)):
        # 上方：环境图像
        ax_img = fig.add_subplot(2, n_seeds, idx + 1)
        if env_img is not None:
            ax_img.imshow(env_img)
        ax_img.set_title(f'seed={seed}', fontsize=10)
        ax_img.axis('off')
        
        # 下方：PC1-PC2 轨迹
        ax_traj = fig.add_subplot(2, n_seeds, n_seeds + idx + 1)
        ax_traj.plot(pca_states[:, 0], pca_states[:, 1], 'b-', alpha=0.5, linewidth=0.8)
        ax_traj.scatter(pca_states[0, 0], pca_states[0, 1], c='green', s=50, marker='o', zorder=5)
        ax_traj.scatter(pca_states[-1, 0], pca_states[-1, 1], c='red', s=50, marker='x', zorder=5)
        ax_traj.set_xlabel(f'PC1')
        ax_traj.set_ylabel(f'PC2')
        ax_traj.grid(True, alpha=0.3)
    
    plt.suptitle(f'{env_name} Limit Cycles (PCA var: {explained_variance[0]:.2f}, {explained_variance[1]:.2f}, {explained_variance[2]:.2f})', 
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ============ Main ============

def main():
    parser = argparse.ArgumentParser(description="Limit Cycle Analysis for Meta-RL")
    
    # 核心参数
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--env_name", type=str, required=True, help="Environment name")
    parser.add_argument("--task_seeds", type=str, default="0,10,20,30,40,50,60,70,80,90", 
                       help="Comma-separated task seeds (default: 10 seeds)")
    
    # Meta-RL 参数
    parser.add_argument("--meta_trials_per_task", type=int, default=10, 
                       help="Number of trials per task in meta-episode")
    
    # 采样参数
    parser.add_argument("--num_steps", type=int, default=2000, 
                       help="Steps per task (should cover multiple trials)")
    parser.add_argument("--keep_ratio", type=float, default=1.0, 
                       help="Keep ratio of trajectory (1.0 = keep all for meta-RL)")
    
    # 输出参数
    parser.add_argument("--output_dir", type=str, default="./limit_cycle_outputs", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    # 模型参数默认值（会从 checkpoint 覆盖）
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--arch", type=str, default="impala")
    parser.add_argument("--recurrent_type", type=str, default="mamba")
    
    args = parser.parse_args()
    
    # 解析 task_seeds
    task_seeds = [int(s.strip()) for s in args.task_seeds.split(",")]
    print(f"Task seeds: {task_seeds}")
    
    device = torch.device(args.device)
    
    # 加载 checkpoint
    print(f"Loading checkpoint: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    
    # 从 checkpoint 加载模型和环境相关的参数
    distribution_mode = "easy"  # 默认值
    if "args" in checkpoint:
        saved_args = checkpoint["args"]
        model_keys = ["hidden_size", "arch", "recurrent_type", 
                     "mamba_d_state", "mamba_d_conv", "mamba_n_layers",
                     "mamba_dt_min", "mamba_dt_max"]
        for k in model_keys:
            if k in saved_args:
                setattr(args, k, saved_args[k])
        # 获取训练时的 distribution_mode
        distribution_mode = saved_args.get("distribution_mode", "easy")
        print(f"Loaded args: hidden_size={args.hidden_size}, recurrent_type={args.recurrent_type}, distribution_mode={distribution_mode}")
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"{args.env_name}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # 收集所有 task 的数据
    all_hidden_states = []
    all_pca_states = []
    all_metrics = []
    all_episode_lengths = []
    all_trial_ids = []
    all_env_images = []
    
    for seed in task_seeds:
        print(f"\n--- Task Seed {seed} ---")
        
        # 渲染环境图像
        env_img_path = os.path.join(output_dir, f"env_seed{seed}.png")
        try:
            env_img = render_env_image(args.env_name, seed, env_img_path, distribution_mode)
            all_env_images.append(env_img)
            print(f"  Saved env image: {env_img_path}")
        except Exception as e:
            print(f"  Warning: Failed to render env image: {e}")
            all_env_images.append(None)
        
        # 创建 Meta-RL 环境（使用与训练相同的 distribution_mode）
        envs, _ = make_lr_venv(
            num_envs=1,
            env_name=args.env_name,
            seeds=[seed],
            device=device,
            num_levels=1,
            start_level=seed,
            no_ret_normalization=True,
            distribution_mode=distribution_mode,
            meta_rl=True,
            meta_train_seeds=[seed],
            meta_trials_per_task=args.meta_trials_per_task,
            meta_seed_mode="sequential",
        )
        
        # 创建模型
        actor_critic = build_recurrent_policy(args, envs, device)
        actor_critic.load_state_dict(checkpoint["model_state_dict"])
        actor_critic.eval()
        
        # 收集 meta-episode hidden states
        hidden_states, episode_lengths, rewards, trial_ids = collect_meta_episode(
            actor_critic, envs, args.num_steps, device, args.meta_trials_per_task
        )
        
        # 截尾（如果需要）
        if args.keep_ratio < 1.0:
            keep_start = int(len(hidden_states) * (1 - args.keep_ratio))
            hidden_states = hidden_states[keep_start:]
            trial_ids = trial_ids[keep_start:]
        
        print(f"  Collected: {hidden_states.shape}")
        print(f"  Episodes: {len(episode_lengths)}, avg length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
        print(f"  Total reward: {rewards.sum():.2f}")
        
        all_hidden_states.append(hidden_states)
        all_episode_lengths.append(episode_lengths)
        all_trial_ids.append(trial_ids)
        
        envs.close()
    
    # 全局 PCA（使用所有数据）
    print("\nFitting global PCA...")
    all_data = np.vstack(all_hidden_states)
    pca_global = PCA(n_components=3)
    pca_global.fit(all_data)
    explained_variance = pca_global.explained_variance_ratio_
    print(f"Explained variance: {explained_variance}")
    print(f"Cumulative: {np.cumsum(explained_variance)}")
    
    # 对每个 task 计算 PCA 投影和指标
    for i, (hidden_states, seed, episode_lengths, trial_ids) in enumerate(
            zip(all_hidden_states, task_seeds, all_episode_lengths, all_trial_ids)):
        pca_states = pca_global.transform(hidden_states)
        all_pca_states.append(pca_states)
        
        metrics = compute_metrics(hidden_states, pca_states, pca_global, episode_lengths)
        metrics["seed"] = seed
        all_metrics.append(metrics)
        
        print(f"  Seed {seed}: closure={metrics['closure_score']:.4f}, "
              f"period={metrics['estimated_period_pc1']}, "
              f"avg_ep_len={metrics.get('episode_length_mean', 'N/A'):.1f}")
        
        # 保存单个 task 的 2D 图（按 trial 着色）
        fig = plot_2d_trajectories(pca_states, explained_variance, 
                                   f"{args.env_name} seed={seed}", trial_ids)
        fig.savefig(os.path.join(output_dir, f"trajectory_2d_seed{seed}.png"), dpi=150)
        plt.close(fig)
        
        # 保存单个 task 的 3D 图
        fig = plot_3d_trajectory(pca_states, explained_variance, 
                                f"{args.env_name} Limit Cycle (seed={seed})", trial_ids)
        fig.savefig(os.path.join(output_dir, f"trajectory_3d_seed{seed}.png"), dpi=150)
        plt.close(fig)
    
    # 多 task 叠加图
    fig = plot_multi_task_overlay(all_pca_states, task_seeds, explained_variance, args.env_name)
    fig.savefig(os.path.join(output_dir, "multi_task_overlay.png"), dpi=150)
    plt.close(fig)
    
    # 汇总图（环境图 + 轨迹）
    create_summary_figure(all_pca_states, task_seeds, all_env_images, 
                         explained_variance, args.env_name,
                         os.path.join(output_dir, "summary.png"))
    
    # 计算总体 episode 长度统计
    all_lengths_flat = [l for lengths in all_episode_lengths for l in lengths]
    episode_stats = {
        "total_episodes": len(all_lengths_flat),
        "mean": float(np.mean(all_lengths_flat)),
        "std": float(np.std(all_lengths_flat)),
        "min": int(np.min(all_lengths_flat)),
        "max": int(np.max(all_lengths_flat)),
        "median": float(np.median(all_lengths_flat)),
    }
    
    # 保存配置和指标
    config = {
        "model_path": args.model_path,
        "env_name": args.env_name,
        "task_seeds": task_seeds,
        "num_steps": args.num_steps,
        "keep_ratio": args.keep_ratio,
        "meta_trials_per_task": args.meta_trials_per_task,
        "hidden_size": args.hidden_size,
        "recurrent_type": args.recurrent_type,
        "distribution_mode": distribution_mode,
        "timestamp": timestamp,
        "pca_explained_variance": explained_variance.tolist(),
        "episode_length_stats": episode_stats,
    }
    
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)
    
    # 保存原始数据
    np.savez(
        os.path.join(output_dir, "data.npz"),
        hidden_states=np.array(all_hidden_states, dtype=object),
        pca_states=np.array(all_pca_states, dtype=object),
        task_seeds=task_seeds,
        pca_components=pca_global.components_,
        pca_explained_variance=explained_variance,
        episode_lengths=np.array(all_episode_lengths, dtype=object),
    )
    
    print(f"\n{'='*50}")
    print(f"=== Done! ===")
    print(f"{'='*50}")
    print(f"Results saved to: {output_dir}")
    print(f"\nEpisode Length Statistics ({args.env_name}):")
    print(f"  Total episodes: {episode_stats['total_episodes']}")
    print(f"  Mean: {episode_stats['mean']:.1f} ± {episode_stats['std']:.1f}")
    print(f"  Range: [{episode_stats['min']}, {episode_stats['max']}]")
    print(f"  Median: {episode_stats['median']:.1f}")
    print(f"\nRecommended num_steps: {int(episode_stats['mean'] * args.meta_trials_per_task * 1.5)}")
    print(f"  (= avg_ep_len × trials_per_task × 1.5 buffer)")


if __name__ == "__main__":
    main()
