# Limit Cycle Analysis for Meta-RL Recurrent Policies

## 目标 (Objective)

通过实证结果（图像）证明，通过 meta-RL (RL^2) 训练的 recurrent policy (Mamba)，会在 neural state space 中形成稳定的极限环 (limit cycle)。

## 运行环境

```bash
conda activate ede
cd /root/backup/kinematics/dev_mamba
```

---

## 1. 已有资源

### 1.1 训练好的模型 Checkpoints

| Environment | Model Path | Training Steps |
|-------------|------------|----------------|
| heist | `/root/logs/ppo/meta-rl-heist-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_85983232.tar` | 85M |
| jumper | `/root/logs/ppo/meta-rl-jumper-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/saved/model_step_93323264.tar` | 93M |
| maze | `/root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_91619328.tar` | 91M |

### 1.2 现有脚本

- **`/root/backup/kinematics/dev_mamba/plot_mamba_limit_cycle.py`**: 基础的 limit cycle 收集与可视化脚本
- **`/root/backup/kinematics/level_replay/ppo_eval.py`**: 评估函数，包含 `evaluate()` 和 `evaluate_meta()` 用于 meta-RL 评估
- **`/root/backup/kinematics/level_replay/envs.py`**: 环境创建函数 `make_lr_venv()`
- **`/root/backup/kinematics/level_replay/model.py`**: Policy 定义，包含 Mamba 支持
- **`/root/backup/kinematics/train_ppo_recurrent.py`**: 训练脚本，包含 `build_recurrent_policy()`

---

## 2. Procgen 环境理解

### 2.1 关键概念

- **Level Seed**: Procgen 使用 seed 来确定性地生成关卡。相同 seed = 相同关卡布局。
- **Distribution Mode**: `easy`, `hard`, `exploration` 等，控制关卡难度。
- **Task (in Meta-RL context)**: 一个 task = 一个固定的 level seed。Agent 需要在同一 task 上进行多次 trial 来学习适应。
- **Trial**: 在同一 task 上的一次完整 episode。Meta-RL 设置中通常有 `meta_trials_per_task` 次 trials。

### 2.2 Meta-RL 环境设置

在 `VecPyTorchProcgen` 中 (见 `level_replay/envs.py`)：

```python
# 关键参数
meta_rl=True                    # 启用 meta-RL 模式
meta_train_seeds=[...]          # 可用的 task seeds 列表
meta_trials_per_task=10         # 每个 task 的 trial 数量
meta_attach_task_id=True        # 是否在 obs 中附加 task id channel
meta_seed_mode="random"         # "random" 或 "sequential" 选择 task
```

### 2.3 Hidden State 维度

对于 Mamba 模型：
- **State Size**: `n_layers * d_model * (d_state + d_conv - 1)`
- 典型配置: `hidden_size=256, mamba_d_state=16, mamba_d_conv=4, mamba_n_layers=1`
- 实际 state size: `1 * 256 * (16 + 4 - 1) = 256 * 19 = 4864` (但可能因配置而异)

**实测结果 (从现有脚本输出)**:
```
Collected hidden states shape: (1024, 1792)
```
这表明 `hidden_size=256, d_state=4, d_conv=4, n_layers=1` -> state_size = 256*(4+3) = 1792

---

## 3. 读取 Model Checkpoint

### 3.1 Checkpoint 结构

```python
checkpoint = torch.load(model_path, map_location=device, weights_only=False)

# 内容包括:
checkpoint["model_state_dict"]  # 模型权重
checkpoint["args"]              # 训练时的参数 (dict)
checkpoint["optimizer_state_dict"]  # (可选)
checkpoint["step"]              # 训练步数
```

### 3.2 从 Checkpoint 恢复 Args

```python
if "args" in checkpoint:
    saved_args = checkpoint["args"]
    for k, v in saved_args.items():
        setattr(args, k, v)
```

### 3.3 重要的 Args 字段

从 checkpoint 中恢复的关键参数：
- `hidden_size`: 通常 256
- `arch`: 通常 "impala" (ResNetBase) 或 "small"
- `recurrent_type`: "mamba" / "gru" / "rnn"
- `mamba_d_state`, `mamba_d_conv`, `mamba_n_layers`: Mamba 超参数
- `meta_trials_per_task`: 每个 task 的 trial 数
- `env_name`: 环境名称

---

## 4. 代码流程：收集 Hidden States

### 4.1 基本流程

```python
# 1. 创建环境
envs, _ = make_lr_venv(
    num_envs=1,
    env_name=env_name,
    seeds=[level_seed],      # 固定 level seed
    device=device,
    num_levels=1,
    start_level=level_seed,  # 起始 level
    distribution_mode="hard",
    meta_rl=True,            # 如果要 meta-RL 评估
    meta_train_seeds=[level_seed],
    meta_trials_per_task=num_trials,
)

# 2. 收集循环
obs, _ = envs.reset()
recurrent_hidden_states = torch.zeros(1, actor_critic.recurrent_hidden_state_size).to(device)
masks = torch.zeros(1, 1).to(device)  # 初始 mask=0 表示新 episode

for step in range(num_steps):
    with torch.no_grad():
        value, action, _, recurrent_hidden_states = actor_critic.act(
            obs, recurrent_hidden_states, masks, deterministic=True
        )
    
    # 存储 hidden state
    hidden_states.append(recurrent_hidden_states[0].cpu().numpy())
    
    # 环境 step
    obs, reward, done, infos = envs.step(action)
    
    # 更新 masks: done 时重置 (如果不是 task switch)
    # 在 meta-RL 中，task_switch 时才真正重置 hidden state
    masks = torch.FloatTensor([[0.0 if done[0] else 1.0]]).to(device)
```

### 4.2 Meta-RL 模式下的注意事项（关键！）

**极限环形成的关键**：hidden state 必须跨 trial 保持，只在 task_switch 时重置！

- `done[0]` 只表示 episode 结束，不一定是 task switch
- `infos[0].get("task_switch", False)` 才表示换了 task
- 在同一 task 的多个 trials 之间，hidden state 应该保持（不重置）
- 这样 RNN/Mamba 才能"记住路线"，形成稳定的极限环

**Mask 更新逻辑**:
```python
if done[0]:
    task_switch = infos[0].get("task_switch", False)
    if task_switch:
        masks = torch.zeros(1, 1)  # 重置 hidden state
    else:
        masks = torch.ones(1, 1)   # 保持 hidden state（同一 task 的新 trial）
else:
    masks = torch.ones(1, 1)       # 继续
```

### 4.3 渲染环境图像

```python
from procgen import ProcgenEnv

# 创建单独的环境用于渲染
render_env = ProcgenEnv(
    num_envs=1,
    env_name=env_name,
    num_levels=1,
    start_level=level_seed,
    distribution_mode="hard",
)
obs = render_env.reset()
rgb_obs = obs["rgb"][0]  # (64, 64, 3) numpy array

import matplotlib.pyplot as plt
plt.imsave(f"env_render_seed{level_seed}.png", rgb_obs)
```

---

## 5. 极限环收集策略

### 5.1 采样策略

为了获取稳定的极限环：

1. **长采样 + 截尾**: 采样 N 步 (e.g., 1000)，只保留最后 20% (200 步)
   - 理由：前期 transient 阶段不稳定，后期更接近吸引子
   
2. **多 Task 叠加**: 对于同一个 env seed，收集多个不同 task (level seeds)
   - 每个 task 画一条轨迹
   - 叠加在同一张图上，观察是否有共同的环结构
   
3. **多 Env 对比**: 对不同 env (heist, jumper, maze) 分别收集

### 5.2 Episode 长度统计（实测数据，Easy Mode）

**重要**：必须使用与训练相同的 `distribution_mode`！模型训练时用 `easy`，评估也必须用 `easy`。

| Environment | Mode | Mean ± Std | Min | Max | Median | 推荐 num_steps |
|-------------|------|------------|-----|-----|--------|----------------|
| jumper | easy | **7.6 ± 30** | 1 | 1000 | 1 | ~1000 |
| heist | easy | (待测) | - | - | - | - |
| maze | easy | (待测) | - | - | - | - |

**Jumper (Easy) 各 Seed 详细数据**:

| Seed | Avg Episode Length | Period (PC1) | Episodes | 
|------|-------------------|--------------|----------|
| 0 | 1.0 | 10 | 5000 (瞬间完成) |
| 10 | 37.5 ± 4.5 | 34 | 133 |
| 20 | 33.0 | 33 | 151 |
| 30 | 90.3 ± 3.7 | 89 | 55 |
| 40 | 30.4 ± 1.2 | 15 | 164 |
| 50 | 27.0 ± 0.9 | 27 | 185 |
| 60 | 18.0 | 18 | 277 |
| 70 | 10.8 ± 0.4 | 11 | 463 |
| 80 | 42.9 ± 0.3 | 43 | 116 |
| 90 | 1000.0 | 19 | 5 (timeout) |

**关键发现**:
- **周期 ≈ Episode 长度**：极限环的周期就是完成一个 task 的时间！
- 大部分 seed 在 10-90 步内完成
- 只有少数 seed 会 timeout（如 seed 90）
- 推荐 `num_steps=5000` 可以覆盖大约 50-500 个 episodes

### 5.3 建议的参数配置

```python
NUM_STEPS = 5000           # 每个 task 采样的步数（覆盖 50-500 episodes）
KEEP_RATIO = 1.0           # 保留全部（meta-RL 需要完整轨迹）
META_TRIALS_PER_TASK = 10  # 每个 task 的 trial 数量
TASK_SEEDS = "0,10,20,30,40,50,60,70,80,90"  # 10 个 seeds
# distribution_mode 会自动从 checkpoint 读取
```

---

## 6. 画图注意事项

### 6.1 PCA 降维

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=3)
pca_states = pca.fit_transform(hidden_states)

# 记录 explained variance
explained_variance = pca.explained_variance_ratio_
print(f"Explained variance: {explained_variance}")  # [PC1, PC2, PC3]
```

### 6.2 推荐的图表类型

1. **2D 轨迹图** (PC1 vs PC2, PC2 vs PC3, PC1 vs PC3)
   - 每个 task 一种颜色
   - alpha=0.3 叠加显示
   
2. **3D 轨迹图**
   - 可以更好地展示环结构
   
3. **环境渲染图**
   - 在图中附上对应的环境截图

### 6.3 图例和标注

- 显示 PCA explained variance
- 显示 env name, level seed
- 显示采样步数和保留比例

---

## 7. 极限环质量评估指标

### 7.1 基础统计量（必须记录）

```python
metrics = {
    # 轨迹基础信息
    "num_steps": len(hidden_states),
    "hidden_state_dim": hidden_states.shape[1],
    
    # PCA 信息
    "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
    "pca_cumulative_variance": np.cumsum(pca.explained_variance_ratio_).tolist(),
    
    # 轨迹范围
    "pc1_range": [pca_states[:, 0].min(), pca_states[:, 0].max()],
    "pc2_range": [pca_states[:, 1].min(), pca_states[:, 1].max()],
    "pc3_range": [pca_states[:, 2].min(), pca_states[:, 2].max()],
    
    # Hidden state 统计
    "hidden_std_mean": np.std(hidden_states, axis=0).mean(),
    "hidden_norm_mean": np.linalg.norm(hidden_states, axis=1).mean(),
}
```

### 7.2 环形性评估

#### 7.2.1 闭合度 (Closure Score)

```python
def compute_closure_score(trajectory):
    """
    计算轨迹的闭合度：终点与起点的距离 / 轨迹总长度
    值越小越闭合
    """
    start = trajectory[0]
    end = trajectory[-1]
    
    # 终点到起点的距离
    closure_dist = np.linalg.norm(end - start)
    
    # 轨迹总长度
    diffs = np.diff(trajectory, axis=0)
    total_length = np.sum(np.linalg.norm(diffs, axis=1))
    
    return closure_dist / (total_length + 1e-8)
```

#### 7.2.2 自交叉度 (Self-Intersection Density)

轨迹与自身交叉的次数，反映"弯弯扭扭"的程度。

```python
def count_self_intersections_2d(trajectory_2d, grid_resolution=50):
    """
    粗略估计 2D 轨迹的自交叉次数
    通过网格化统计同一格子被访问的次数
    """
    x_min, x_max = trajectory_2d[:, 0].min(), trajectory_2d[:, 0].max()
    y_min, y_max = trajectory_2d[:, 1].min(), trajectory_2d[:, 1].max()
    
    # 归一化到 grid
    x_norm = ((trajectory_2d[:, 0] - x_min) / (x_max - x_min + 1e-8) * (grid_resolution - 1)).astype(int)
    y_norm = ((trajectory_2d[:, 1] - y_min) / (y_max - y_min + 1e-8) * (grid_resolution - 1)).astype(int)
    
    # 统计每个格子被访问次数
    from collections import Counter
    visits = Counter(zip(x_norm, y_norm))
    
    # 被访问超过1次的格子数量
    multi_visit = sum(1 for v in visits.values() if v > 1)
    return multi_visit
```

#### 7.2.3 周期性检测 (Periodicity)

使用自相关分析检测周期性。

```python
def estimate_periodicity(trajectory_1d):
    """
    通过自相关估计周期
    返回主周期长度（如果存在）
    """
    from scipy.signal import correlate
    
    # 去均值
    centered = trajectory_1d - trajectory_1d.mean()
    
    # 自相关
    autocorr = correlate(centered, centered, mode='full')
    autocorr = autocorr[len(autocorr)//2:]  # 只取正 lag
    autocorr = autocorr / autocorr[0]  # 归一化
    
    # 找第一个峰（排除 lag=0）
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(autocorr, height=0.3)
    
    if len(peaks) > 0:
        return peaks[0]  # 估计周期
    return None
```

#### 7.2.4 收敛判断

```python
def check_convergence(trajectory, window_size=50, threshold=0.1):
    """
    判断轨迹是否收敛到稳态
    通过比较前后两个窗口的统计特性
    """
    if len(trajectory) < 2 * window_size:
        return False, None
    
    early = trajectory[:window_size]
    late = trajectory[-window_size:]
    
    # 比较均值和方差
    mean_early = early.mean(axis=0)
    mean_late = late.mean(axis=0)
    std_early = early.std(axis=0).mean()
    std_late = late.std(axis=0).mean()
    
    mean_diff = np.linalg.norm(mean_late - mean_early) / (np.linalg.norm(mean_early) + 1e-8)
    std_ratio = std_late / (std_early + 1e-8)
    
    is_converged = (mean_diff < threshold) and (0.5 < std_ratio < 2.0)
    
    return is_converged, {
        "mean_diff": mean_diff,
        "std_ratio": std_ratio,
    }
```

### 7.3 高级指标（可选）

1. **Lyapunov 指数**: 评估动力系统稳定性（已有 `/root/backup/kinematics/analysis/lyapunov_mamba/`）
2. **Fractal 维度**: 评估吸引子复杂度
3. **Recurrence Plot**: 可视化轨迹的递归结构

---

## 8. 输入输出路径管理

### 8.1 目录结构

```
/root/backup/kinematics/dev_mamba/limit_cycle_outputs/
├── {env_name}_{timestamp}/         # 每次运行创建新目录
│   ├── config.json                 # 运行配置
│   ├── metrics.json                # 所有 task 的质量指标
│   ├── data.npz                    # 原始数据（hidden_states, pca_states 等）
│   ├── trajectory_2d_seed{X}.png   # 单个 task 的 2D 轨迹图
│   ├── trajectory_3d_seed{X}.png   # 单个 task 的 3D 轨迹图
│   └── multi_task_overlay.png      # 多 task 叠加图
```

### 8.2 数据保存格式

```python
# 保存轨迹数据
np.savez(
    output_path,
    hidden_states=hidden_states,          # (N, hidden_dim)
    pca_states=pca_states,                # (N, 3)
    pca_components=pca.components_,       # (3, hidden_dim)
    pca_explained_variance=pca.explained_variance_ratio_,
    rewards=rewards,                      # (N,)
    dones=dones,                          # (N,)
    task_switches=task_switches,          # (N,)
    level_seeds=level_seeds,              # (N,) 或单值
)

# 保存配置
import json
config = {
    "model_path": model_path,
    "env_name": env_name,
    "level_seed": level_seed,
    "num_steps": num_steps,
    "keep_ratio": keep_ratio,
    "timestamp": timestamp,
    "hidden_size": args.hidden_size,
    "mamba_d_state": args.mamba_d_state,
    # ...
}
with open("config.json", "w") as f:
    json.dump(config, f, indent=2)
```

---

## 9. 问题与解决方案

### 9.1 问题：不同 Task 的 behavior 差异大

**原因**: 不同 level seed 产生的关卡布局不同，agent 需要不同的策略。

**解决方案**:
1. 按 task 分组画图，先看单个 task 的环结构
2. 使用相同颜色但不同 alpha 叠加
3. 可以尝试只选取"成功"的 episodes (reward > threshold)

### 9.2 问题：轨迹弯弯扭扭

**原因**: 
- Agent 在探索中没有收敛
- 环境复杂度高
- 采样时间不够长

**解决方案**:
1. 增加采样步数
2. 只保留更后面的部分 (e.g., 最后 10%)
3. 使用平滑滤波器 (但要注意不要破坏结构)

### 9.3 问题：有些环境不收敛

**原因**: 
- Task 太难，agent 无法解决
- 初始条件敏感

**解决方案**:
1. 记录 `check_convergence()` 结果，只分析收敛的 tasks
2. 增加 trials 数量，让 meta-learning 有更多适应时间
3. 选择"easy"模式的 tasks 进行分析

---

## 10. 实现

已创建综合脚本 `limit_cycle_analysis.py`，一个脚本完成所有功能：
- 数据收集（多 task seeds）
- PCA 降维与可视化（2D + 3D）
- 质量指标计算（闭合度、周期性等）
- 多 task 叠加图
- 结果保存（config.json, metrics.json, data.npz）

---

## 11. 命令行使用

```bash
# 基本使用（distribution_mode 自动从 checkpoint 读取）
python limit_cycle_analysis.py \
    --model_path /root/logs/ppo/meta-rl-jumper-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/saved/model_step_93323264.tar \
    --env_name jumper \
    --task_seeds "0,10,20,30,40,50,60,70,80,90" \
    --num_steps 5000

# 快速测试
python limit_cycle_analysis.py \
    --model_path /root/logs/ppo/meta-rl-jumper-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/saved/model_step_93323264.tar \
    --env_name jumper \
    --task_seeds "0,10,20" \
    --num_steps 1000
```

### 三个环境的完整运行

```bash
# Jumper
python limit_cycle_analysis.py \
    --model_path /root/logs/ppo/meta-rl-jumper-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/saved/model_step_93323264.tar \
    --env_name jumper \
    --num_steps 5000

# Heist
python limit_cycle_analysis.py \
    --model_path /root/logs/ppo/meta-rl-heist-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_85983232.tar \
    --env_name heist \
    --num_steps 5000

# Maze
python limit_cycle_analysis.py \
    --model_path /root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/saved/model_step_91619328.tar \
    --env_name maze \
    --num_steps 5000
```

### 输出文件说明

| 文件 | 说明 |
|------|------|
| `config.json` | 运行配置，包含 episode_length_stats |
| `metrics.json` | 每个 seed 的质量指标 |
| `data.npz` | 原始数据（hidden_states, pca_states 等）|
| `env_seed{X}.png` | 环境渲染图 |
| `trajectory_2d_seed{X}.png` | 2D 轨迹图（按 trial 着色）|
| `trajectory_3d_seed{X}.png` | 3D 轨迹图 |
| `multi_task_overlay.png` | 多 task 叠加图 |
| `summary.png` | 汇总图（环境图 + 轨迹）|

---

## 12. 调试建议

### 12.1 快速测试

```bash
# 用少量步数和 seeds 测试流程
python limit_cycle_analysis.py \
    --model_path <model_path> \
    --env_name jumper \
    --task_seeds "0,10" \
    --num_steps 500
```

### 12.2 检查点

1. **Hidden state 维度**：应该是 1792 (= 256 × 7 for Mamba)
2. **PCA explained variance**：前 3 个 PC 应该覆盖 ~50%
   - jumper (easy): ~49% (0.23 + 0.14 + 0.12)
3. **Episode 数量**：检查是否有足够的 episodes 完成
   - 正常情况：num_steps=5000 应该有 100-1000+ episodes
   - 如果只有 5-10 个 episodes 且都是 1000 步，检查 distribution_mode
4. **环境渲染**：确认 `env_seed{X}.png` 显示 easy 模式环境

### 12.3 常见错误

- **Episode 全部 timeout**: 检查 `distribution_mode` 是否与训练一致！
  - 模型训练用 `easy`，评估也必须用 `easy`
  - 脚本会自动从 checkpoint 读取 distribution_mode
- `weights_only=False` warning: 忽略即可
- Procgen 资源路径问题: 检查 `PROCGEN_ASSETS_ROOT` 环境变量
- CUDA OOM: 使用 `--device cpu`

### 12.4 解读结果

- **closure_score < 0.002**: 轨迹闭合度好，形成极限环
- **estimated_period ≈ episode_length**: 周期应该接近完成 task 的步数
- **episode_length_mean**: 平均 episode 长度
  - jumper (easy): 大部分 seed 在 10-90 步
  - 如果全是 1000，说明 distribution_mode 不对

---

## 附录：相关代码位置

| 功能 | 文件路径 |
|------|----------|
| **极限环分析** | `/root/backup/kinematics/dev_mamba/limit_cycle_analysis.py` |
| 环境创建 | `/root/backup/kinematics/level_replay/envs.py::make_lr_venv()` |
| Policy 定义 | `/root/backup/kinematics/level_replay/model.py::Policy` |
| Mamba 核心 | `/root/backup/kinematics/level_replay/mamba_core.py` |
| 训练主函数 | `/root/backup/kinematics/train_ppo_recurrent.py::build_recurrent_policy()` |
| 旧版 plot 脚本 | `/root/backup/kinematics/dev_mamba/plot_mamba_limit_cycle.py` |
| Meta 评估 | `/root/backup/kinematics/level_replay/ppo_eval.py::evaluate_meta()` |
| Lyapunov 分析 | `/root/backup/kinematics/analysis/lyapunov_mamba/` |
