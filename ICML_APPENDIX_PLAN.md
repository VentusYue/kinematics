# ICML Appendix 计划文档

## 1. Repo 整体架构

### 1.1 核心代码结构

```
kinematics/
├── train_ppo_recurrent.py          # Meta-RL 训练 (GRU)
├── train_ppo_recurrent_mamba.py    # Meta-RL 训练 (Mamba)
├── level_replay/
│   ├── model.py                    # Policy 网络定义 (GRU/Mamba)
│   ├── mamba_core.py               # Mamba SSM 核心实现
│   ├── envs.py                     # Procgen 环境封装
│   ├── storage.py                  # Rollout 存储
│   └── algo.py                     # PPO 算法
├── eval/
│   └── collect_meta_routes.py      # 收集行为轨迹数据
├── analysis/
│   ├── pkd_cycle_sampler.py        # PKD 极限环采样
│   ├── cca_alignment.py            # CCA 神经-行为对齐
│   ├── ridge_embedding.py          # Ridge 行为嵌入
│   ├── lyapunov_analysis.py        # Lyapunov 指数分析
│   └── plot_cca_comparison.py      # CCA 对比图绘制
└── results/                        # 实验结果输出
```

### 1.2 分析流程 Pipeline

```
A) Meta-RL 训练
   └── train_ppo_recurrent.py / train_ppo_recurrent_mamba.py
       ├── 输入: Procgen 环境 (maze, coinrun, heist, jumper, ...)
       ├── 模型: ResNet + GRU/Mamba
       └── 输出: model.tar checkpoint

B) 收集行为轨迹
   └── eval/collect_meta_routes.py
       ├── 输入: 训练好的 model.tar
       ├── 过程: 在多个 seed 上运行 adaptation + recording
       └── 输出: routes.npz
           ├── routes_obs: (N,) object array, 每个 (T, C, H, W) 观测序列
           ├── routes_actions: (N,) object array, 每个 (T,) 动作序列
           ├── routes_xy: (N,) object array, 每个 (T, 2) 位置轨迹
           └── routes_ep_len, routes_return, routes_success, ...

C) PKD 极限环采样
   └── analysis/pkd_cycle_sampler.py
       ├── 输入: model.tar + routes.npz
       ├── 过程:
       │   1. 对每条 route 采样 num_h0 个随机初始隐状态
       │   2. 循环 warmup_periods 让 RNN 状态收敛
       │   3. 检查 action consistency (模型预测 vs 真实动作)
       │   4. 选择 match_ratio >= threshold 的候选
       └── 输出: pkd_cycles.npz
           ├── cycles_hidden: (M,) object array, 每个 (T, H) 隐状态序列
           ├── cycles_route_id: 对应的 route index
           └── cycles_match_ratio: 动作一致性比例

D) CCA 神经-行为对齐
   └── analysis/cca_alignment.py
       ├── 输入: pkd_cycles.npz + routes.npz
       ├── 过程:
       │   1. 对每个 cycle 选择最佳 match_ratio 的候选
       │   2. 神经侧: mean-pool hidden states → X (N, H)
       │   3. 行为侧: ridge embedding → Y (N, 441)
       │   4. 运行 CCA 得到 canonical correlations
       └── 输出: cca_results.npz + 可视化图
           ├── correlations: (d,) CCA 相关系数
           ├── U_means, V_means: canonical variates
           └── fig5_by_*.png, cca_lollipop.png

E) Lyapunov 指数分析
   └── analysis/lyapunov_analysis.py
       ├── 输入: 训练好的模型 + 环境配置
       ├── 过程:
       │   1. 运行 adaptation phase 让模型达到极限环
       │   2. 施加微扰 (神经 + 物理)
       │   3. 计算 FTLI (Finite-Time Lyapunov Indicator)
       └── 输出: lyapunov_fig32.png
           ├── (a) FTLI 分布直方图 (trained vs random)
           └── (b) Primary LE vs perturbation ε 曲线
```

---

## 2. 核心代码详解

### 2.1 Meta-RL 训练 (`train_ppo_recurrent.py` / `train_ppo_recurrent_mamba.py`)

#### 2.1.1 网络架构

**Policy 网络结构** (from `level_replay/model.py`):

```python
Policy
├── ResNetBase (或 SmallNetBase)
│   ├── Conv layers: 3×(Conv2d + MaxPool2d + BasicBlock×2)
│   ├── FC: Linear(2048, hidden_size=256)
│   └── Recurrent Core:
│       ├── GRU: nn.GRU(hidden_size, hidden_size)
│       └── Mamba: MambaStack(d_model=hidden_size, d_state, d_conv, n_layers)
├── Critic: Linear(hidden_size, 1)
└── Dist: Categorical(hidden_size, num_actions=15)
```

**Mamba SSM 状态维度**:
- GRU: `recurrent_state_size = hidden_size` (256)
- Mamba: `recurrent_state_size = n_layers * hidden_size * (d_state + d_conv - 1)`
  - 默认参数: `1 * 256 * (4 + 4 - 1) = 1792`

#### 2.1.2 Meta-RL 训练设置

```python
# Meta-RL 配置
meta_rl = True
meta_trials_per_task = 7        # 每个 task 的 trial 数
meta_eval_trials_per_task = 10  # 评估时的 trial 数

# 关键参数
num_train_seeds = 100           # 训练 task 数量
num_test_seeds = 100            # 测试 task 数量
num_env_steps = 100_000_000     # 总环境步数
num_processes = 64              # 并行环境数
hidden_size = 256               # 隐状态维度
```

#### 2.1.3 训练输出

- `model.tar`: 包含 `model_state_dict` 和 `args`
- `rnn_traces/`: 可选的 RNN 轨迹 dump (用于离线分析)
- WandB 日志: 训练曲线, 评估 return, RNN hidden norm 等

### 2.2 行为轨迹收集 (`eval/collect_meta_routes.py`)

#### 2.2.1 收集策略

```python
# 目标: 收集成功的适应轨迹
num_tasks = 200                 # 目标成功轨迹数
adapt_episodes = 5              # 适应阶段 episode 数
record_episodes = 2             # 记录阶段 episode 数
max_steps = 512                 # 每 episode 最大步数
require_success = True          # 只保留成功轨迹

# 速度优化
batch_completion_threshold = 0.9  # 90% 完成时不等待最慢的
early_abort = True               # 适应失败时提前终止
```

#### 2.2.2 输出数据格式

```python
# routes.npz 结构
routes_seed: (N,) int64          # task seed
routes_obs: (N,) object array    # 每个 (T, C, H, W) float16 观测
routes_actions: (N,) object      # 每个 (T,) int64 动作
routes_xy: (N,) object           # 每个 (T, 2) float32 位置轨迹
routes_rewards: (N,) object      # 每个 (T,) float32 奖励
routes_ep_len: (N,) int64        # episode 长度
routes_return: (N,) float32      # episode return
routes_success: (N,) bool        # 是否成功
meta: dict                       # 元信息
```

### 2.3 PKD 极限环采样 (`analysis/pkd_cycle_sampler.py`)

#### 2.3.1 算法核心思想

PKD (Policy-Kinematic Decomposition) 采样的目标是找到 RNN 的**吸引极限环**:

1. **随机初始化**: 对每条 route 采样多个随机 h₀
2. **循环迭代**: 重复播放 route 的观测序列,让 RNN 状态收敛
3. **一致性检验**: 检查收敛后的动作输出是否与真实动作一致
4. **选择最佳**: 选择 match_ratio 最高的候选

```python
# 参数
num_h0 = 20                     # 每条 route 采样的初始状态数
warmup_periods = 8              # 预热周期数
sample_periods = 2              # 采样周期数 (用于检查收敛)
ac_match_thresh = 0.95          # 动作一致性阈值
```

#### 2.3.2 批处理优化

```python
def process_route_batch(...):
    # 1. 按 sequence length 分组批处理
    # 2. 并行前向传播: (M*N, H) 其中 M=routes, N=h0_samples
    # 3. 使用 AMP (Automatic Mixed Precision) 加速
    # 4. 一次性计算所有候选的 match_ratio
```

### 2.4 CCA 神经-行为对齐 (`analysis/cca_alignment.py`)

#### 2.4.1 数据准备

**神经侧 (X)**:
```python
# 对每个 cycle 的 hidden states 做 mean pooling
X = [mean(cycles_hidden[i], axis=0) for i in selected_indices]
# X.shape = (N_cycles, hidden_size)
```

**行为侧 (Y)**:
```python
# 使用 ridge embedding 将轨迹转为 441 维向量
def build_ridge_vector(path, grid_size=21, radius_scale=0.6):
    # 1. 将路径对齐到原点
    # 2. 归一化到 grid 单位
    # 3. 对每个点构建 radiance field
    # 4. 取 max/sum 聚合
    # 5. 展平为 441 维向量
    
Y = [build_ridge_vector(routes_xy[route_id]) for route_id in cycle_route_ids]
# Y.shape = (N_cycles, 441)
```

#### 2.4.2 CCA 计算

```python
def canoncorr(X, Y, fullReturn=True):
    # 1. 标准化: X, Y 零均值单位方差
    # 2. QR 分解: Q1, T11, perm1 = qr(X)
    # 3. SVD: L, D, M = svd(Q1.T @ Q2)
    # 4. 求解系数: A = solve_triangular(T11, L)
    # 5. 返回: 相关系数 r, canonical variates U, V
```

#### 2.4.3 度量指标

行为特征 (用于可视化着色):
- **Length**: episode 长度
- **Displacement**: 终点位移 ||p_T||
- **Angle**: 终点方向 arctan2(p_T.y, p_T.x)
- **Curvature**: 平均转向角 (0=直线, π=高度弯曲)
- **coverage_ratio**: 覆盖格子数 / T
- **loopiness**: 1 - coverage_ratio
- **turn_rate**: 方向变化频率
- **Rg**: 回转半径 (空间分布)
- **r_max**: 最远距离
- **tortuosity**: 路径长度 / r_max
- **action_entropy**: 动作分布熵

### 2.5 Lyapunov 指数分析 (`analysis/lyapunov_analysis.py`)

#### 2.5.1 分析目标

验证训练后的 RNN 形成了**稳定的吸引极限环** (negative Lyapunov exponent):
- **训练模型**: 应该表现出收缩动力学 (λ < 0)
- **随机模型**: 应该表现出扩张/混沌动力学 (λ > 0)

#### 2.5.2 实验协议

```python
# 1. Adaptation Phase
#    - 运行 adapt_steps=500 步
#    - 让 RNN 状态收敛到极限环

# 2. Perturbation
#    - 神经扰动: h' = h + ε_h * noise, ε_h = 0.1
#    - 物理扰动: (x', y') = (x, y) + ε_xy * (±1, 0 or 0, ±1)

# 3. Paired Trajectories
#    - 运行 run_steps=100 步
#    - 计算 HDS 距离: δ_t = ||[(h-h')/0.1; (q-q')/1]||_2

# 4. FTLI Calculation
#    λ_FTLI = (1/K) Σ log(δ_{t+1}/δ_t)
```

#### 2.5.3 输出图表

- **(a) FTLI 分布直方图**: 训练 vs 随机模型
- **(b) LE vs ε 曲线**: Lyapunov 指数随扰动幅度变化

---

## 3. 实验结果汇总

### 3.1 支持的环境和模型

| 环境 | 模型 | 算法 | 备注 |
|------|------|------|------|
| maze | GRU | PPO | 主要测试环境 |
| maze | GRU | ES | 进化策略对比 |
| coinrun | GRU | PPO | CCA 验证 |
| jumper | GRU | PPO | CCA 验证 |
| heist | Mamba | PPO | SSM 对比 |
| jumper | Mamba | PPO | SSM 对比 |

### 3.2 关键实验参数

```python
# 训练参数
hidden_size = 256
num_train_seeds = 100
num_env_steps = 100M (1e8)
meta_trials_per_task = 7

# PKD 采样参数
num_h0 = 20-50
warmup_periods = 8
ac_match_thresh = 0.95

# CCA 参数
ridge_grid_size = 21
ridge_radius_scale = 0.6
global_scale_quantile = 0.95
```

---

## 4. ICML Appendix 建议结构

参考 ICLR 2023 论文格式,建议以下 appendix 结构:

### Appendix A: Experimental Setup

#### A.1 Training Details
- 网络架构详细描述 (ResNet + GRU/Mamba)
- 超参数表格 (PPO 参数, 学习率, batch size 等)
- 训练资源 (GPU, 训练时间)

#### A.2 Environment Details
- Procgen 环境配置
- Meta-RL task 分布设置
- 观测空间和动作空间

#### A.3 Mamba Architecture
- MambaStack 实现细节
- 状态维度计算: `n_layers * hidden_size * (d_state + d_conv - 1)`
- 与 GRU 的对比

### Appendix B: Data Collection Pipeline

#### B.1 Trajectory Collection
- collect_meta_routes.py 算法描述
- 成功轨迹筛选标准
- XY 坐标提取方法 (procgen state)

#### B.2 PKD Cycle Sampling
- 算法伪代码
- 收敛性诊断
- match_ratio 分布统计

### Appendix C: CCA Analysis Details

#### C.1 Ridge Embedding
- 数学定义: radiance field 构建
- 归一化方法: global grid-unit + scale

```latex
\text{ridge}(p) = \max_{t} \left[ \frac{r - d(p, p_t)}{r} \cdot (10 - 0) + 0 \right]^+
```

#### C.2 CCA Implementation
- 数值稳定性: QR + SVD 方法
- 预处理: 去常数列, 小噪声注入, full PCA

#### C.3 Behavior Metrics
- 各度量指标的数学定义
- 与 canonical modes 的关系

### Appendix D: Lyapunov Analysis

#### D.1 Protocol
- Adaptation phase 描述
- Perturbation 方法 (神经 + 物理)
- FTLI 计算公式

#### D.2 Random Model Baseline
- 随机权重初始化方法
- 为什么需要 larger weight scale

#### D.3 Additional Results
- 不同环境的 FTLI 分布
- ε vs λ 曲线的 critical point

### Appendix E: Additional Experimental Results

#### E.1 Training Curves
- 多种环境的训练曲线
- GRU vs Mamba 对比

#### E.2 CCA Correlation Comparison
- 多环境/多模型的 CCA lollipop 图
- 与随机控制组的对比

#### E.3 Ablation Studies
- PKD 参数敏感性 (num_h0, warmup_periods)
- Ridge embedding 参数 (grid_size, radius_scale)

### Appendix F: Code and Reproducibility

#### F.1 Code Availability
- GitHub 仓库链接
- 主要脚本说明

#### F.2 Compute Requirements
- GPU 型号和显存需求
- 典型运行时间

---

## 5. 建议的 LaTeX 代码片段

### 5.1 算法伪代码 (PKD Sampling)

```latex
\begin{algorithm}
\caption{PKD Limit Cycle Sampling}
\begin{algorithmic}[1]
\REQUIRE Routes $\mathcal{R} = \{(o_t, a_t)\}_{t=1}^T$, Model $\pi_\theta$
\ENSURE Limit cycles $\mathcal{C}$
\FOR{each route $r \in \mathcal{R}$}
    \FOR{$i = 1$ to $N_{h_0}$}
        \STATE Sample $h_0^{(i)} \sim \mathcal{N}(0, I)$
        \STATE $h \gets h_0^{(i)}$
        \FOR{$k = 1$ to $K_{warmup}$}
            \FOR{$t = 1$ to $T$}
                \STATE $h \gets \text{RNN}(h, o_t)$
            \ENDFOR
        \ENDFOR
        \STATE Record $\{h_t\}_{t=1}^T$ over final period
        \STATE Compute $\hat{a}_t = \arg\max \pi_\theta(h_t)$
        \STATE $\text{match\_ratio} \gets \frac{1}{T}\sum_t \mathbf{1}[\hat{a}_t = a_t]$
    \ENDFOR
    \STATE Select best candidate with highest match\_ratio
\ENDFOR
\RETURN $\mathcal{C}$
\end{algorithmic}
\end{algorithm}
```

### 5.2 表格模板 (训练超参)

```latex
\begin{table}[h]
\centering
\caption{Training Hyperparameters}
\begin{tabular}{lcc}
\toprule
Parameter & GRU & Mamba \\
\midrule
Hidden size & 256 & 256 \\
Recurrent state size & 256 & 1792 \\
Learning rate & $5 \times 10^{-4}$ & $5 \times 10^{-4}$ \\
PPO clip & 0.2 & 0.2 \\
Entropy coef & 0.01 & 0.01 \\
Num processes & 64 & 64 \\
Num env steps & $10^8$ & $10^8$ \\
\midrule
Mamba d\_state & - & 4 \\
Mamba d\_conv & - & 4 \\
Mamba n\_layers & - & 1 \\
\bottomrule
\end{tabular}
\end{table}
```

### 5.3 图表引用示例

```latex
\begin{figure}[t]
    \centering
    \begin{subfigure}[b]{0.48\textwidth}
        \includegraphics[width=\textwidth]{figs/cca_lollipop.png}
        \caption{CCA correlation spectrum}
    \end{subfigure}
    \begin{subfigure}[b]{0.48\textwidth}
        \includegraphics[width=\textwidth]{figs/fig5_by_length.png}
        \caption{Neural-behavior alignment}
    \end{subfigure}
    \caption{CCA analysis results. (a) Top 10 canonical correlations 
    showing strong neural-behavior alignment. (b) Cycle-level 
    alignment colored by episode length.}
\end{figure}
```

---

## 6. Grokking 论文 Appendix 风格分析

### 6.1 Grokking Appendix 结构特点

参考 ICLR 2023 Grokking 论文 (Section 7-11)，其 appendix 具有以下特征：

| Section | 内容类型 | 对应我们的内容 |
|---------|---------|---------------|
| §7 Mathematical Structure | 完整的数学符号定义 + 模型方程 | §A Proof of Stability |
| §7.1 Empirical Model Simplifications | 经验观察 + ablation 数值 | 需要添加：经验验证 |
| §8 Why use X? | 核心设计选择的理论解释 | §C Hybrid Dynamical Systems |
| §9.1 Further analysis of specific run | 针对 mainline 模型的深入分析 | §G CCA Aligned Structures |
| §9.2 Additional results from different runs | 不同 random seeds 的验证 | **缺失** |
| §9.2.1 Different architectures | 架构消融 (1-layer vs 2-layer) | **缺失**：GRU vs Mamba 对比 |
| §10 Additional results on grokking | 进一步的现象分析 | **缺失**：稳定性额外分析 |
| §10.1 Regularization and limited data | 控制变量实验 | §H Control Experiment (部分) |
| §11 Further speculations | 理论推测和讨论 | 可选添加 |

### 6.2 Grokking Appendix 写作模式

**模式 1: 定量验证表格**
```
每个 experiment 都有:
- Test Loss / Accuracy 数值
- Fraction of Variance Explained (FVE) 
- 多 random seeds 的 mean ± std
```

**模式 2: 多 subfigure 可视化**
```
每个现象分析都有:
- 多个 seeds/settings 的子图对比
- 统一的 caption 解释趋势
- 定量指标标注在图上
```

**模式 3: Ablation 表格**
```
| Setting | Metric 1 | Metric 2 | Metric 3 |
|---------|----------|----------|----------|
| Baseline| X.XX     | X.XX     | X.XX     |
| Variant1| X.XX     | X.XX     | X.XX     |
```

---

## 7. 现有 appendix.tex 与目标的 Gap 分析

### 7.1 现有结构 (✓ 表示已有)

```
appendix.tex 现有章节:
├── §A Proof of Stability and Limit Cycles     ✓ 完整
├── §B Experiment Setup                        ✓ 框架完整，缺超参数表
│   ├── B.1 Open-Ended Maze Navigation         ✓ 
│   └── B.2 High-Dimensional Visual Control    ✓ 
├── §C Hybrid Dynamical Systems                ✓ 完整
├── §D Action-Consistency Filter (ACF)         ✓ 完整
├── §E Behavioral Embedding (BPF)              ✓ 完整
├── §F Relating via CCA                        ✓ 算法完整
├── §G CCA Aligned Structures                  ✓ 需要更多数据
└── §H Control Experiment                      ✓ 需要更多数据
```

### 7.2 缺失的关键内容

| 缺失内容 | 重要性 | 对应代码 | 补充优先级 |
|---------|--------|---------|-----------|
| **Lyapunov 分析 Section** | 🔴 核心 | `lyapunov_analysis.py` | P0 |
| 超参数完整表格 | 🔴 核心 | `train_ppo_recurrent.py` args | P0 |
| PKD Cycle Sampler 算法 | 🔴 核心 | `pkd_cycle_sampler.py` | P0 |
| 多 random seeds 结果 | 🟡 重要 | 需要运行实验 | P1 |
| GRU vs Mamba 架构对比 | 🟡 重要 | 已有代码支持 | P1 |
| 训练曲线 | 🟡 重要 | WandB logs | P1 |
| PKD 参数消融 | 🟢 补充 | 需要运行实验 | P2 |
| Ridge embedding 消融 | 🟢 补充 | 需要运行实验 | P2 |
| 失败案例分析 | 🟢 补充 | routes with low match_ratio | P2 |

---

## 8. 详细 TODO 列表

### 8.0 新增 Section: Lyapunov Analysis [P0 - 最高优先级]

**位置**: 在 §H Control Experiment 之后，或作为独立的新 Section

**需要添加的内容**:

```markdown
[ ] 8.0.1 添加 Section: Lyapunov Stability Analysis
    - 分析目标说明：验证 trained RNN 形成稳定吸引子
    - FTLI (Finite-Time Lyapunov Indicator) 定义
    
[ ] 8.0.2 添加 Protocol 描述
    - Adaptation Phase: 让 RNN 达到极限环 (adapt_steps=500)
    - Perturbation: 神经扰动 ε_h + 物理扰动 ε_xy
    - Paired Trajectories: 平行跑两条轨迹
    - FTLI 计算公式:
      λ_FTLI = (1/K) Σ log(δ_{t+1}/δ_t)
    
[ ] 8.0.3 添加 HDS Distance 定义
    - δ_t = ||[(h-h')/σ_h; (q-q')/σ_q]||_2
    - 解释为什么要组合神经 + 物理距离

[ ] 8.0.4 添加 Random Model Baseline 描述
    - 为什么要用 larger weight scale (inducing chaos)
    - 预期：trained λ < 0, random λ > 0

[ ] 8.0.5 添加 Figure: FTLI Distribution
    - (a) Histogram: Trained vs Random
    - (b) LE vs ε curve

[ ] 8.0.6 添加 Table: Lyapunov Results
    | Model | Mean FTLI | Std | % Negative |
    |-------|-----------|-----|------------|
    | Trained GRU | -X.XX | X.XX | XX% |
    | Random GRU  | +X.XX | X.XX | XX% |
```

### 8.1 补充 Section B: Experiment Setup [P0]

```markdown
[ ] 8.1.1 添加 Table: Training Hyperparameters (完整版)
    参考 Grokking Table 1 格式，包含:
    - Network: hidden_size, encoder_type, recurrent_type
    - PPO: lr, clip_param, entropy_coef, value_loss_coef, gamma, gae_lambda
    - Meta-RL: meta_trials_per_task, num_train_seeds, num_test_seeds
    - Training: num_env_steps, num_processes, num_steps
    - Mamba-specific: d_state, d_conv, n_layers, dt_min, dt_max

[ ] 8.1.2 添加 Table: Environment Details
    | Environment | Obs Shape | Action Space | Reward Structure |
    |-------------|-----------|--------------|------------------|
    | Maze (ES)   | 3×3 local | 4 (UDLR)     | -path_length     |
    | CoinRun     | 64×64×3   | 15           | sparse (+10)     |
    | ...

[ ] 8.1.3 添加 Compute Resources
    - GPU 型号 (A100/V100)
    - 训练时间 per 100M steps
    - 总 GPU hours
```

### 8.2 新增 Section: PKD Cycle Sampling [P0]

**位置**: 在 §D ACF 之前（ACF 是 PKD 的后处理）

```markdown
[ ] 8.2.1 添加 Section: Periodically-Kicked Drive (PKD)
    - 物理直觉：周期性输入驱动 RNN 到极限环
    - 与 stroboscopic map 的关系

[ ] 8.2.2 添加 Algorithm: PKD Limit Cycle Sampling
    (使用 ICML_APPENDIX_PLAN.md §5.1 的伪代码)

[ ] 8.2.3 添加 Convergence Diagnostics
    - Closure Error: δ = ||h_T - h_0||_2 分布
    - 典型值: ~10^{-5} for converged cycles

[ ] 8.2.4 添加 Table: PKD Sampling Parameters
    | Parameter | Value | Description |
    |-----------|-------|-------------|
    | num_h0    | 20    | Initial states per route |
    | warmup_periods | 8 | Warmup iterations |
    | ac_match_thresh | 0.95 | Action consistency threshold |

[ ] 8.2.5 添加 Figure: match_ratio Distribution
    - Histogram showing distribution of action consistency
    - Annotation: "XX% cycles have match_ratio > 0.95"
```

### 8.3 补充 Section G: CCA Aligned Structures [P1]

```markdown
[ ] 8.3.1 添加 Table: CCA Correlation Summary
    参考 Grokking Table 5 格式:
    | Setting | CC1 | CC2 | CC3 | ... | CC10 | Avg Top-10 |
    |---------|-----|-----|-----|-----|------|------------|
    | Maze-GRU | 0.XX | ... |
    | Maze-Mamba | 0.XX | ... |
    | CoinRun-GRU | ... |
    | Random Control | ... |

[ ] 8.3.2 补充 Figure 数据
    - 确保 20,000 samples 的说明有实验支撑
    - 添加 error bars 或 confidence intervals
```

### 8.4 新增 Section: Architecture Comparison [P1]

**位置**: 作为 Additional Results 的子节

```markdown
[ ] 8.4.1 添加 Section: GRU vs Mamba Comparison
    - 训练曲线对比 (return over steps)
    - CCA correlation spectrum 对比
    - 隐状态维度差异说明

[ ] 8.4.2 添加 Table: Architecture Ablation
    | Architecture | Hidden Dim | State Size | CC Top-10 | Train Time |
    |--------------|------------|------------|-----------|------------|
    | GRU-256      | 256        | 256        | 0.XX      | XX hrs     |
    | Mamba-256    | 256        | 1792       | 0.XX      | XX hrs     |
```

### 8.5 新增 Section: Additional Seeds Verification [P1]

**位置**: 在 §G 之后

```markdown
[ ] 8.5.1 添加 Multi-seed Verification
    参考 Grokking §9.2.1:
    - 3-5 个 random seeds 的训练
    - CCA results 的 mean ± std
    - 验证结论的 robustness

[ ] 8.5.2 添加 Figure: Multi-seed CCA Comparison
    类似 Grokking Fig 14-15:
    - 多个 subfigure 并排
    - 统一 caption
```

### 8.6 补充 Section H: Control Experiment [P1]

```markdown
[ ] 8.6.1 扩展 Random Control 结果
    当前: 10,000 samples
    目标: 与 trained agent 同样的 20,000 samples
    
[ ] 8.6.2 添加 Additional Control: Shuffled Actions
    - 打乱 action sequence 但保留 observations
    - 预期: 破坏 action consistency

[ ] 8.6.3 添加 Table: Control Experiment Summary
    | Control Type | CC Top-3 | CC Top-10 | Description |
    |--------------|----------|-----------|-------------|
    | Random Weights | 0.XX | 0.XX | Action-constrained pseudo |
    | Shuffled Actions | 0.XX | 0.XX | Temporal mismatch |
    | Trained Agent | 0.XX | 0.XX | Full model |
```

### 8.7 新增 Section: Ablation Studies [P2]

```markdown
[ ] 8.7.1 PKD Parameter Sensitivity
    - num_h0: [10, 20, 50, 100]
    - warmup_periods: [4, 8, 16]
    - 对 yield rate 和 match_ratio 的影响

[ ] 8.7.2 Ridge Embedding Sensitivity  
    - grid_size: [11, 21, 31]
    - radius_scale: [0.4, 0.6, 0.8]
    - 对 CCA correlations 的影响

[ ] 8.7.3 Hidden Size Scaling
    - hidden_size: [64, 128, 256, 512]
    - 对 CCA alignment 的影响
```

### 8.8 新增 Section: Training Dynamics [P2]

```markdown
[ ] 8.8.1 添加 Training Curves
    - Figure: Return vs Environment Steps (multi-env)
    - Figure: Hidden State Norm over Training
    
[ ] 8.8.2 添加 Adaptation Dynamics
    - Figure: Return per trial within meta-episode
    - 显示 "learning to learn" 的效果
```

### 8.9 格式和细节完善 [P2]

```markdown
[ ] 8.9.1 检查所有 Figure captions
    - 确保每个 caption 都解释 "what to look for"
    - 添加定量数字 (如 "correlation > 0.7 for 10+ dims")

[ ] 8.9.2 检查数学符号一致性
    - h_t vs \mathbf{h}_t
    - 确保与 main text 一致

[ ] 8.9.3 添加 cross-references
    - "As shown in Appendix X..."
    - "Following the notation of Section Y..."
```

---

## 9. 实现顺序建议

### Phase 1: 核心内容补全 (P0)
1. 添加 Lyapunov Analysis Section
2. 添加完整的超参数表格
3. 添加 PKD Cycle Sampling 算法描述

### Phase 2: 验证实验 (P1)
4. 补充 multi-seed 验证结果
5. 添加 GRU vs Mamba 对比
6. 扩展 Control Experiment

### Phase 3: 完善细节 (P2)
7. 添加 ablation studies
8. 添加 training curves
9. 格式和 caption 完善

---

## 10. 需要运行的实验

### 10.1 已有数据 (直接使用)
- [ ] 从 WandB 导出训练曲线
- [ ] 从现有 npz 提取 CCA 数值
- [ ] 从现有 Lyapunov 脚本输出提取数据

### 10.2 需要新运行的实验
- [ ] Multi-seed training (3-5 seeds per setting)
- [ ] PKD ablation (不同参数配置)
- [ ] Ridge embedding ablation
- [ ] Control: shuffled actions baseline

---

## 11. 待补充内容 (原有，更新为 Checklist)

### 11.1 实验数据
- [ ] 具体的 CCA 相关系数数值表格
- [ ] 训练曲线截图 (from WandB)
- [ ] Lyapunov 分析数值结果
- [ ] PKD yield rate 和 match_ratio 统计

### 11.2 图表
- [ ] 网络架构示意图 (ResNet + GRU/Mamba)
- [ ] Pipeline 流程图 (训练 → 收集 → PKD → CCA)
- [ ] Ridge embedding 可视化示例
- [ ] FTLI 分布直方图

### 11.3 消融实验
- [ ] 不同 hidden_size 的影响
- [ ] 不同 num_h0 的 PKD 采样质量
- [ ] Ridge embedding 参数敏感性
- [ ] 不同 warmup_periods 的收敛速度

---

## 7. 文件路径索引

| 功能 | 文件路径 |
|------|----------|
| GRU 训练 | `train_ppo_recurrent.py` |
| Mamba 训练 | `train_ppo_recurrent_mamba.py` |
| Policy 网络 | `level_replay/model.py` |
| Mamba 核心 | `level_replay/mamba_core.py` |
| 轨迹收集 | `eval/collect_meta_routes.py` |
| PKD 采样 | `analysis/pkd_cycle_sampler.py` |
| CCA 对齐 | `analysis/cca_alignment.py` |
| Ridge 嵌入 | `analysis/ridge_embedding.py` |
| Lyapunov | `analysis/lyapunov_analysis.py` |
| CCA 对比图 | `analysis/plot_cca_comparison.py` |

---

*文档生成时间: 2026-01-28*
