# Limit Cycle Analysis for Meta-RL RNN Policies

## 目标 (Goal)

通过实证结果（图像）证明，通过 meta-RL (RL²) 训练的 recurrent policy，会在 neural state space 中形成稳定的极限环 (limit cycle)，即形成稳定的回路结构。

**科学假设**: 当 RNN policy 在固定任务上完成多次 trial 后，其 hidden state 轨迹会收敛到一个周期性的吸引子（limit cycle），这反映了 policy 学会了稳定的行为模式。

---

## 核心方法：两步分析流程

### 概述

分析分为两步：

1. **Step 1: 筛选 (Screening)** - 运行多个 seed，找到形态最好的 limit cycle
2. **Step 2: 扰动可视化 (Perturbation Visualization)** - 对最好的 seed 添加中间 loop 扰动，生成最终图像

### 为什么需要扰动？

在 meta-RL 中，如果 policy 学到了稳定的行为，每个 loop（trial）的轨迹会几乎**完全重合**。这虽然证明了周期性，但在可视化上会显示为单一的线条，难以直观展示"极限环"的概念。

**扰动的目的**是产生不重合但又不太偏离的平行轨迹，更好地展示极限环的形态。

### 扰动方法详解（中间 Loop 扰动）

**核心方法：在轨迹运行过程中，在特定 loop 的开始时刻添加扰动**

例如，一条轨迹有 10 个 loops（即完成 10 个 trials），我们可以在第 3 和第 8 个 loop 的开始时，给 hidden state 添加随机噪声：

```
Loop 0: h → ... → h_end0 (clean)
Loop 1: h → ... → h_end1 (clean)
Loop 2: h → ... → h_end2 (clean)
Loop 3: h + noise → h' → ... → h_end3 (PERTURBED) ← 在这里加扰动
Loop 4: h → ... → h_end4 (converging back)
...
Loop 7: h → ... → h_end7 (clean)
Loop 8: h + noise → h' → ... → h_end8 (PERTURBED) ← 在这里加扰动
Loop 9: h → ... → h_end9 (converging back)
```

**这种方法的优势**：
1. **可视化清晰**：扰动后的 loop 会明显偏离原来的轨迹，形成"平行线"
2. **收敛特性**：因为极限环是稳定的吸引子，偏离的轨迹会慢慢收敛回来
3. **科学意义**：展示了极限环的稳定性和吸引特性
4. **不重合但不偏离太远**：正是用户想要的效果

---

## Step 1: 筛选 (Screening)

### 目标

找到"形态最好"的 limit cycle，具体标准：

1. **Loop 数量多** - 相同 `max_steps` 下，完成更多 loops 说明行为稳定
2. **重合度高** - 各 loop 轨迹高度重合（在 PCA 空间）
3. **形状好** - 接近四边形，没有太多大幅度转角
4. **一致性好** - 各 loop 长度一致

### 质量评分

```python
# 评分公式（越低越好）
combined_score = (
    overlap_score * 1.0 +      # 重合度得分
    consistency_score * 0.5 +  # 一致性得分（loop 长度方差）
    shape_score * 0.3 +        # 形状得分
    (0 if is_cycle else 10)    # 无周期惩罚
)
```

### 运行命令

```bash
cd /root/backup/kinematics/dev_rnn
conda activate ede

# 筛选 20 个 seed
python analyze_limit_cycle.py --step screen --env_name coinrun --num_seeds 20

# 筛选所有环境
python analyze_limit_cycle.py --step screen --env_name all --num_seeds 20
```

### 输出

- `{env}/trajectories/seed_X_data.npz` - 原始数据（hidden states, PCA轨迹等）
- `{env}/plots/seed_X_debug.png` - debug 图（各 loop 不同颜色）
- `{env}/screen_results.json` - 筛选结果（按质量排序）
- `{env}/env_stats.json` - **环境统计**（包含 episode 长度等）

### 统计输出示例

```
[Episode Length Statistics] (single episode = one trial)
  Total episodes collected: 200
  Min:        12 steps
  Max:       156 steps
  Mean:      45.3 steps
  Std:       23.1 steps
  Median:    38.0 steps
  P10:       18.0 steps
  P90:       82.0 steps

[Loops per Seed]
  Min:  6
  Max:  83
  Mean: 22.1
```

---

## Step 2: 扰动可视化 (Perturbation Visualization)

### 目标

对筛选出的最好 seed，在中间 loop 添加扰动，生成最终可视化图像。

### 运行命令

```bash
cd /root/backup/kinematics/dev_rnn
conda activate ede

# 自动使用筛选的 top 5 seed
python analyze_limit_cycle.py --step visualize --env_name coinrun --top_k 5

# 指定特定 seed
python analyze_limit_cycle.py --step visualize --env_name coinrun --seeds 3 4 8

# 调整扰动参数
python analyze_limit_cycle.py --step visualize --env_name coinrun \
    --num_perturb_loops 3 \    # 在 3 个随机 loop 添加扰动
    --perturb_scale 1.5        # 扰动强度
```

### 输出

每个 seed 生成 4 张图：

| 文件名 | 说明 |
|--------|------|
| `seed_X_clean.png` | 无扰动版本（所有 loop 重合，蓝色） |
| `seed_X_comparison.png` | Clean (蓝) vs Perturbed (红)，标记扰动点 |
| `seed_X_overlay.png` | **最终图像**：Clean + 扰动 loops 叠加 |
| `seed_X_perturbed_detail.png` | 只显示被扰动的 loop 的详细对比 |

另外生成：
- `summary_top_seeds.png` - 所有 top seed 的汇总网格

---

## 一键运行（两步合并）

```bash
# 同时运行筛选和可视化
python analyze_limit_cycle.py --step both --env_name coinrun --num_seeds 20 --top_k 5
```

---

## 参数说明

### 筛选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--seed_start` | 0 | 起始 seed |
| `--num_seeds` | 20 | 要筛选的 seed 数量 |
| `--max_steps` | 1000 | 每个 seed 收集的最大步数（100%轨迹都会画） |

### 可视化参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--top_k` | 5 | 使用筛选结果的前 K 个 seed |
| `--seeds` | None | 指定具体 seed（覆盖 top_k） |
| `--num_perturb_loops` | 2 | 要添加扰动的 loop 数量 |
| `--perturb_scale` | 1.0 | 扰动噪声强度（高斯噪声标准差） |

### 扰动强度选择建议

| perturb_scale | 效果 | 适用场景 |
|---------------|------|----------|
| 0.5 | 轻微偏移 | 展示轨迹稳定性 |
| 1.0 | 适中偏移 | **默认推荐** |
| 2.0 | 明显偏移 | 更清晰的分离线条 |
| 3.0+ | 较大偏移 | 强调收敛特性 |

**注意**: 因为极限环是稳定的吸引子，扰动后的轨迹会逐渐收敛回原来的极限环。这正是极限环稳定性的体现。

---

## 文件结构

```
/root/backup/kinematics/dev_rnn/
├── analyze_limit_cycle.py        # 主分析脚本
├── LIMIT_CYCLE_ANALYSIS.md       # 本文档
│
└── limit_cycle_results/          # 输出目录
    ├── coinrun/
    │   ├── env_frames/           # 环境初始帧
    │   │   ├── seed_0.png
    │   │   └── seed_1.png
    │   ├── trajectories/         # 数据文件
    │   │   ├── seed_0_data.npz       # 原始数据
    │   │   └── seed_0_perturbed.npz  # 扰动数据
    │   ├── plots/                # 可视化图像
    │   │   ├── seed_0_debug.png          # debug 图
    │   │   ├── seed_0_clean.png          # 无扰动
    │   │   ├── seed_0_comparison.png     # 对比图
    │   │   ├── seed_0_overlay.png        # 最终图像
    │   │   ├── seed_0_perturbed_detail.png # 详细对比
    │   │   └── summary_top_seeds.png     # 汇总
    │   ├── screen_results.json   # 筛选结果
    │   └── env_stats.json        # 环境统计
    │
    ├── heist/
    ├── maze/
    └── ...
```

---

## 可用的训练模型

所有模型均使用 meta-RL (RL²) 训练，`hidden_size=256`，`arch=impala`，`recurrent_type=rnn`。

| 环境 | ckpt 路径 |
|------|----------|
| `coinrun` | `/root/logs/ppo/meta-rl-coinrun-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_193331200.tar` |
| `heist` | `/root/logs/ppo/meta-rl-heist-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199753728.tar` |
| `jumper` | `/root/logs/ppo/meta-rl-jumper-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_191758336.tar` |
| `maze` | `/root/logs/ppo/meta-rl-maze-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_198967296.tar` |
| `caveflyer` | `/root/logs/ppo/meta-rl-caveflyer-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199884800.tar` |
| `bossfight` | `/root/logs/ppo/meta-rl-bossfight-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_167903232.tar` |

---

## Episode 长度统计汇总

**注**: 单个 episode = 一个 trial = 完成一次任务

| 环境 | Min | Max | Mean | Median | P10 | P90 | Total Episodes | Loops/Seed |
|------|-----|-----|------|--------|-----|-----|----------------|------------|
| **heist** | 3 | 128 | 20.9 | 14 | 3 | 53 | 935 | 46.8 |
| **coinrun** | 19 | 120 | 39.7 | 27 | 19 | 82 | 492 | 24.6 |
| **caveflyer** | 1 | 1000 | 20.1 | 6 | 1 | 45 | 968 | 48.4 |
| **maze** | 1 | 43 | 6.6 | 3 | 1 | 22 | 3008 | 150.4 |
| **jumper** | 1 | 46 | 2.6 | 1 | 1 | 8 | 7781 | 389.1 |
| **bossfight** | 63 | 1000 | 268.6 | 215 | 63 | 495 | 60 | 3.0 |

---

## 环境推荐

| 环境 | 推荐度 | 原因 |
|------|--------|------|
| **heist** | ⭐⭐⭐ | 中等 episode 长度 (~20 steps)，cycle 稳定，100% seeds 有 cycle |
| **coinrun** | ⭐⭐⭐ | 稳定的 episode 长度 (~40 steps)，100% seeds 有 cycle |
| **caveflyer** | ⭐⭐ | 短 episode，但有些很长（max=1000） |
| **maze** | ⭐⭐ | 非常短 episode (~6 steps)，loops 很多 |
| **jumper** | ⭐ | 极短 episode (~3 steps)，太快完成 |
| **bossfight** | ⭐ | 太长 (~270 steps)，loops 太少（平均只有 3 个） |

---

## 建议的 num_steps 设置

根据 episode 长度，建议 `num_steps` 设置：

| 环境 | 建议 num_steps | 预期 loops | 说明 |
|------|---------------|------------|------|
| heist | 500-1000 | 25-50 | **推荐** |
| coinrun | 500-1000 | 13-25 | **推荐** |
| maze | 200-500 | 30-75 | episode 太短 |
| jumper | 200-500 | 80-200 | episode 太短 |
| caveflyer | 500-1000 | 25-50 | 有长 episode |
| bossfight | 2000+ | 7+ | episode 太长 |

---

## 快速开始示例

```bash
cd /root/backup/kinematics/dev_rnn
conda activate ede

# 推荐：对 heist 运行完整分析
python analyze_limit_cycle.py --step both --env_name heist --num_seeds 20 --top_k 5

# 只运行可视化（使用已有的筛选结果）
python analyze_limit_cycle.py --step visualize --env_name coinrun \
    --num_perturb_loops 2 --perturb_scale 1.5

# 查看结果
ls limit_cycle_results/heist/plots/

# 打开最终图像
# - seed_X_overlay.png 是最终可用于论文的图
# - seed_X_comparison.png 是对比图，展示 clean vs perturbed
# - summary_top_seeds.png 是汇总对比图
```

---

## 技术细节

### Meta-RL Hidden State 处理

在 meta-RL (RL²) 中，RNN hidden state 的处理规则：
- **Episode 结束**：hidden state **保持**（不重置）
- **Task 切换**：hidden state **重置**

这意味着同一个 task 的多个 trials 之间，hidden state 是连续的，形成一个完整的轨迹。

### 扰动实现

```python
# 在指定 loop 的开始时刻添加扰动
if current_loop in perturb_loops:
    noise = torch.randn_like(rnn_h) * perturb_scale
    rnn_h = rnn_h + noise
```

这意味着：
1. 收集 clean 轨迹，确定总共有多少 loops
2. 随机选择几个 loop（避免第一个和最后一个）
3. 收集 perturbed 轨迹，在选中的 loop 开始时加扰动
4. 用 clean 轨迹的 PCA 变换 perturbed 轨迹
5. 绘制对比图

### PCA 降维

- 使用 clean 数据拟合 PCA
- 同时对 clean 和 perturbed 数据进行 transform
- 这确保两者在同一坐标系下可比较

---

## Troubleshooting

### 问题：没有找到好的 limit cycle

**可能原因**：
- Seed 不够多：增加 `--num_seeds`
- 环境不适合：换用 `heist` 或 `coinrun`
- 步数不够：增加 `--max_steps`

### 问题：扰动后轨迹偏离太大

**解决方案**：
- 减小 `--perturb_scale`（如 0.5）
- 减少 `--num_perturb_loops`（如 1）

### 问题：图像中线条完全重合看不清

**解决方案**：
- 增大 `--perturb_scale`（如 2.0 或 3.0）
- 增加 `--num_perturb_loops`（如 3-4）

### 问题：扰动收敛太快

**解决方案**：
- 这是正常现象，说明极限环是稳定的吸引子
- 可以增大 `--perturb_scale` 让初始偏离更明显

---

*文档版本: v3.0*
*最后更新: 2026-01-27*
*Conda 环境: ede*
