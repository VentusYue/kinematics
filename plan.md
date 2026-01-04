# Procgen Meta-RL（RL²）复现 Figure 5：Behavior–Neural State Alignment（PKD + Ridge + CCA）计划

> 目标：在 `VentusYue/kinematics` 代码库（Procgen + recurrent PPO + meta-RL/RL²）上，复现论文 *meta learning maze navigation* 的 **behavior–neural state alignment**（Figure 5）流程与图形输出。
>
> 关键词闭环：**明确分析输入/输出 → eval 采样（含 x,y）→ PKD 极限环采样 → 行为 ridge 嵌入 → 神经状态聚合 → CCA 对齐 → Figure5 可视化**。

---

## 宏观概览：从模型到 Figure 5 alignment 的“数据闭环”

你要实现的是一条从 **训练好的 recurrent meta-policy（Procgen maze）** 到 **Figure 5 的对齐图** 的可复现实验管线。

核心思路与论文一致：重复执行同一任务的成功路线会产生近似周期的观测序列；这相当于对 RNN hidden state 施加“周期性驱动（PKD）”，从而在冻结的网络动力系统中形成稳定的神经周期轨道。我们通过“PKD replay”把这个过程变成可控的离线采样：对每条成功路线，固定并反复回放该路线的一周期（或完整 episode）的 observation trace，从多组随机初始 hidden 出发收敛到一族周期轨道，并用 action-consistency filter 仅保留能复现目标 action 序列的 **on‑strategy cycles**。

管线的输入/中间产物/输出应当闭环定义清楚：

- **输入**：一个已训练好的 recurrent PPO/GRU policy checkpoint + Procgen Maze 环境（以及能从 env state 解码 agent (x,y) 的工具，例如 procgen-tools）。
- **中间产物 A（meta-eval 路线库）**：在大量 level seeds 上做 meta-eval（task 内 K trials：trial reset env 但不清 hidden；换 seed 才清 hidden），筛选“已适应后”的成功 trial，并把该 trial 的 `obs / action / reward / done / hidden` 与每步的 `(x,y)` 轨迹及 episode length 等标签保存成路线数据集。
- **中间产物 B（PKD cycles 库）**：对路线库中的每条路线，做 PKD replay 采样得到一组（cycle_id, phase, hidden sequence/summary）的 on‑strategy cycles，并保留与其绑定的行为轨迹信息。
- **中间产物 C（CCA 输入矩阵）**：把行为 `(x,y)` 轨迹编码成固定维度的 ridge embedding（例如 21×21 ridge image 展平为 ridge vector），把神经端表示成 hidden feature（例如环上/环邻域采样或相位对齐的汇总向量），得到配对矩阵 `X(neural)` 与 `Y(behavior)`。
- **最终输出**：线性 CCA 的 canonical correlation spectrum（lollipop）与 Figure 5 风格的对齐图：将神经 cycles 点云与行为 ridge 点云都投影到同一 canonical space（通常看 CM0/CM1），并用 trajectory length/episode length 着色，检查两侧点云的 1‑to‑1 对应与邻域结构是否一致。


## 0. 你现在已有的资产（Inputs）

### 0.1 模型与训练代码（已存在）
- **Environment**: `conda activate ede`
- **Model Checkpoint**: `/root/logs/ppo/meta-rl-maze-dense-long-n1280meta-40gpu1/model.tar`
- 训练脚本：`train_ppo_recurrent.py`（RL² 风格 meta-RL）。

### 0.2 现状判断：rnn_traces 能不能直接用？
**结论：只能做 smoke test，不足以复现 Figure 5 的“行为–神经对齐”。**
原因：
1) `rnn_traces` 是 **训练 rollout** 的截断片段（典型 `num_steps=256`），往往不能覆盖「单条完整成功路线」或「同 task 多 trials 的稳定重复路线」。  
2) `rnn_traces` 里 **没有 agent 的 (x,y)**，而 Figure 5 的行为嵌入需要轨迹几何信息（路径）。  
3) Figure 5 的核心是：**从“成功路线”提取周期驱动（PKD drive）→ 在冻结 RNN 上诱导极限环 → 再做 CCA**。这需要一套专门的 eval/采样闭环与数据格式。

因此：**必须新增/改造 eval，单独跑 eval 收集（obs序列 + action序列 + x,y + hidden）**，再做 PKD/CCA。

---

## 1. Figure5 复现的“数据闭环”定义（Inputs → Outputs）

### 1.1 最终输出（Outputs）
1) `analysis_out/figure5_alignment.png`  
   - 左：神经环（或环的代表点）在 canonical space (CM0, CM1) 的散点  
   - 右：行为 ridge 嵌入在同一 canonical space (CM0, CM1) 的散点  
   - 颜色：路径长度/episode length（或你论文里对应的指标）
2) `analysis_out/cca_lollipop.png`：前 K 个 canonical correlation 系数（棒棒糖）
3) 可选 debug：
   - `analysis_out/debug_ridge_examples.png`：若干条轨迹的 ridge image
   - `analysis_out/debug_pkd_cycle_pca.png`：单条 route 在 PKD 下的极限环 PCA 投影

### 1.2 中间产物（强建议固定格式，便于复现与对齐）
- `analysis_data/routes_meta_eval.npz`：**eval 采样得到的成功路线库**
- `analysis_data/pkd_cycles.npz`：**每条成功路线 → PKD 诱导极限环 → hidden-cycle 库**
- `analysis_data/cca_inputs.npz`：最终用于 CCA 的 X/Y 矩阵（可选缓存）

---

## 2. 依赖与关键技术选择

### 2.1 关键依赖：提取 Procgen Maze 的 (x,y)
使用 `procgen-tools`（UlisseMini/procgen-tools）：
- `maze.state_from_venv(venv, env_idx)` 可以解析 env state，
  并在 `state_vals` 里提供 `center_x`, `center_y`, `grid_step` 等字段（用于把连续坐标转成网格坐标）。  
- 你需要在 **eval step 循环**中每步取一次 (x,y)。

安装方式（推荐其中一种）：
- `pip install -e <path_to_procgen_tools_repo>`（作为子模块或直接 clone）
- 或在 requirements 里加：`git+https://github.com/UlisseMini/procgen-tools`

---

## 3. 代码改造总览（在 kinematics repo 上落地）

### 新增文件（建议）
- `analysis/procgen_xy.py`：从 env 抽取 (x,y) 的统一接口（优先走 procgen-tools）。
- `eval/collect_meta_routes.py`：**核心新增**：跑 meta-eval 收集成功路线（obs/action/xy/hidden/...）。
- `analysis/ridge_embedding.py`：ridge image / ridge vector（用你已有实现）。
- `analysis/pkd_cycle_sampler.py`：PKD 诱导极限环采样（冻结模型 + drive obs 序列 + ACF 筛选）。
- `analysis/cca_alignment.py`：组装 X/Y，跑 CCA，画 Figure5。

### 需要小改的现有文件（建议最小侵入）
- `level_replay/envs.py`（可选）：给 `VecPyTorchProcgen` 增加 **meta seed 顺序采样**能力（让 eval 可控且不重复）。
- `level_replay/ppo_eval.py`（可选）：增加一个 `evaluate_meta_collect(...)` 版本，直接产出 route 数据文件（否则 eval 脚本自己写 loop）。

---

## 4. Eval：在现有模型上怎么跑、跑多少、改哪些、得到什么

### 4.1 Eval 要跑多少？
复现 Figure 5 建议：
- `num_tasks`：**200–500**（越多越稳定；先用 200 打通管线）
- `trials_per_task (K)`：和训练一致（常见 5）
- policy：**deterministic=True**（减少噪声，便于周期驱动）
- `num_processes`：建议先 **1**（更简单，x,y 解析更稳定；后续再并行）

### 4.2 Eval 需要改/写什么？
**写一个新的 eval 脚本**最干净：`eval/collect_meta_routes.py`  
它做 4 件事：
1) **加载 checkpoint**
2) **创建 env（procgen maze）**
3) **按 RL²/meta-episode 结构跑**：固定 seed → 连续跑 K 个 trials（trial reset env 但 hidden 不清零；换 seed 才清零 hidden）
4) **每步记录**：obs / action / reward / done / hidden / seed / trial_id / (x,y)

> 备注：你当前训练 env 已经实现 meta_rl 逻辑（task_switch 控制 masks）。  
> 但为了 eval 可控（seed 顺序、不重复），建议在 eval 里“顺序遍历 seeds”。

### 4.3 Eval 得到什么（routes_meta_eval.npz）
建议字段：
- `routes_obs`：list/packed array（每条 route 一段序列）
  - 存储建议：uint8 (T,64,64,3) 或 float16 (T,3,64,64)
- `routes_actions`：int (T,)
- `routes_xy`：float (T,2)（可以先用 center_x,center_y；后续转换 tile）
- `routes_seed`：int
- `routes_trial_id`：int（通常取最后一次成功 trial）
- `routes_ep_len`：int
- `routes_return`：float
- `routes_success`：bool
- `grid_step`：float（可选，每条 route 或全局）

**路线选择规则（重要）**
- 对每个 seed：
  - 记录 K 个 trials 的 episode return & length
  - 选取 **成功且长度最短** 的 trial（更接近“稳定/高效路线”）
  - 如果没有成功 trial，则丢弃该 seed

---

## 5. PKD 极限环采样（从 route → neural cycle）

### 5.1 PKD 输入是什么？
对每条选中的 route：
- 周期驱动序列 `O = (o_0, o_1, ..., o_{L-1})`：来自 eval 中该 trial 的 obs 序列
- 目标动作序列 `A* = (a*_0, ..., a*_{L-1})`：同一条 trial 的 actions（用于 ACF）

### 5.2 PKD 采样怎么做？
`analysis/pkd_cycle_sampler.py`：
1) 冻结模型参数（`actor_critic.eval(); torch.no_grad()`）。
2) 采样多个初始 hidden `h0`（M 次，建议 10–50）：
   - 方式 A：`h0 ~ N(0, 1)`  
   - 方式 B（更稳）：从 eval 里收集 “task start hidden” 的统计量，用其均值/方差采样
3) 对每个 h0：
   - 将 `O` 重复喂给网络 `P` 个 period（例如 P=10，前 8 个当 warmup）
   - 取最后 1–2 个 period 的 hidden 轨迹，检查收敛（上一周期与下一周期平均 L2 差 < tol）
4) **ACF（Action Consistency Filter）**
   - 用 deterministic action（mode）得到 PKD 下的动作序列 `A_pkd`
   - 计算 `match_ratio = mean(A_pkd == A*)`
   - `match_ratio >= 0.95` 才接受为“on-strategy cycle”
5) 保存：
   - `hidden_cycle`: (L, H)
   - `route_id`: 指向行为 ridge
   - 可选：`pkd_actions`, `match_ratio`, `converge_score`

输出：`analysis_data/pkd_cycles.npz`

---

## 6. 行为嵌入：x,y → ridge image → ridge vector

### 6.1 (x,y) 的来源与预处理
- 从 procgen-tools 得到的是 `center_x, center_y`（连续坐标）。
- 你需要把它转到“路径点序列”，并做尺度归一：
  - `x_tile = center_x / grid_step`
  - `y_tile = center_y / grid_step`
  - 再做平移对齐：把第一个点平移到 (10,10)

> 注意：尺度不一致会导致 ridge 图像过大/过小；必须用 grid_step 或 empirical scale 校准。

### 6.2 ridge embedding 实现
复用你现有 ridge 代码（21×21 radiance field max-pool）。
输出：
- `ridge_img`: (21,21)
- `ridge_vec`: (441,)

把每条 route 的 ridge_vec 缓存进 `pkd_cycles.npz` 或单独文件。

---

## 7. 神经聚合与 CCA 对齐（Figure 5）

### 7.1 CCA 输入矩阵 X/Y 怎么构造？
推荐（更贴近论文的 “states on/near the cycle”）：
- 对每条 cycle（hidden_cycle, ridge_vec）：
  - 取 cycle 上的若干相位点 `t`（例如全取 or 每隔 k 取）
  - X：堆叠 `h_t`（shape: n_samples × H）
  - Y：堆叠对应的 `ridge_vec`（shape: n_samples × 441），同一 cycle 会重复同一 ridge_vec

然后跑线性 CCA（你的 `canoncorr` 即可）。

### 7.2 Figure 5 的“每个 cycle 一个点”怎么得到？
- 神经侧：对同一个 cycle 的 U（canonical scores）在时间维上取均值 → `U_cycle_mean` (d,)
- 行为侧：同一 cycle 的 ridge_vec 对应的 V 是常量（或重复取均值）→ `V_cycle` (d,)

最后画两个散点：
- 左图：`U_cycle_mean[:, 0]` vs `U_cycle_mean[:, 1]`
- 右图：`V_cycle[:, 0]` vs `V_cycle[:, 1]`
颜色用 `route_ep_len` 或 `path_length`（你 paper 里用哪个就跟哪个一致）。

---

## 8. 最小可复现实验命令（建议写进 README）

### 8.1 收集 routes（eval）
```bash
python eval/collect_meta_routes.py \
  --env_name maze \
  --model_ckpt <EXP_DIR>/model_step_24985600.tar \
  --num_tasks 200 \
  --trials_per_task 5 \
  --deterministic 1 \
  --num_processes 1 \
  --out_npz <EXP_DIR>/analysis_data/routes_meta_eval.npz
```

### 8.2 PKD 采样 cycles
```bash
python analysis/pkd_cycle_sampler.py \
  --model_ckpt <EXP_DIR>/model_step_24985600.tar \
  --routes_npz <EXP_DIR>/analysis_data/routes_meta_eval.npz \
  --num_h0 20 \
  --warmup_periods 8 \
  --sample_periods 2 \
  --ac_match_thresh 0.95 \
  --out_npz <EXP_DIR>/analysis_data/pkd_cycles.npz
```

### 8.3 CCA 对齐 + Figure5
```bash
python analysis/cca_alignment.py \
  --cycles_npz <EXP_DIR>/analysis_data/pkd_cycles.npz \
  --out_dir <EXP_DIR>/analysis_out \
  --num_modes 10
```

---

## 9. 关键实现细节（给 coding agent 的 checklist）

### 9.1 procgen (x,y) 抽取 API 需要适配你的 env wrapper
实现 `analysis/procgen_xy.py`：
- 输入：`envs`（你的 VecPyTorchProcgen 实例）
- 内部：拿 `envs.raw_venv`（你已有属性）作为 procgen-tools 的 venv 输入
- 若 procgen-tools API 需要 `venv.env`，则在函数里兼容：
  - 先尝试 `maze.state_from_venv(envs.raw_venv, idx)`
  - 失败再尝试 `maze.state_from_venv(envs.raw_venv.env, idx)` 等
- 输出：`(x, y, grid_step)`（float）

### 9.2 处理变长 episode
- route 的 period L 不一致：
  - PKD 可以对每条 route 用自己的 L（最简单）
  - 但保存到同一个 npz 时要用 object array / list-of-arrays
- CCA 的 X/Y 是“按样本堆叠”，可以自然兼容变长（因为最终是堆叠成二维矩阵）

### 9.3 数值稳定（CCA）
- 你的 `canoncorr` 已经做 QR + rank 处理；仍建议加：
  - `std==0` 的 feature 列剔除或加 epsilon
  - 样本数 n 要明显大于特征维（H=256 vs ridge=441），建议 n>=5000（通过 phase 展开很容易满足）

### 9.4 Debug 快速验证点
- 用 1 条 route：
  - 画 ridge image
  - PKD 从多个 h0 收敛到同一条/多条极限环（PCA 投影）
  - ACF 通过率 > 0.8（否则说明 drive/obs 预处理不一致）

---

## 10. 里程碑（不要跳步）

1) **(x,y) 能稳定抽取**：单 episode 画出路径（不要求对齐）。
2) **eval 能产出 routes_meta_eval.npz**：包含 obs/actions/xy/hidden/seed。
3) **PKD 能对单 route 诱导稳定 cycle**：并通过 ACF。
4) **ridge embedding 可用**：多 route 的 ridge 图像可视化合理。
5) **CCA 能跑通**：得到非退化的 r（前几个相关 > 0）。
6) **Figure5 输出**：两侧 canonical space 的 ordering 对齐（至少能看到长度排序趋势）。

---

## 11. 交付标准（Definition of Done）
- 提交代码后，执行 3 条命令（collect→pkd→cca）即可在 `analysis_out/` 下生成：
  - `figure5_alignment.png`
  - `cca_lollipop.png`
  - （可选）`debug_pkd_cycle_pca.png`, `debug_ridge_examples.png`
- 并且：
  - routes 文件中每条 route 都有可用的 (x,y) 序列
  - pkd_cycles 文件中每条 cycle 都通过 ACF，并且收敛检查通过

---

## 12. 进展更新（2025-12-15）

- 已验证 procgen-tools 可在当前环境读取 Maze 的 (x,y)：
  - 需在脚本顶部加入兼容：`import numpy as np; np.bool = np.bool_`（baselines 对 numpy<2 语法），后续可通过降 numpy 或补丁消除此别名。
  - 使用 `make_lr_venv(... env_name='maze', num_envs=1, use_sequential_levels=True)` 创建 env；`state = maze.state_from_venv(envs.raw_venv, idx=0)` 能拿到 `center_x/center_y/grid_step` 及 `mouse_pos`。
  - 单步动作测试已跑通，step 后仍可读取 `center_x/center_y`，info 里有 `level_seed`。
- 成功加载训练好的 checkpoint `/root/logs/ppo/meta-rl-maze-dense-long-n1280meta-40gpu1/model_step_99655680.tar`：
  - 关键配置：`env_name=maze`, `arch=large`, `hidden_size=256`, `meta_rl=True`, `meta_trials_per_task=40`, `distribution_mode=easy`, `no_ret_normalization=False`, `paint_vel_info=False`。
- 后续落地建议：
  - 把 `np.bool` 兼容写入 eval/collect 脚本开头（或统一降 numpy 版本）。
  - 封装 `analysis/procgen_xy.py`：`get_xy(envs, idx=0) -> (center_x, center_y, grid_step, mouse_pos)`，优先用 `envs.raw_venv`，失败再尝试 `.env`。
  - 以 `use_sequential_levels=True` 的 1-env meta-eval 打通 routes 采集，并写入 `routes_meta_eval.npz` 所需字段（obs/actions/xy/hidden/seed/trial_id）。
