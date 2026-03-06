# 三个“极限环/神经轨迹”脚本的完整流程说明与差异对比

本文档解释以下 3 个脚本在“怎么跑环境、怎么定义/检测极限环、怎么做 PCA、怎么画图/落盘”等方面的**实际实现流程**，并给出**逐项对比**。

- `kinematics/draw_backup/run_repeat_task_sbs.py`：JAX Grid Maze Navigation（自定义 `GridEnv`）里画（或观察）RNN/GRU 隐状态的“极限环/周期轨迹”。
- `kinematics/limit_cycle/plot_mamba_limit_cycle.py`：Procgen（`level_replay` 封装）里画 **Mamba RL^2 PPO policy** 的隐状态轨迹（PCA后投影）。
- `kinematics/test/plot_gru_limit_cycle_gpt.py`：Procgen（`level_replay` 封装）里画 **GRU RL^2 PPO policy** 的隐状态轨迹，并包含**显式的“极限环检测 + seed 搜索”**逻辑。

> 说明：下面的“极限环”在这三份代码里并不总是严格数学定义（连续动力系统的闭合轨道）。更准确说法是：在隐状态空间里出现**周期性/重复回访**的轨迹。  
> 三者共同的可视化核心是：把“相邻时间点连线”用**低透明度**画出来，若轨迹反复经过同一片区域，叠加会更“黑/深”，从而“显影”出环状结构。

---

### 0. 三者共同的“骨架流程”（统一模板）

不管是 JAX maze 还是 Procgen，这三份脚本都遵循同一个逻辑链：

1. **构建环境**（固定任务/重复任务）  
   - 让 agent 在同一个 task 上反复交互，产生“重复的经验序列”。
2. **构建并加载 policy**（RNN/GRU/Mamba）  
   - 能输出 action，同时维护 recurrent hidden state（记忆）。
3. **rollout**（循环 step）并收集 hidden state 序列  
   - 收集的通常是每一步更新后的 `h_t`（或 `rnn_state`）。
4. **（可选）极限环检测/筛选**  
   - 仅 `plot_gru_limit_cycle_gpt.py` 内置显式的周期性评分与 seed 搜索。
5. **PCA 降维**  
   - 把高维 hidden \(\in \mathbb{R}^H\) 投影到 \(2\) 或 \(3\) 维（PC1/PC2/PC3）。
6. **绘图**  
   - 通常画三个二维平面：PC1–PC2、PC2–PC3、PC1–PC3。
   - 画法：对 \(t=0..T-2\)，画线段 \((z_t \rightarrow z_{t+1})\)，用固定颜色 + 小 alpha。
7. **保存产物**  
   - `png` 图；GRU 脚本还会额外保存 `npz`（hidden、PCA 结果、cycle 指标等）。

下面按脚本逐个展开。

---

## 1) `run_repeat_task_sbs.py`（JAX Maze / 自定义 GridEnv）

### 1.1 这个脚本到底跑了什么环境？

它使用的是自定义的 JAX 网格环境 `GridEnv`（实现位于：`metaRL_navigation/grid_environment.py`，脚本里通过 `from grid_env_ideal_obs_repeat_task import *` 方式导入，实际对应的是该环境实现）。

**环境状态与动作：**

- **状态**：`start = [x, y]`（agent 当前位置），`goal = [x, y]`（目标位置），以及二值网格 `grid_data`（障碍/可行走）。
- **动作**：共 4 个（脚本里默认只用 0..3）
  - `0`: \([0, +1]\)（y + 1，向右）
  - `1`: \([0, -1]\)（y - 1，向左）
  - `2`: \([+1, 0]\)（x + 1，向下）
  - `3`: \([-1, 0]\)（x - 1，向上）

**一步物理更新（核心逻辑）：**

- `step_physics_one_grid(grid_data, start, goal, action, action_list)`：
  - 计算 `s_next = start + action_list[action]`
  - 若越界或撞墙（`grid_data[s_next]==0`），则保持原地（把 `s_next` 改回 `start`）
  - `goal_reached = (||s_next-goal|| < 1)`（对整数格等价于到达目标格）

### 1.2 观测（obs）是什么？为何它会形成“重复任务”？

环境给 policy 的输入是“理想观测” `get_ideal_obs`（同文件中）：

1. 把目标格标记成 `-2`（`new_grid_data = grid_data.at[goal_x, goal_y].set(-2)`）
2. 在 agent 当前位置周围切一个 **3×3 局部窗口**：`dynamic_slice(..., (start_x-1,start_y-1), (3,3))`
3. 展平为 9 维向量
4. 做一次值域重映射（把 grid 里的 0/1 换成 0/1 形式；代码是先把 0→-1，再 1→0，再 -1→1，本质是在重编码）
5. 追加一个 **last_reward/last_goal_reached** 作为第 10 维  
   - 代码里传入的 `last_reward` 实际是 `last_batched_goal_reached`（上一步是否到达目标的布尔值），因此 obs 末维承担“上一时刻是否成功”的信号。

因此：policy 每一步输入维度为 **10**。在 `run_repeat_task_sbs.py` 里也能看到针对 vanilla RNN 的形状断言：输入拼接是 `state + input`，所以权重维度会出现 `hidden_size + 10`。

**为什么叫 repeat task？关键在 `GridEnv.step` 的“自动重置到初始起点”。**

`GridEnv.step` 的第一件事是：

- `self.batched_states = reset_state(self.batched_goal_reached, self.batched_states, self.init_batched_states)`

也就是：如果某个 env 在上一步到达 goal，那么**在下一步开始时把 agent 位置强行重置回初始起点**（`init_batched_states`），但是 **goal 不会被重置**（该 `step` 没有重置 goals），所以就形成了“同一任务（同一 start/goal）重复执行”的结构。

这会让轨迹天然由多个“起点→终点→起点→终点...”的片段拼接而成：如果 RNN 内部动力学在这样的重复输入/回报结构下进入一个稳定周期，就会在 hidden 空间出现“极限环”样结构。

### 1.3 policy（RNN/GRU）如何前向与选动作？

脚本里：

- 使用 Flax 模型（来自 `metaRL_navigation/agent_models.py`）
  - `RNN`: 手写“state 与 input 拼接 → Dense → ReLU → Dense → tanh(out)`”
  - `GRU`: `nn.GRUCell(features=hidden_dims)` + `Dense(out_dims)` + `tanh`
- 每一步：
  1. `rnn_state, y1 = model_forward(params, rnn_state, concat_obs, model)`
  2. `action = argmax(y1)`（默认确定性贪心）
  3. `goal_reached, concat_obs = GE.step(action, reset=reset_)`（注意：真正的“回到起点”在 `GridEnv.step` 内部完成）

### 1.4 这个脚本如何“定义极限环”？

**它没有显式的检测算法。**  
它采取的是“可视化定义”：如果在 PCA 投影空间中，轨迹在一段时间后反复经过同一片区域，形成闭合/环状结构，则被解释为进入了 limit cycle。

具体实现手段是：

- 把每一对相邻点画成线段，`alpha = 0.2`（非常低）。
- 若有周期回访，线段会叠加，颜色加深，从而显出环形。

另外，脚本还维护了一个“周期内神经状态序列”：

- `current_cycle_neural_states.append(rnn_state[render_id])`
- 当 `batched_goal_reached[render_id]` 时：
  - 保存快照 SVG（maze+轨迹+目标+agent）
  - 保存神经状态序列 SVG（`save_neural_states_sequence_svg`）
  - 清空 `current_cycle_neural_states` / `trajectory`

注意：这更像“以到达 goal 作为 episode/trial 边界”去切分轨迹，但最终做 PCA 的序列是 **`rnn_state_waterfall`（全程拼起来）**，不是按 cycle 切片后的单周期序列。

### 1.5 PCA 怎么做？画什么图？输出什么？

PCA 段落在主循环结束后：

- `rnn_state_waterfall`：每一步的 `rnn_state[0]`（取 env0）序列，形状约为 `(T, hidden_dims)`。
- PCA：
  - `pca = PCA()`（不指定 `n_components`，因此会拟合满秩，但你只用到了前 3 个分量）
  - `pca.fit(rnn_states_array)`；`pca_states = pca.transform(...)`
  - 打印 `explained_variance_ratio_`（前 10 个）与累计和
- 绘图：
  - 三个 2D 子图：PC1–PC2（蓝）、PC2–PC3（红）、PC1–PC3（绿）
  - 每个子图画所有相邻线段，`alpha=0.2, linewidth=1`
- 输出：
  - `./logs/neural_trajectory_pca_{timestamp}.png`
  - `./logs/neural_pca_data_{timestamp}.npz`（含原 hidden、PCA 投影、解释方差、mean、components）

---

## 2) `plot_mamba_limit_cycle.py`（Procgen + Mamba recurrent PPO）

### 2.1 环境如何创建？“任务”如何固定？

脚本使用 `level_replay.envs.make_lr_venv` 来构建 procgen vector env（核心实现见：`kinematics/level_replay/envs.py`）。

它的关键参数组合是：

- `num_envs=args.num_processes`，脚本随后强制 `args.num_processes = 1`
- `seeds=[123]`（固定 seed 列表）
- `num_levels=1` + `start_level=0`：**单关卡重复**（每次 reset/seed 都会回到同一 level）
- `distribution_mode` 默认 `"hard"`（脚本注释说为了和原可视化保持一致）

`make_lr_venv` 内部对 procgen 的封装链大致为：

- `ProcgenEnv(...)`
- `VecExtractDictObs(..., "rgb")`
- `VecMonitor(...)`
- （可选）`VecVideoWrapper(...)`
- （可选）`VecSuccessSpeedReward(...)`（奖励塑形）
- `VecNormalize(ob=False, ret=ret_normalization)`（回报归一化）
- `VecPyTorchProcgen(...)`（把 obs/reward 转成 torch tensor，并管理 seed/task_id channel 等）

本脚本没有使用 `meta_rl` wrapper 的 trial/task 机制（虽然 args 里 `meta_rl=True`），它主要目的是在一个固定关卡上 rollout 很长时间收集 hidden。

### 2.2 policy 怎么构建？如何加载 checkpoint？

policy 构建用 `level_replay.model.Policy`（PyTorch）：

- `build_recurrent_policy(args, envs, device)`：
  - `obs_shape = envs.observation_space.shape`
  - `num_actions = envs.action_space.n`
  - `base_kwargs = { recurrent=True, hidden_size=args.hidden_size, recurrent_type=args.recurrent_type }`
  - 若 `recurrent_type=="mamba"`，则把 mamba 超参（`mamba_d_state/d_conv/n_layers/dt_min/dt_max`）也塞进 `base_kwargs`
  - `actor_critic = Policy(obs_shape, num_actions, arch=args.arch, base_kwargs=base_kwargs)`

checkpoint 加载逻辑：

- `checkpoint = torch.load(args.model_path, map_location=args.device)`
- 若 `checkpoint["args"]` 存在，则用其更新 `args`（但显式禁止覆盖：env/device/num_steps/num_processes/distribution_mode/output_root 等）
- `actor_critic.load_state_dict(checkpoint["model_state_dict"])`

### 2.3 rollout 如何进行？hidden 如何收集？masks 如何作用？

初始化：

- `obs = envs.reset()`（有时返回 `(obs, seeds)` tuple，所以脚本做了 `if isinstance(obs, tuple): obs=obs[0]`）
- `recurrent_hidden_states = zeros(1, actor_critic.recurrent_hidden_state_size)`
- `masks = zeros(1,1)`（第一步相当于“重置 hidden”）

循环 `for step in range(num_steps)`：

1. `value, action, _, recurrent_hidden_states = actor_critic.act(obs, recurrent_hidden_states, masks, deterministic=True)`
2. **收集 hidden**：`hidden_states.append(recurrent_hidden_states[0].cpu().numpy())`
3. `obs, reward, done, infos = envs.step(action)`
4. 更新 masks：`masks = [[0.0] if done else [1.0]]`

这里的关键是：在 `Policy.act` 内部，recurrent core 会做类似 `hxs = hxs * masks` 的门控（详见 `kinematics/level_replay/model.py` 的 `NNBase._forward_*`），因此：

- **episode done 时 masks=0，会把 hidden 清零（或重置）**
- 这对应的是“普通 recurrent PPO”的使用方式：episode boundary 重置记忆。

### 2.4 极限环如何“定义”？

与 JAX maze 脚本一样：**没有显式检测器**。  
它把 hidden 的长轨迹投影到 PCA 后，靠重叠显影来观察是否出现环状/周期回访结构。

### 2.5 PCA/绘图/输出

- `hidden_states`: shape `(T, H)`
- PCA：`PCA(n_components=3).fit_transform(hidden_states)`
- 画三个二维平面（PC1–PC2/PC2–PC3/PC1–PC3），同样以相邻点连线 + `alpha=0.2` 的方式画
- 输出到 `args.output_root`（默认 `./output`）：
  - `limit_cycle_{env_name}_{recurrent_type}_{run_name_or_model_name}.png`

---

## 3) `plot_gru_limit_cycle_gpt.py`（Procgen + GRU RL^2 + 显式 cycle 检测/筛 seed）

这是三者里逻辑最“完整”的：它不仅画图，还会主动寻找“最像极限环”的 task seed，并记录检测指标。

### 3.1 环境与“task / trial”的定义（非常关键）

该脚本要模拟 RL^2（meta-RL）的典型结构：

- **task**：procgen 的 level seed（固定一个 seed 就固定一个任务）
- **trial**：同一 task 下的一次 episode（一次 done）
- RL^2 训练约定：**trial 边界（done）不重置 hidden**，只有 **task 切换** 才重置 hidden（mask=0）。

脚本在 `rollout_collect_trial_hiddens` 里实现了这一点：

1. 用 `make_lr_venv(num_envs=1, env_name, seeds=[task_seed], num_levels=1, start_level=task_seed, attach_task_id=False)` 创建 1 个 env，并把关卡固定到这个 seed。
2. 它**刻意不使用** `VecPyTorchProcgen(meta_rl=True)` 的自动 task/trial 逻辑（注释原因：某些 procgen/gym3 组合下 reset/seed 会把 episode 压缩到长度 1，导致不稳定）。
3. 它**手动把 task_id(seed) 附到 obs**：
   - `attach_task_channel(obs, seed)`：在 `obs` 前拼接一个 channel，值全为 `float(seed)`  
   - 这与 `VecPyTorchProcgen._attach_seeds` 的逻辑一致（见 `envs.py` 里 `_attach_seeds`）。

### 3.2 rollout：如何保证“trial done 不重置 hidden”？

初始化：

- `rnn_h = zeros(1, hidden_state_size)`
- `masks = zeros(1,1)` 仅用于第一个 step（task boundary）

主循环 `for step in range(max_env_steps)`：

1. `obs_in = attach_task_channel(obs, task_seed)`
2. `_, action, _, rnn_h = actor_critic.act(obs_in, rnn_h, masks, deterministic=deterministic)`
3. `obs, _, done, infos = envs.step(action)`
4. **关键：masks 在第一步之后永远是 1**：
   - `masks = ones(1,1)`（即使 done，也不变）
5. 如果 `done[0]`：
   - `obs = envs.reset()`（开始下一 trial）
   - 但是 `rnn_h` 不清零，`masks` 仍保持 1
   - `cur_trial += 1`

因此：这段 rollout 得到的 hidden 序列体现的是“跨多个 trial 的记忆连续性”，这正是 RL^2 的本意。

### 3.3 选择要画哪个 trial？

参数：

- `--meta_trials_per_task`（默认 10）
- `--target_trial`（默认 -1，表示最后一个 trial，即 `meta_trials_per_task-1`）

rollout 中只在 `cur_trial == target_trial` 时才开始记录：

- `trial_h.append(rnn_h[0])`
- 直到该 trial 的 episode done 才停止。

这样绘图/检测针对的是“某个指定 trial”的 hidden 轨迹，而不是混在多个 trial 的拼接轨迹。

### 3.4 这个脚本如何“定义/检测极限环”（显式算法）

函数：`detect_limit_cycle(X, min_period, max_period, close_factor, tail_steps)`  
其中 `X` 是 raw hidden 序列，shape `(T, H)`。

检测是一个“尾部周期性评分”启发式：

1. 计算一步移动尺度（用于归一化）：
   - `diffs = X[t]-X[t-1]`
   - `step_scale = median(||diffs||)`（若异常则退化到 mean / 1.0）
2. 取尾窗口 `tail = X[T-tail_steps:]`
3. 对每个 lag（候选周期）`p in [min_period, max_period]`：
   - 计算 `mean_dist(p) = mean_t || tail[t] - tail[t-p] ||`
4. 取最佳 lag：`p* = argmin mean_dist(p)`
5. 定义归一化评分：
   - `score = mean_dist(p*) / step_scale`
6. 判定：
   - `is_cycle = (score <= close_factor)`

直觉解释：

- 如果轨迹真的近似周期 \(p\)，那么 \(x_t \approx x_{t-p}\)，于是 `mean_dist(p)` 会很小；
- 再除以“一步平均走多远”的尺度，得到一个更稳健的无量纲指标；
- `close_factor` 越小，判定越严格。

### 3.5 为什么还要“搜 seed”？怎么搜？

Procgen 不同 level seed 的动力学差异很大，有的 seed 会快速结束/解题，有的 seed 会导致更稳定的循环行为。  
该脚本用 seed 搜索来自动找到“最像极限环”的任务：

- seed 池：`[seed_start, seed_end)`
  - `--seed_mode=random|sequential`
  - `--max_tasks_to_try` 控制尝试数量
- 对每个 `task_seed`：
  1. rollout 收集目标 trial 的 hidden `H`
  2. 如果 `target_steps < min_trial_steps`，直接跳过（避免太短导致假阳性/不稳定）
  3. 在 raw hidden 上跑 `detect_limit_cycle(H, ...)`
  4. 记录最小 `score` 的 seed 作为 best
  5. 若 `det.is_cycle and score < 0.5` 早停
- 若所有 seed 都被 `min_trial_steps` 卡掉，会回退到“最长的那条轨迹”，并在其上做一次检测，保证脚本不脆断。

### 3.6 PCA / 绘图：与前两个脚本的关键差别

PCA：

- `--pca_dim` 可选 2 或 3（默认 3）
- `Z = PCA(n_components=pca_dim).fit_transform(H_plot)`

绘图风格（强调“重叠显影”）：

- 封装函数 `draw_trajectory_overlap(ax, XY, alpha=0.15)`：
  - 固定颜色 + 低 alpha 画所有相邻线段
  - 这样“反复回访”会更深
- 另外显式标出起点（lime）与终点（red）

输出：

- `limit_cycle_{env}_gru_meta_rl_seed{seed}_trial{trial}_score{score}.png`
- 同名 `.npz`（压缩）：
  - `hidden`, `pca`, `pca_components`, `pca_explained_variance_ratio`
  - cycle 相关：`cycle_is_cycle`, `cycle_period`, `cycle_score`, `cycle_tail_steps`, `min_trial_steps` 等
  - 复现实验所需元数据：`env_name`, `task_seed`, `target_trial`, `ckpt_path` 等

---

## 4) 三者差异对比（非常详细）

### 4.1 任务/环境层面的差异

- **环境类型**
  - `run_repeat_task_sbs.py`：自定义 JAX 网格环境（离散格、局部 3×3 观测、显式 goal）
  - `plot_mamba_limit_cycle.py`：Procgen（图像观测 64×64×3/4）
  - `plot_gru_limit_cycle_gpt.py`：Procgen（同上）

- **“task” 的定义**
  - JAX maze：一个固定迷宫 + 固定 start/goal（goal 不变，agent 到达后下一步回到起点）
  - Mamba procgen：`num_levels=1` + 固定 `start_level=0`（以及 seeds=[123]），等价于固定关卡
  - GRU procgen：`task_seed = start_level = seed`，并在 seed 空间里主动搜索

- **重置机制（决定了 hidden 是否会形成“跨 trial 记忆”）**
  - JAX maze：到达 goal 后，下一个 step 自动把 agent state 重置回起点（goal 不变）→天然 repeat
  - Mamba procgen：episode done 时 `masks=0` → hidden 被清零/重置（标准 recurrent PPO）
  - GRU meta-RL：episode done 只是 trial boundary，`masks` 仍保持 1 → hidden 跨 trial 保持（RL^2 约定）

### 4.2 “极限环”概念与定义差异

- **run_repeat_task_sbs.py**
  - **无显式检测**：靠 PCA 后的轨迹“闭合/重叠显影”来观察
  - cycle 边界更像是“到达 goal 的自然分段”，但 PCA 用的是全程 hidden 拼接

- **plot_mamba_limit_cycle.py**
  - **无显式检测**：同样靠 PCA 投影与重叠显影观察
  - 因为 episode boundary 会 reset hidden，轨迹更可能表现为“许多段短轨迹堆叠”，是否形成稳定环取决于环境与策略

- **plot_gru_limit_cycle_gpt.py**
  - **有显式检测**：在 raw hidden 空间对 tail window 做周期 lag 搜索
  - 用 `score = mean(||x_t - x_{t-p}||) / step_scale` 量化“像不像周期”
  - 还能自动筛 seed 找到最稳定的环

### 4.3 PCA 的实现差异

- **是否固定维度**
  - JAX maze：`PCA()`（拟合全维）但只画前 3 个 PC
  - Mamba procgen：`PCA(n_components=3)`
  - GRU procgen：`PCA(n_components=2 or 3)`（可选）

- **PCA 输入序列**
  - JAX maze：`rnn_state_waterfall`（全程，每步一个 hidden）
  - Mamba procgen：`recurrent_hidden_states`（全程，每步一个 hidden）
  - GRU procgen：只取 **某个 target_trial** 的 hidden，并且 seed 是筛选出来的

### 4.4 绘图策略差异

- **共同点**
  - 三者都是“相邻点连线 + 小 alpha + 三个平面”
  - 这种画法本质上是用“叠加密度”来显示周期回访

- **区别**
  - JAX maze / Mamba：每个平面直接 `ax.plot(...)` 画线段，alpha=0.2
  - GRU：封装 `draw_trajectory_overlap`，并额外标出 start/end，alpha 默认 0.15（更强调重叠显影）

### 4.5 输出与可复现性差异

- JAX maze：输出 `png` + `npz`（PCA数据），还有 SVG 快照/神经状态序列（更偏交互与记录）
- Mamba：只输出 `png`
- GRU：输出 `png` + **压缩 `npz`（包含检测指标 + 元数据）**，复现与后续分析最方便

---

## 5) “如何跑”（从脚本参数角度）

### 5.1 `run_repeat_task_sbs.py`

它主要通过 `ReplayConfig()` 给默认值，然后用 CLI 覆盖：

- `--model_pth`：JAX/Flax 权重路径
- `--task_pth`：如果存在则加载固定任务（maze+start+goal）；否则随机生成 maze
- `--nn_type {vanilla,gru}` / `--nn_size`
- `--life_duration`：rollout 总步数（影响 PCA 样本量）
- `--visualization`、`--video_output`、`--save_svg`：可视化/输出控制

### 5.2 `plot_mamba_limit_cycle.py`

核心参数：

- `--model_path`
- `--env_name`（procgen env，例如 `maze/heist/jumper/...`）
- `--num_steps`
- model 重建相关（通常会被 checkpoint args 覆盖）：
  - `--arch`，`--hidden_size`
  - `--recurrent_type=mamba`
  - `--mamba_d_state / --mamba_d_conv / --mamba_n_layers`
- env 固定关卡相关：
  - `--distribution_mode`（默认 hard）
  - 内部固定：`seeds=[123]`, `num_levels=1`, `start_level=0`
- 输出：
  - `--output_root`（脚本提供 `--output` 作为别名）

### 5.3 `plot_gru_limit_cycle_gpt.py`

核心参数：

- `--ckpt_path`
- `--env_name`
- **seed 搜索**：
  - `--seed_start/--seed_end`
  - `--max_tasks_to_try`
  - `--seed_mode {random,sequential}` + `--seed_rng_seed`
  - `--min_trial_steps`（过滤短 trial）
- **trial 选择**：
  - `--meta_trials_per_task`
  - `--target_trial`（默认最后一个）
  - `--max_env_steps`
- **cycle 检测超参**：
  - `--min_period/--max_period`
  - `--tail_steps`
  - `--close_factor`
- **PCA/输出**：
  - `--pca_dim {2,3}`
  - `--out_dir`

---

## 6) 你关心的“本质区别”总结（最重要）

- **是否显式定义/检测极限环**
  - 只有 `plot_gru_limit_cycle_gpt.py` 把“极限环”变成了可计算的量（周期 lag + score），还能自动找最明显的 seed。
  - 另外两个脚本只做“可视化观察”，极限环是你从图上判断出来的。

- **hidden 的 reset 语义（这决定了轨迹形态）**
  - `plot_mamba_limit_cycle.py`：episode done 会 reset hidden（标准 recurrent PPO），更像很多段轨迹拼起来。
  - `plot_gru_limit_cycle_gpt.py`：trial done 不 reset hidden（RL^2），更容易在“同一 task 的后期 trial”出现稳定周期动力学。
  - `run_repeat_task_sbs.py`：环境层面把 agent 状态反复拉回起点（repeat task），为周期行为提供了强结构先验。

- **“task id”如何进入网络**
  - JAX maze：task 被写死在迷宫/goal 结构与 last_goal_reached 这类输入里
  - Procgen meta-RL：通过 `attach_task_id`（把 seed 作为额外 channel 拼到图像 obs 前面）让 policy 感知任务
  - GRU 脚本是**手动模拟**这个拼接（对齐 `VecPyTorchProcgen._attach_seeds`）

---

### 7) 进一步建议（如果你要把三者统一成“同一套极限环分析管线”）

如果你的目标是统一分析（例如对比 RNN/GRU/Mamba 在不同 env 的 limit cycle 稳定性），建议把三者统一成：

- 固定一个“记录接口”：每一步记录 `(t, obs, action, reward/done, hidden)`
- 固定一个“cycle 检测器”：像 GRU 脚本那样在 raw hidden 上给出 score/period，并支持 tail window
- 固定一个“可视化器”：统一 alpha、线宽、起止点标注，并输出同结构的 `npz` 便于后处理

