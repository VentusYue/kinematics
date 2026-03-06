# Meta-RL Recurrent Policy 的 Limit Cycle（极限环）实证采集与可视化规范

目标：用**实证结果（图像 + 数据）**证明：通过 meta-RL（RL\(^2\)）训练的 recurrent policy（GRU）在 **neural state space（RNN hidden state space）** 中形成稳定回路（limit cycle / attractor cycle）。

本文件是给后续 coding agent 的“实现规格说明书”：描述我们要做什么、现有代码流程是什么、Procgen + meta-RL 的设定语义、checkpoint 如何读取、画图要注意什么、以及如何评判/筛选“极限环质量”（同时记录哪些 debug 数据）。

---

## 关键入口与已有资产

### 已训练好的模型 checkpoints（PPO + RL\(^2\) + GRU）

- **jumper**: `/root/logs/ppo/meta-rl-jumper-gru-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_198836224.tar`
- **heist**: `/root/logs/ppo/meta-rl-heist-gru-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_192806912.tar`
- **coinrun**: `/root/logs/ppo/meta-rl-coinrun-gru-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_197787648.tar`
- **maze**: `/root/logs/ppo/meta-rl-maze-gru-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_192151552.tar`

### 已训练好的模型 checkpoints（PPO + RL\(^2\) + Mamba）

- **bigfish**: `/root/logs/ppo/meta-rl-bigfish-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_198836224.tar`
- **bossfight**: `/root/logs/ppo/meta-rl-bossfight-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_197787648.tar`
- **caveflyer**: `/root/logs/ppo/meta-rl-caveflyer-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/model_step_197918720.tar`
- **chaser**: `/root/logs/ppo/meta-rl-chaser-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/model_step_198311936.tar`
- **coinrun**: `/root/logs/ppo/meta-rl-coinrun-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_121372672.tar`
- **heist**: `/root/logs/ppo/meta-rl-heist-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_88866816.tar`
- **jumper**: `/root/logs/ppo/meta-rl-jumper-mamba-easy-step1024-n1k-trial10-gpu0-test-version=lr2e4/model_step_115212288.tar`
- **maze**: `/root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_91619328.tar`
- **maze(best)**: `/root/logs/ppo/meta-rl-maze-mamba-easy-step1024-n1k-trial10-gpu0=lr2e4/model_best.tar`

### 已训练好的模型 checkpoints（PPO + RL\(^2\) + RNN）

- **bossfight**: `/root/logs/ppo/meta-rl-bossfight-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_167903232.tar`
- **caveflyer**: `/root/logs/ppo/meta-rl-caveflyer-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199884800.tar`
- **coinrun**: `/root/logs/ppo/meta-rl-coinrun-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_193331200.tar`
- **heist**: `/root/logs/ppo/meta-rl-heist-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_199753728.tar`
- **jumper**: `/root/logs/ppo/meta-rl-jumper-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_191758336.tar`
- **maze**: `/root/logs/ppo/meta-rl-maze-rnn-easy-step1024-n1k-trial10-gpu1-lr2e4/model_step_198967296.tar`

### 已有“limit cycle 搜索/画图”脚本（但当前不足）

- `dev_gru_claude/plot_gru_limit_cycle_claude.py`
  - 支持 `--recurrent_type {gru,mamba,rnn}`（默认 gru）
  - 支持 `--latent {state,output}`：
    - `state`：记录 recurrent state（GRU 为 hidden；Mamba 为 SSM state）
    - `output`：记录 recurrent core 的输出 embedding（d_model/hidden_size）
  - 能加载 checkpoint，rollout 收集 GRU hidden，做 PCA 降维，并用“固定颜色 + 低 alpha 线段叠加”可视化回路。
  - 内含一个简单周期性启发式 `detect_limit_cycle()`（基于 tail-window 的 lag 距离 / 一步尺度归一化）。

- `dev_gru_claude/plot_mamba_limit_cycle_claude.py`
  - 只是一个薄封装：默认等价于运行 `plot_gru_limit_cycle_claude.py --recurrent_type mamba`（其余行为完全一致）。

- `dev_gru_claude/plot_rnn_limit_cycle_claude.py`
  - 只是一个薄封装：默认等价于运行 `plot_gru_limit_cycle_claude.py --recurrent_type rnn`（其余行为完全一致）。

### 参考：Procgen env 构造、meta-RL trial/task 语义、评估流程

- `level_replay/envs.py`
  - `make_lr_venv(...)` 负责构造 ProcgenEnv + VecMonitor + VecNormalize +（可选）meta_rl wrapper。
  - `VecPyTorchProcgen` 中 meta-RL 的逻辑：**task = level_seed**，每个 task 执行 `meta_trials_per_task` 个 episode（trial），trial 结束若还在同一 task 会 reseed 为同一个 seed；task 切换时 reseed 为新的 seed，并通过 `info["task_switch"]=True` 标识。
  - `attach_task_id`/`meta_attach_task_id`：把 `level_seed` 作为一个额外的观测通道拼到 RGB 前面（形状从 `[3,64,64]` 变为 `[4,64,64]`），seed 值是 float、**不做归一化**。
- `level_replay/ppo_eval.py`
  - `evaluate_meta(...)` 明确 meta-RL masks 语义：**RNN hidden 只在 task_switch=True 时 reset**，episode done（trial boundary）不 reset。
- `train_ppo_recurrent.py`
  - 训练时 `meta_rl=True` 会用同样的 masks 语义；RolloutStorage 里也会记录 `trial_id` / `episode_dones`（用于 meta-RL 分段）。

---

## 术语对齐（强制统一）

为了避免“env seed / task seed”混淆，后续实现与输出文件一律使用以下命名：

- **env_name**：Procgen 游戏名（`jumper/heist/coinrun/maze/...`）
- **level_seed**：Procgen level seed（决定关卡/任务；在 meta-RL 中这就是 **task id**）
- **task**：等价于一个 `level_seed`
- **trial**：同一个 task 下的第 \(k\) 个 episode（`trial_id = 0..K-1`）
- **step**：环境步（env step）
- **task_switch**：从一个 `level_seed` 切换到另一个 `level_seed` 的事件（meta-RL wrapper 在 `info` 里提供）

你在描述中说的“固定 env，换 task”需要映射为：

- 固定 **env_name**（例如 jumper），在同一个模型下选择多个 **level_seed(task)**；
- 每个 task 内运行多个 **trial**，关注后期 trial（适应后）更可能出现稳定吸引子/回路。

---

## 现有 `plot_gru_limit_cycle_gpt.py` 的流程（当前实现事实）

该脚本当前的关键行为（后续扩展必须保持一致或显式说明差异）：

1. **checkpoint 读取**
   - `torch.load(ckpt_path)`，期望 dict 中含：
     - `model_state_dict`
     - `args`（用于恢复 `hidden_size`, `arch`, `distribution_mode`, `reward_mode` 等 env 构造参数）
2. **env 构造（固定 task）**
   - 调用 `make_lr_venv(num_envs=1, num_levels=1, start_level=task_seed, seeds=[task_seed], attach_task_id=False, ...)`
   - 并在脚本内部手动 `attach_task_channel()`，使其与训练的 `meta_attach_task_id` 兼容。
3. **RNN hidden 的 masks 语义**
   - 第一步 masks=0（task 边界），之后 masks=1；
   - episode done 时 env reset，但 masks 仍为 1（即 **trial boundary 不 reset hidden**）。
4. **采样策略**
   - action 通过 `actor_critic.act(... deterministic=True/False)`。
5. **limit-cycle 启发式检测**
   - 在 tail window 上对 lag 做距离均值，除以一步尺度作为 score，score 小认为“cycle-like”。
6. **可视化**
   - PCA 降到 2D/3D；
   - 用固定颜色、低透明度线段叠加（同一区域反复经过会变深）突出环结构。
7. **输出**
   - 保存 `png` + `npz`（含 hidden、pca、pca_components、cycle score、trial_boundaries 等）。

当前不足点（需要在新管线解决）：

- 只“挑 seed / 画一条轨迹”远远不够；需要批量采集稳定极限环（例如每个 task 采样 1000 steps，保留最后 20%）。
- 需要 **多个 level_seed(task)**，并且要能够：
  - 每个 task 单独画一个环；
  - 对同一组任务做 overlay；
  - 在同一张图里叠加所有任务的环（并附带每个 task 的 env 可视化 png）。
- 需要更系统的“环质量”评估与 debug 记录：很多 task 会不收敛、不形成环，或者形态扭曲。

---

## 目标产出（你最终希望看到什么）

对每个 `env_name`（jumper/heist/coinrun/maze）与对应 checkpoint：

1. **按多个 level_seed(task)** 批量采集 RNN hidden 轨迹（每个 task 至少 1000 steps）
2. **截取尾部**（例如保留最后 20% steps）作为“收敛后轨迹”
3. 输出图像（至少）：
   - **per-task**：每个 task 一张轨迹图（PCA2D/3D）+ 一张该 task 的 env frame（png）
   - **per-env overlay**：同一 env_name 下，固定一组 tasks 的环叠加图（同一坐标系）
   - **summary**：按环质量指标排序的总览（可视化 + 表格）

---

## 新采集管线（建议设计）

### 1) 两种采集模式（都要支持）

#### A. 固定单 task（最“干净”的 limit cycle 展示）

目的：在一个固定 `level_seed` 下尽可能看到稳定吸引子回路（不受 task 切换影响）。

实现要点：

- 用 `num_levels=1, start_level=level_seed` 固定关卡；
- rollout 很长（例如 `T=1000` 或更长），保存全部 hidden；
- 最后只取 tail（例如最后 20%）用于画图与评估；
- episode done 会触发 env reset，但 **hidden 不 reset**（masks=1），这符合 RL\(^2\) 语义，也常见于“吸引子跨 episode 持续存在”的证据。

#### B. meta-RL 多 task（更贴近“RL\(^2\) 多任务适应”的展示）

目的：固定 `env_name`，采样多个 `level_seed`，每个 seed 内多次 trial，关注适应后的轨迹是否进入相对稳定的环。

实现要点：

- 使用 `make_lr_venv(... meta_rl=True, meta_train_seeds=task_seeds, meta_trials_per_task=K, meta_attach_task_id=...)`；
- 对每个 task：
  - 从 trial=0..K-1 运行，**只在 task_switch 时 reset hidden**；
  - 重点记录后期 trial（例如最后一个 trial 或最后两三个 trial）的轨迹；
  - 对每个 task 抽取固定步数（例如从最后一个 trial 中截取 1000 steps，不足则标记为失败/短轨迹）。

注意：`plot_gru_limit_cycle_gpt.py` 的作者注释提到“某些 procgen/gym3 组合下 meta wrapper 交互会导致 episode 长度崩到 1”。如果复现该问题，则 B 模式需要：

- 优先复用 `evaluate_meta` 的方式（只用 `make_lr_venv(meta_rl=True, ...)`，不要手写 seed/reset）；
- 或者像当前脚本一样绕开 meta wrapper，自己管理 task 切换与 reseed，但必须保证 `task_switch` 与 `trial_id` 的语义一致。

### 2) “1000 steps + 保留最后 20%”的统一规则

对每条轨迹（某 task 的某段连续采样）定义：

- `T_total = 1000`（可配置）
- `tail_frac = 0.2`
- `T_tail = int(T_total * tail_frac)`（默认 200）

评估/画图默认使用 `X_tail = X[-T_tail:]`，但为了展示“收敛过程”，建议同时保存：

- `X_full`：完整采样的 1000 steps
- `X_tail`：尾部 20%
- `X_pre`：尾部前的一段（例如 `X[-3*T_tail:-T_tail]`）用于对比是否变“更环”

### 3) 统一坐标系（解决你提到的“不同 task 差异很大”）

你观察到“固定 env，不同 task 行为/神经空间差异大，环形态很扭曲”，常见原因是：

- 不同 task 的 hidden 轨迹位于不同子空间/不同均值尺度；
- 如果对每个 task 单独 PCA，则坐标系不一致，overlay 会失真；
- 如果直接把所有点拼起来 PCA，也可能被少数大幅度轨迹主导。

建议实现中同时支持三种投影策略（并在输出中记录选择）：

- **Per-task PCA（只用于单 task 可视化）**
  - 每个 task 单独 fit PCA；适合“看单个环长什么样”，不适合 overlay。
- **Pooled PCA（推荐用于 overlay）**
  - 在同一张 overlay 图中，对所有 tasks 的 `X_tail` 拼接后 fit PCA，再把每个 task 投影到同一 basis。
  - 可加权：每个 task 贡献同样数量点（本来就固定 200），避免某 task 支配。
- **Reference-task PCA + 线性对齐（可选增强）**
  - 选一个参考 task（例如 cycle score 最好者）fit PCA；
  - 其它 task 先做中心化/标准化，再用 Procrustes / CCA 对齐到参考（后续若需要更强对齐再做）。

强制要求：无论用哪种投影策略，都要在输出里保存：

- PCA components、explained variance ratio；
- 数据的中心化参数（mean，是否标准化等）；
- 这样后续才能复现同一坐标系、做 debug。

---

## 环质量评估（用于筛选、排序、debug）

你提到的问题本质是：**不是所有 task 都会进入稳定极限环**，即使进入也可能“环厚、漂移、形态扭曲”。需要一套指标来：

- 自动筛掉明显不收敛的轨迹；
- 给“好环”排序；
- 在失败时留足诊断信息（是 episode 太短？策略太随机？hidden 爆炸？还是周期不稳定？）。

下面是建议实现的指标（尽量轻量、可批量跑）。

### 1) 闭合度 / 周期性

- **周期性 score（沿用现有启发式）**：
  - 对 tail window，计算 lag 距离均值并归一化一步尺度；
  - 得到 `cycle_score`，越小越像周期。
- **闭合误差 closure_error**：
  - 取尾部轨迹首尾点：\(\|x_{-T\_tail} - x_{-1}\|\)；
  - 再除以一步尺度（median \(\|x_t-x_{t-1}\|\)）得到无量纲值；
  - 用于快速判断“尾部是否回到起点附近”。
- **最优周期 length（period）**：
  - 记录 best lag（如现脚本的 `det.period`）。

### 2) 稳定性（是否“漂移”）

- **tail drift**：
  - 将 tail 分成两半（first half vs second half），比较均值或分布差异：
    - \(\|\mu_1 - \mu_2\|\) / step_scale
    - 或 Wasserstein/energy distance（若实现成本可接受）
- **cycle thickness（环“厚度”）**：
  - 在 PCA2D 上，计算到“最接近闭合曲线”的残差较难；
  - 实用近似：在 PCA 空间计算局部速度方向的正交方向方差（或简单用 PCA 第3主成分方差作为厚度 proxy）。

### 3) 动力学信号（频谱/自相关）

- **dominant frequency ratio**（在 PCA1/PCA2 的时间序列上）：
  - 取 tail 序列，对每个维度做 FFT；
  - 计算最大非零频点能量占比（越集中越像单一周期）。
- **autocorr peak sharpness**：
  - 计算自相关，找第一个显著峰的位置与高度；
  - 峰越尖越稳定。

### 4) 任务/行为层面的 sanity checks（用于解释失败）

每个 task 还应记录：

- episode length（尤其是你已经遇到“trial 太短”问题）；
- episode return / shaped return（若启用 reward shaping）；
- success 率（maze 等任务相关）；
- action entropy / policy 是否近乎随机（随机会破坏收敛与环）。

---

## “对人类读者好看”的 limit cycle 标准（新增）

你在观察中提到：**好看不一定意味着“更短/更小”**，而更接近：

- **偏折小（少尖角/少折返）**：轨迹更“圆滑”，而不是锯齿状折线。
- **不要塌缩成一条线**：即使在 pooled PCA 2D 里也应呈现相对“2D 的环”，而不是几乎 1D 的线段（否则 overlay 会被某条线支配，读者不易理解）。
- **稳定**：tail drift 小、closure error 合理；否则看起来像漂移而不是吸引子。

为了把这套直觉“落地成可复现的筛选逻辑”，我们在 overlay 的 2D 坐标（pooled PCA 后的 2D，或其 Procrustes 对齐后）上额外定义两类视觉指标：

1. **偏折（kink）指标：turning angle**
   - 令速度向量 \(v_t = z_t - z_{t-1}\)（2D）
   - 计算相邻速度夹角 \(\theta_t = \arccos\left(\frac{v_t \cdot v_{t-1}}{\|v_t\| \|v_{t-1}\|}\right)\)
   - 统计 `turn_p95`（95 分位）作为“尖角/折返”的 proxy：**越小越少尖角**。

2. **非线性塌缩指标：isotropy ratio**
   - 在 2D 轨迹上计算协方差的特征值 \( \lambda_1 \ge \lambda_2 \ge 0 \)
   - 定义 `isotropy_ratio = λ2/λ1`，范围 \((0,1]\)
   - **越大表示越“2D”**，越小表示更像一条线（不利于可视化）。

### Top-K（默认 top5）选择逻辑（新增）

我们默认展示 **Top-5**（而不是 Top-20），并提供两种模式：

- `cycle_score`（旧）：按 `cycle_score` 从小到大选 Top-K。
- `pretty`（新，默认）：更贴近“人类读者好看”的排序：
  1) 优先选择满足 `cycle_score <= close_factor` 的“cycle-like”任务（如果数量足够）  
  2) 在这些任务中，按以下优先级排序并取 Top-K：  
     - `turn_p95` 小（少尖角/少折返）  
     - `isotropy_ratio` 大（避免塌缩成线；等价于惩罚 \(1/(ratio+\epsilon)\)）  
     - `tail_drift` 小（稳定）  
     - `closure_error` 小（更闭合）  
     - `cycle_score` 小（作为 tie-breaker）  
  3) 若 cycle-like 任务不足 K，则用剩余任务里 `cycle_score` 最好的补足 K（保证总能画出 K 条）。

同时，Procrustes overlay 的 **reference seed 默认也从“pretty 的 Top-K”里选第一个**，避免 ref 本身在 2D 上塌缩成线导致整体图不美观。

### 为什么“直接 Procrustes（点对点）”会变难看（重要）

对不同 task 的 limit cycle，tail 轨迹往往存在：

- **phase shift（起点不同）**
- **period 不同 / 速度不同**（同样 200 steps 走完的相位进度不同）

如果直接把第 \(t\) 个点对齐到参考的第 \(t\) 个点（点对点 Procrustes），对应关系会错位。
在这种情况下，最优相似变换常常会选择 **把轨迹缩到很小** 来降低均方误差，于是你会看到“对齐后其它任务变成一小团”，视觉上反而更差。

### 更好的复合对齐（推荐）

为了得到更符合人类直觉的 overlay，我们推荐：

1) **先做相位对齐（circular shift）**：在 2D 轨迹上搜索一个循环平移，使其与参考的相位最接近  
2) **再做 Procrustes（旋转/可选缩放）**：并在对齐前做中心化+RMS 归一化，避免“缩到一点”的退化解  
3) 可选：允许 time reversal（反向遍历）以处理方向相反的环

这类方法可以理解为 “phase-aligned Procrustes”，比直接 Procrustes 更稳定、也更容易得到好看的图。

---

## 必须记录的数据（为了后续 debug 与复现）

对每个 task（一个 level_seed），建议保存一个 `trace.npz`（或分块保存，避免单文件过大）包含：

- **核心轨迹**
  - `hidden`：形状 `[T, H]`（至少保存 full 1000 steps；如果太大可压缩或只存 tail+pre）
  - `actions`：`[T]`
  - `rewards`（若容易获取）：`[T]`
  - `dones`：`[T]`
  - `trial_id`：`[T]`（B 模式）
  - `task_switch`：`[T]`（B 模式）
  - `level_seed`：标量（task id）
- **投影信息（若本 task 图是用 pooled PCA）**
  - `pca`：投影后的 `[T,2]` 或 `[T,3]`
  - `pca_components`、`pca_explained_variance_ratio`
  - `center_mean`（以及是否标准化/scale）
- **环质量指标（直接写到 npz 或旁边一个 json）**
  - `cycle_score`, `period`, `closure_error`, `step_scale`, `tail_drift`, `dominant_freq_ratio`, ...
- **可视化辅助**
  - `env_frame`：该 task 的代表性 RGB frame（建议另存 `env.png`；npz 内可选）
  - `trial_boundaries`：trial/episode 边界 step 索引（方便画分段/着色）
- **复现实验必要参数**
  - `ckpt_path`
  - checkpoint 里 `args` 的关键信息（arch/hidden_size/distribution_mode/no_ret_normalization/reward_mode/meta_trials_per_task/meta_attach_task_id）
  - 运行时参数：deterministic、device、T_total、tail_frac、seed_rng_seed（如果 tasks 是随机采样的）

---

## 输出路径管理（强制：每次运行新建一个完整子文件夹）

后续实现必须满足：

- 每次运行都创建一个新的 `run_dir`（不要把输出散落在当前目录）
- `run_dir` 内包含 config、汇总表、每个 task 子目录、overlay 图、以及失败列表

建议目录结构（在 `dev_gru_claude/` 下）：

```
dev_gru_claude/limit_cycle_runs/
  {recurrent_type}/
    {env_name}/
      {run_id}/
      config.json
      summary.csv
      summary_sorted_by_score.csv
      failures.csv
      overlays/
        overlay_all_tasks_pooled_pca.png
        overlay_top20_tasks.png
        legend.png
      tasks/
        seed_{level_seed}/
          env.png
          trace_full.npz
          trace_tail.npz
          metrics.json
          plot_task_cycle.png
```

其中：

- `run_id` 推荐包含时间戳 + checkpoint step（例如 `2026-01-27_120501_step198836224`）
- `summary.csv` 至少包含列：
  - `env_name, level_seed, steps_collected, tail_steps, cycle_score, period, closure_error, tail_drift, return_mean, ep_len_mean, deterministic, ckpt_path, status`
- `failures.csv` 记录失败原因：
  - `short_episode`, `nan_hidden`, `no_cycle`, `env_error`, `projection_error`, ...

---

## 环境渲染（输出 png）

目标：对每个 `level_seed(task)` 输出一个 `env.png`，用作图像证据与索引。

可行策略（实现时二选一，或都支持）：

- **直接保存 reset 后第一帧**
  - `make_lr_venv(... num_envs=1, num_levels=1, start_level=seed)`；
  - `obs = env.reset()` 得到的是 tensor（已 /255），形状 `[1, C, 64, 64]`（若 attach_task_id 则 C=4）；
  - 取 RGB 通道（忽略 seed 通道），转成 `uint8` 保存 png。
- **使用底层 procgen observe（更“原始”）**
  - 通过 `VecPyTorchProcgen.raw_venv.observe()` 获取 rgb；
  - 适合需要更严格对齐 “ppo_eval.py 的渲染/录制路径” 时使用。

注意：

- 如果启用了 `paint_vel_info` 或 reward shaping 等，会改变观测/动态；渲染必须记录这些配置，避免“同 seed 图不同”的 confusion。

---

## 运行方式（terminal 必须使用 conda 环境 `ede`）

所有后续脚本执行统一要求：

```bash
conda activate ede
```

在现有脚本上做最小复现（示例，GRU pipeline）：

```bash
conda activate ede
python /root/backup/kinematics/dev_gru_claude/plot_gru_limit_cycle_claude.py \
  --env_name jumper \
  --ckpt_path /root/logs/ppo/meta-rl-jumper-gru-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_198836224.tar \
  --recurrent_type gru \
  --latent state \
  --collect_all_trials \
  --max_env_steps 1000 \
  --tail_steps 200 \
  --out_dir /root/backup/kinematics/dev_gru_claude/limit_cycle_runs/gru/jumper/_scratch
```

说明：

- 这里 `--tail_steps` 是现脚本用于检测的 tail window，不等价于“最后 20%”规则；新管线要把两者解耦（一个用于评估窗口，一个用于绘图/保存尾部片段）。

Mamba pipeline（推荐用 `--run_pipeline`，并建议从 `--latent output` 开始看）：

```bash
conda activate ede
python /root/backup/kinematics/dev_gru_claude/plot_mamba_limit_cycle_claude.py \
  --env_name coinrun \
  --ckpt_path /root/logs/ppo/meta-rl-coinrun-mamba-easy-step1024-n1k-trial10-gpu1-test-version=lr2e4/model_step_121372672.tar \
  --run_pipeline \
  --latent output \
  --T_total 1000 \
  --tail_frac 0.2 \
  --max_tasks_to_try 50 \
  --seed_start 0 --seed_end 500 \
  --overlay_method pooled_pca
```

RNN pipeline（和 GRU 很像，建议 `--latent state`；输出会在 `limit_cycle_runs/rnn/<env>/...`）：

```bash
conda activate ede
python /root/backup/kinematics/dev_gru_claude/plot_rnn_limit_cycle_claude.py \
  --env_name jumper \
  --ckpt_path /root/logs/ppo/meta-rl-jumper-rnn-easy-step1024-n1k-trial10-gpu0-lr2e4/model_step_191758336.tar \
  --run_pipeline \
  --latent state \
  --T_total 1000 \
  --tail_frac 0.2 \
  --max_tasks_to_try 50 \
  --seed_start 0 --seed_end 500 \
  --overlay_method pooled_pca
```

---

## 实现注意事项（常见坑）

### 1) attach_task_id 的一致性

训练时若 `meta_attach_task_id=True`，观测通道为 4，且 seed 通道值是 float seed（不归一化）。

采集时必须保证：

- policy 的 `obs_shape` 与训练一致（否则 load_state_dict 可能成功但语义错，或直接报错）；
- seed 通道拼接方式与 `level_replay/envs.py: VecPyTorchProcgen._attach_seeds` 一致。

### 2) masks 的一致性（RL\(^2\) 关键）

meta-RL 语义下：

- **task boundary（task_switch=True）**：masks=0（reset hidden）
- **trial boundary（episode done）**：masks=1（不 reset hidden）

如果采集脚本不遵守这个语义，得到的“环/吸引子”证据会不可信（因为不再对应训练时的内在状态演化）。

### 3) episode 太短 / 不收敛

必须做“失败管理”而不是 silent skip：

- task 的可用步数不足（例如不足 1000）要记录为失败；
- cycle score 很差要记录为 `no_cycle`（但仍可保存轨迹供 debug）；
- hidden 出现 NaN/Inf 要立刻标记，并保存前后少量上下文。

### 4) overlay 图必须用同一投影 basis

如果每个 task 单独 PCA，再叠加会导致“视觉上像一堆乱线”，无法证明“多任务下存在共同环结构”。

overlay 强制使用 pooled PCA（或显式说明其他对齐方法），并保存该 basis 以可复现。

---

## 后续 coding agent 的最小实现清单（建议）

后续实现可以拆成两个脚本（或一个脚本两阶段）：

1. `collect_limit_cycles.py`
   - 输入：`env_name`, `ckpt_path`, `task_seed_list`（或 seed_range + max_tasks_to_try + rng_seed）、`T_total`, `tail_frac`, `meta_mode(A/B)`, `meta_trials_per_task`, `deterministic`
   - 输出：上述 `run_dir` 全目录 + trace/metrics/summary
2. `plot_limit_cycles.py`
   - 只读 `run_dir` 里的 trace + basis，生成 per-task 图、overlay 图、legend、summary 排序图

（也可先只做 1，采集时同步画图；但长期维护更建议“采集/画图分离”。）

---

## 你当前两个问题的应对策略（在实现里落地）

### 问题 1：不同 task 差异大、环形态很扭曲

落地手段：

- per-task 图：允许 per-task PCA，看“各自的环”；
- overlay 图：强制 pooled PCA（同 basis），并尝试：
  - 对每个 task 做 `hidden` 的中心化（减均值）；
  - 可选：做标准化（除以全局 std）以减轻尺度差异；
- 在 `summary.csv` 里把“投影方式/中心化方式”写清楚，避免后续误读。

### 问题 2：不一定收敛、不一定形成极限环

落地手段：

- 对每个 task 输出一个 `status`：
  - `ok_cycle` / `ok_no_cycle` / `fail_short` / `fail_nan` / `fail_env`
- 仍保存 `ok_no_cycle` 的尾部轨迹（方便分析为什么不成环）
- 用环质量指标（score/closure/drift/freq）排序，优先展示 top-K “最像极限环”的任务；并把失败比例作为结果的一部分报告（这本身也是实证结论：哪些环境更容易出现稳定吸引子）。

---

## 附：与当前代码一致性的核对点（实现时逐条自检）

- checkpoint 读取字段：`model_state_dict`、`args`
- policy 构造：`Policy(... recurrent=True, hidden_size, recurrent_type="gru")`
- obs 通道：是否附加 seed 通道（meta_attach_task_id）
- masks：task_switch 才 reset hidden
- env 构造参数与训练一致：
  - `distribution_mode`（easy/hard）
  - `no_ret_normalization`
  - `paint_vel_info`
  - `use_sequential_levels`
  - reward shaping 相关参数（若训练时启用）

