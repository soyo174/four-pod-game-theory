# PodGraph-v2 与五层无全局四艇博弈架构

本目录记录将本仓库的数学推导（[单回合编译与接触预筛](../compiler/README.md)、[一对一必撞支撑与延误下界](../interception/README.md)、[9 格整数位移逆像](../interception/reverse/README.md)）接入可验证的零全局五层求解架构与计划条件四艇关系网络（**PodGraph-v2**）的完整设计、数学不变式与复核源码。

详细架构与网络规格见 [spec.md](spec.md)，下一阶段面向全胜 `v69eq` 的 **PodGraph-v4 大容量双速架构小目标报告** 见 [roadmap_v4.md](roadmap_v4.md)。

## 1. 核心设计目标与数学不变式

1. **五层零全局状态架构（`src/`）**
   - **L1 物理与观测**（`src/core/`）：无全局单例的 4 艇精确物理、`PreparedPod` 六对接触预筛 `O(1)` 缓存、`Public` 公开历史与 `TeamCommitment` 跨回合承诺上下文。
   - **L2 几何与零漂移特征**（`src/geometry/`）：巡航凸包 `SoloReach`（`O(1)` 赛道后缀预计算 + 平方距离无开方筛选）、`computeMustHitMargin`（旋转递推免三角函数循环）+ 1D 双分支延误下界 + 9 格整数位移逆像、`cleanFinish` 与 1 手精确整数过门续钟检查、四艇 64 维 / 十二边 32 维特征提取 `features_v2.hpp`。
   - **L3 可插拔评估与战术提议**（`src/proposer/`）：统一 `IModel` 接口、`PodGraphV2Backend`（FP32 参考）与 `PodGraphV2Avx2Backend`（溢出安全 AVX2 INT8/S16）、双分支角色等变策略 `evalSidePolicyDual()`、`Menu` 带来源标签动作槽。
   - **L4 两段式序列博弈求解**（`src/solver/`）：信息集 `Scout + tune + Growing (depth 12) + trust + CFR+` 序列式零和求解器（给出严格对偶上下界 $\text{lo} \le v \le \text{hi}$），配合 `<1 ms` 1-ply 单纯形 `Duel` 兜底。
   - **L5 离线管线与单文件打包**（`src/tools/`, `src/train/`, `src/app/pack.py`）：FP16 紧凑分块预处理、双模型全显存并发训练、order-0 rANS 无损压缩 + 15-bit CJK BMP（`0x4E00..0xCDFF`，无代理项/无 bidi 控制符）单文件 `<100,000` UTF-16 打包器。

2. **严格对称性与无溢出量化保证**
   - **队交换严格反对称**：设交换两队 $\{0,1\} \leftrightarrow \{2,3\}$，价值头计算 $u_{TU} = \phi(E_T, E_U)$、$u_{UT} = \phi(E_U, E_T)$，令
     $$w = w^\top u_{TU} + b_w + \alpha\,\Delta_{\text{prog}},\quad l = w^\top u_{UT} + b_w - \alpha\,\Delta_{\text{prog}},\quad d = d^\top (u_{TU} + u_{UT}) + b_d,$$
     由结构保证 $v(\text{swap}(s)) = -v(s)$（实测误差 `0.00e+00`）。
   - **队内双艇置换不变 / 角色分支等变**：队级池化采用 $[h_a + h_b,\, |h_a - h_b|]$；策略头同时评估 $(2s, 2s+1)$ 与 $(2s+1, 2s)$ 两个有序角色分支并用 `softmax` 组合角色先验，消除硬编码领跑/支援角色错位。
   - **镜像反射等变**：给定精确符号翻转索引集合，左右镜像输入误差 `maxPodErr = 0.00e+00`。
   - **AVX2 INT8 数学无溢出界**：隐层激活量化到 $u_8 \in [0, 127]$、逐通道权重量化到 $w_8 \in [-127, 127]$，任意一对乘加和满足 $|u_0 w_0 + u_1 w_1| \le 2 \times 127^2 = 32258 < 32767$，故 `_mm256_maddubs_epi16` 在任意输入下严格不发生 16 位饱和溢出，随即由 `_mm256_madd_epi16(..., 1)` 扩宽至 32 位整型累加。

## 2. 计划条件四艇关系网络（PodGraph-v2）

针对早期小容量图网络的四个结构瓶颈：
1. **容量瓶颈**：升级为 `Fast (H=64, R=32, L=2, polH=64)`（`87,077` 参数）与 `Std (H=96, R=32, L=2, polH=96)`（`160,581` 参数）。
2. **显式团队意图与未来计划**：团队嵌入 $E_T \to z_T \in \mathbb{R}^{32} \to \text{Plan}_A, \text{Plan}_B \in \mathbb{R}^{16}$，由真实物理未来轨迹监督（4 手位移/速度、过门 ETA、8 手内碰撞对象与减速标签）。
3. **计划条件联合策略**：策略头显式接收 $[E_T, z_T, h_A, h_B, \text{Plan}_A, \text{Plan}_B]$，在双分支 98 槽物理指令分组交叉熵下联合训练。
4. **跨回合承诺**：`X_pod[58..63]` 编码上一手角色与目标承诺，训练期施加 40% Commitment Dropout 与 50% 精确镜像增强；搜索树深层与叶节点价值评估统一置空承诺，避免过期坐标与反对称破缺。

## 3. 复核实验与实测指标

> 本节汇总在 15,355 局对称自博弈（8,786,156 条样本，536,156 条独立验证集，严格剔除 5,167 局非对称局）上的离线训练、AVX2 核对与本地严格裁判验证结果。

### 3.1 推理吞吐与量化核对（单核 AVX2, 64 真实局面）

| 模型配置 | 参数量 | INT8 体积 | FP32 耗时 | AVX2 INT8 耗时（加速比） | 特征耗时 | 价值 MAE | 队/艇交换误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fast (64/32/2)** | 87,077 | 89,912 B | 54.06 µs | **5.56 µs（9.72x）** | 1.58 µs | 0.00910 | `0.00e+00` |
| **Std (96/32/2)** | 160,581 | 164,088 B | 109.67 µs | **7.28 µs（15.07x）** | 1.58 µs | 0.00634 | `0.00e+00` |

### 3.2 单文件打包（`<100,000` UTF-16 码元）
- `Fast (64/32/2)` 经 order-0 rANS（`82,228 B`, 91.5%）+ 15-bit CJK BMP 编码（`43,858`）+ 词法宏压缩源码（`47,108`）后总计 **`90,966 / 100,000` UTF-16 码元**（零编译告警，固定迭代 `--fixed 64` 逐字节完全一致）。

### 3.3 离线训练与本地严格裁判复核结果

在 15,355 局对称自博弈（8,250,000 训练 / 536,156 独立验证，6 轮预训练 + 4 轮 `pol_weight = 2.5` 策略精调）上的最终验证指标：

| 模型 | 验证集 `qMSE` | `zMSE` | `polCE` | `top1` | `plan` | 相对同框架 `V118Backend` 8 局对测（严格裁判） | 普通回合 `p50 / max` (`over50`) |
|---|---:|---:|---:|---:|---:|---|---:|
| **Fast (64/32/2, 5.56 µs 打包版)** | `0.00774` | `0.6631` | `2.2042` | `54.1%` | `0.4866` | `3-0-5 (37.5%)` *(从提速前 `1-0-7` 提升 3 倍)* | `42.26 / 44.12 ms (0)` |
| **Std (96/32/2, 7.28 µs AVX2)** | **`0.00726`** | **`0.6619`** | **`2.1834`** | **`55.4%`** | **`0.4800`** | **`3-0-5 (37.5%, 0 故障)`** | `42.14 / 43.49 ms (0)` |

> 阶段性结论与后续边界：上述结果属于 **Phase 1（基于对称 V118 自博弈的离线蒸馏与轨迹监督）**，单凭 Phase 1 已在同框架下追近至 `37.5%` 胜率、普通回合 0 超时。下面给出 Phase 2 分布式树搜索 League RL 与 GPU 融合连续控制 RL 的完整实验记录。

### 3.4 Phase 2：分布式三角色 League 树搜索强化学习

对应源码：`src/tools/league_selfplay.cpp`、`src/train/league_loop.py`、`src/train/distributed_league_colab.py`。

- **三角色防污染联进化架构**：
  1. **Main (`Std 96/32/2`) 对称自博弈**：同时监督零和价值（`WDL + q_root`）、98 槽分组均衡策略与真实 4–15 手未来轨迹 `Plan_GT`。
  2. **Exploiter (`Fast 64/32/2`) 对抗猎手**：在提议层开启激进拦截/守门偏置专门寻找 `Main` 盲区；`Main` 应对 `Exploiter` 的对局仅监督策略与未来计划（掩码价值头），防止非对称胜率污染零和价值校准。
  3. **历史池 + `V118` 陪练 & `Fast` 学生同步蒸馏**：防止剪刀石头布循环遗忘，同时把 League 策略同步压缩到 `<100k` UTF-16 可提交的 `Fast (64/32/2)` 模型。
- **集群规模与实测结果**（36 线程异构集群 = 3 台 Colab High-RAM VM + 本地 12 线程，3 代共 `3,144` 局完整 `--fixed 192` 均衡自博弈，`1,149,000+` 条 `PV2H` 样本，总消耗 `4.10` CU）：
  - **同计算预算（`--fixed 192`）**：
    - `Main Gen 2` vs `V118Backend`（64 局门控 + 120 局陪练合计 184 局）：**`110-0-74 (59.8%, +68 Elo, p < 0.004)`**（相比 Phase-1 的 `50.0%` 显著突破老师上限）。
    - `Main Gen 2` vs `Main Gen 1`（48 局）：**`26-0-22 (54.2%)`**。
  - **AVX2 INT8 核对（64 真实局面）**：`valMAE = 0.01114`、`top1Match = 60/64 (93.8%)`、`teamSwapErr = 0.00e+00`、`podSwapErr = 0.00e+00`。
  - **严格 42ms 本地 Go 裁判（`--jobs 1`，0 超时/故障）**：
    - `Main Gen 2` vs Phase-1 `Gen 0`（16 局）：**`10-0-6 (62.5%)`**。
    - `Main Gen 2` vs `V118Backend`（16 局）：`5-0-11 (31.2%)`（相同 42ms 墙钟下因 `Std` 单次推理耗时带来约 `2.6×` 搜索迭代数差距，说明单位时间推理吞吐仍是实盘树搜索核心瓶颈）。

### 3.5 GPU 融合 CUDA 四艇连续控制强化学习（v1 → v2 → v3 消融）

对应源码：`src/rl_gpu/{mpr_env_core.cuh,mpr_env_core_v3.cuh,mpr_cuda_ext.cu,mpr_cuda_ext_v3.cu,train_ppo_gpu.py,train_ppo_v3.py,run_v3_waves.py,test_physics_parity.cpp}`、`src/proposer/continuous_policy{,_v3}.hpp`、`src/app/main_continuous{,_v3}.cpp`。

- **双端位级精确物理引擎**（`mpr_env_core.cuh`, `__host__ __device__`）：经 `test_physics_parity.cpp` 连续 **200 局 / 37,062 回合 / 2,130 次碰撞** 与 `src/core/physics.hpp` 逐回合差分核对：
  - `maxPosErr = 0.0e+00`、`maxVelErr = 0.0e+00`、`maxAngErr = 5.7e-14`、`teamSwapFeatErr = 0.0e+00`。
- **单卡 Tesla T4 吞吐**：4,096 并发环境 × 64 步融合 rollout，峰值 **`993k – 1.55M` 完整三圈局/小时**。

| 版本 | 核心结构与训练规模（单卡 Tesla T4） | 离线内部对测 & 关键诊断 | 严格 42ms Go 裁判（纯 0.06ms / 根部混合搜索） |
|---|---|---|---|
| **v1** | 连续转向/推力 + 离散模式 PPO，200 轮（`311,095` 局，`993k` 局/h，`0.98` CU） | vs 启发式 `87.1%`；vs BC 锚点 `91.5%` | 纯策略 `0-8`；**根部混合 `6-0-2 (75.0%)` vs `V118`**，`0-8` vs `v69eq` |
| **v2** | v1 热启 1,000 轮（`1,662,277` 局，`1.55M` 局/h，`2.27` CU）+ 拦截/护航 Exploiter + 纯终局零和退火 | vs 启发式 `92.9%`；**vs v1 `82.1% (+265 Elo)`**；录像法证暴露 **0 盾塌缩**（`0` 次/局 vs `v69eq` `12–30` 次/局） | 纯策略 `0-8`；根部混合 `7-0-9` vs `V118`（v1+v2 合计 `13-11 = 54.2%`），`0-16` vs `v69eq` |
| **v3** | **精确二次方程危险屏蔽护盾**（`mayCollideWithinTurn`）+ 两阶段显式 **`Plan_A/Plan_B` 4 手预测**（`plan_loss = 0.174`）+ **计划条件连续 Actor** + **跨回合持续承诺 `prevPlan[2][2][12]`**（35% dropout）+ 双角色重盾对抗启发式（`257,940` 参数，4 波 × 150 轮 = 600 轮，`~940k` 局，`1.46M` 局/h，`0.88` CU） | `podSwapErr = 0.00e+00`，`teamSwapErr = 2.98e-08`；vs 双角色重盾启发式 **`90.3% (2881-0-309)`**；Wave 4 vs Wave 3 **`61.8%`**；场均开盾 **`15.8` 次/局**（彻底治愈 0 盾塌缩） | 纯策略 `0-8`（实盘录像 `11–25` 盾/局）；根部混合 `6-0-10` vs `V118`，**`1-0-15` vs `v69eq`（首次对强参考引擎取胜）** |

> 关键发现与后续方向：v3 已经通过危险屏蔽护盾、显式未来计划与跨回合承诺解决了物理级护盾塌缩与角色抖动，并且单卡 T4 即可达到百万局/小时级零漂移训练；当前纯策略实盘的唯一主要上限来自 **BC 冷启动老师仅是手工启发式**。后续将强对局高质量轨迹接入 v3 连续动作 BC 热启，再接 GPU PPO 零和自博弈与 Exploiter 联进化，即可直接把百万局级连续控制探索转化为实盘强力策略。

## 4. 独立复核命令

```bash
# 1. 编译并运行 L1-L4 物理、拦截必撞/延误、9 格整数逆像、特征镜像对称、PodGraph-v2 对称性与求解器对偶证书单测（10/10 PASS）
g++ -O3 -mavx2 -mfma -mbmi2 -std=gnu++17 -Wall -Wextra -Werror \
    research/podgraph_v2/src/tests/test_suite.cpp -o /tmp/test_suite
/tmp/test_suite

# 2. 编译并运行 GPU/CPU 双端位级精确物理一致性差分测试（200 局 / 37,062 回合 / 0 漂移）
g++ -O3 -std=gnu++17 -Wall -Wextra -Werror \
    research/podgraph_v2/src/rl_gpu/test_physics_parity.cpp -o /tmp/test_physics_parity
/tmp/test_physics_parity

# 3. 独立编译检查连续控制推理入口（v1 / v3）与多线程 League 自博弈采集器
g++ -O3 -mavx2 -mfma -std=gnu++17 -Wall -Wextra -Werror \
    research/podgraph_v2/src/app/main_continuous.cpp -o /tmp/mpr_cont_v1
g++ -O3 -mavx2 -mfma -std=gnu++17 -Wall -Wextra -Werror \
    research/podgraph_v2/src/app/main_continuous_v3.cpp -o /tmp/mpr_cont_v3
g++ -O3 -mavx2 -mfma -std=gnu++17 -pthread -Wall -Wextra -Werror \
    research/podgraph_v2/src/tools/league_selfplay.cpp -o /tmp/league_selfplay
```
