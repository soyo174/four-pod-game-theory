# Four-Pod Game Theory · 四艇博弈

**两艘艇怎样共同守住保底，又能在对手走错时稳定兑现？**

双方各控制两艇，同时发令。每队看得到公开的四艇读数，记得自己下过的命令，看不到对手本手的选择。推力、转向、碰撞和剩余赛程共同决定双方还来得及做什么。这份研究从这些约束出发，推导联合策略、最强单边反制，以及有限计算能证明的最优差。

[从四轮算例读起](docs/18-worked-four-rounds.md) · [数学裁判](docs/02-mathematical-referee.md) · [全场定理](docs/11-finite-round-guarantees.md) · [800 与 50 毫秒](docs/28-time-budgets.md) · [复核与数据](docs/29-verification.md)

[一对一拦截与可保证延误量](research/interception/README.md) · [45 个入射速度的延误临界值](research/interception/velocity/README.md) · [从两艇局面反推最早保证拦截时刻、位置和指令](research/interception/reverse/README.md) · [PodGraph-v2 与五层无全局四艇博弈架构](research/podgraph_v2/README.md)

## 从最后一手到整场四艇博弈

在双路碰撞的指定末手入口，A 最高保底为半分。沿同一轨迹提前一手开始自由决策，A 可以让两艇先向右各推 30，再向内各推 200，保证严格胜。由此可以证明，[这类公开必胜局面可以直接结算](research/atg/04_global_zh.md)，原先在局部必查的反制也可能全部退出整局首次偏离集合。

[算术张量几何研究](research/atg/README.md)进一步求解了一场含 36 次同时选路的 500 手受限比赛，得到保底 $511/512$，并计算了覆盖所有首次偏离时的条件胜率。双方从发车起都能任意下令时的根值仍未求出。

[68 页研究报告](research/atg/output/pdf/ATG_multiround_zh.pdf) · [赛程与策略](research/atg/14_walk_zh.md) · [解除约束的检验](research/atg/21_release_zh.md) · [复核程序与证据](research/atg/22_reproduce_zh.md)

## 从博弈规则生成决策程序

**现在可以定下哪些双艇动作，仍有办法守住整场目标？** [合格策略的可延拓集合](research/decision/README.md)把这个问题写成逐手可核对的约束，给出从可行解恢复联合发令的方法。

- [按双方实际信息消去未来](research/decision/01-extension.md)给出一般递推和可直接判胜的物理条件。
- [末两手的九类概率](research/decision/02-endgame.md)从 40,401 个推力对中推出可先承诺的分组质量，并给出不能随意替换组内动作的反例。
- [连续多次选路](research/decision/03-course.md)在受限的 500 手赛程中求当前分工概率区间，说明怎样在不列出全部路径时延续混合策略。

## 保留全部可延拓关系，需要传多少信息

[最小计算结构与压缩误差](research/compression/README.md)给出连续、可继续混合的策略摘要在每条树边上的最小维数，并对整棵树检验同一份计划能否守住保底与各项条件胜率。

- [固定全部首推概率](research/compression/05-pairs.md)时，指定第 498 手入口的 40,401 个格恰分为 25 类，十个命中概率足以精确求保底。[减少一个坐标](research/compression/05-threshold.md)至少要允许约 15.86 个百分点的最坏保底差。
- [双路末手的 200 万条私有记录](research/compression/04-contact.md)在固定均匀旧分布、保底半分时，逐项允许少报 0.001 的条件胜率，最少需要 998 个连续坐标。[先保护额外收益](research/compression/04b-priority.md)会改变可压缩的范围。

[计算树的充要条件](research/compression/03b-computation.md) · [线性规划规模](research/compression/07-factorization.md) · [复核脚本](research/compression/checks/verify_all.py)

## 从四艇碰撞到批量反制

[单回合决策编译与批量反制](research/compiler/README.md)从部分策略补全出发，推导六对艇的接触关系、四端张量表示费用和给定联合抽签后的全部反制收益。指定构型可精确做到二次计算，一般连撞下的零误差近二次算法仍是开放问题。

[物理与脱困](research/compiler/03-physics.md) · [算术张量几何](research/compiler/05-square.md) · [批量计算](research/compiler/06-batch.md) · [离线合订版](research/compiler/index.html)

## 核心问题

我们把目标依次分成三步。

1. 先对对方一切合法策略，守住可实现的最高最低得分。
2. 在所有最优防守中找出第一次离开其支持并集的动作。把该动作所在局面能否出现，和出现后我方能否赢下分开计算。
3. 在不降低原保底、满足约定覆盖的条件下，最大化所有这类偏离中最弱的条件胜率。偏离后依旧允许对手作最强补救。重新求解必须接回已执行前缀和祖先承诺。

## 最重要的结果

|问题|回答|适用范围|
|---|---|---|
|怎样发现遗漏的策略|对非负反制权重做最优响应，逐次加入能提高上界或下界的联合计划。固定目标可用一份可行混合与一组分离权重互证。|有限规则、双方完美记忆，按实际信息分别选择|
|两艇是否应独立抽签|一个双路接触残局中，独立选择的最高保底为 $(3-\sqrt5)/2$，共用一个私有公平位可达 $1/2$。|可从正常发车走到的特定末手|
|能否把所有有用反制先列成小表|同一公开入口的一段隐藏角范围内，[第 21 章的上下界](docs/21-critical-directions.md)经[后续整数证书](research/atg/prior/02_exact_count_zh.md)收紧，最坏的必要检验组数恰为 128,424,321。|有符号 21 位目标、给定旧历史、数学裁判实数公式|
|很多反制是否一定要很多招|能单独命中每种旧记录时，两条联合发令公式加一条概率公式就可求解。均匀旧分布只需两张确定表。若要覆盖未来所有非负偏好，偶数 $m$ 个等重标签恰需 $\binom{m}{m/2}$ 张固定纯表。|已证明的单点反制族，$m$ 为旧标签数|
|未知旧分布需读多少|当前质量外再均匀抽查六次，精确保住半分并保留至少 $1457/1458$ 的最优额外收益。限定标记接口下这个比例取等。|能准确读数和抽样的单点反制族，非整场胜率|
|何时能报整场精度|有真实可执行计划及双向证书时可报两项最优差。每轮费用、方向覆盖及分母已证时，还可由有限轮公式提前给出误差上界。|任意符合模型的有限地图，时间表按条件计算|

## 从一个局面看懂整套方法

[两路碰撞](docs/16-paired-contacts.md)把我方动作压成大小推力两种联合选择。最高保底要求在旧分布上各占一半。旧记录 $i$ 的质量为 $\lambda_i$，令 $t_i$ 是在该记录上共同选小推力的联合质量。有些对方指令只有在特定的一批旧记录上会额外输掉。把这批记录记为 $W_\beta$，就得到

$$
\max_{0\le t_i\le\lambda_i,\ \sum_i t_i=1/2}
\left(\frac12+\min_{\beta:W_\beta\ne\varnothing}\sum_{i\in W_\beta}t_i\right).
$$

如果每个单点都能被对手分别挑出，最优值为

$$
p^*=\frac12+\min\left(\min_i\lambda_i,\frac1{2m}\right).
$$

[一般区间的反制链](docs/23-interval-allocation.md)解释没有单点时如何求解。[四轮演算](docs/18-worked-four-rounds.md)展示只有两个标签时如何让相冲突的检验同时达标。可达实例用于证明算法必须能处理什么，无法单凭一段存在的发车轨迹推出对手会允许我们强迫进入。

## 时间与结论的边界

在已证明可行的策略域中，若有 $d$ 个完整方向、每个测试分母至少为 $\rho>0$、每轮定价误差至多 $\delta$，且未丢失反制质量，[有限轮构造](docs/11-finite-round-guarantees.md)在 $T$ 轮后给出

$$
\text{最优差}\ \le\ \delta+\sqrt{\frac{\log d}{2T\rho}}.
$$

保底阶段取 $\rho=1$。条件阶段要先严格锁定原保底。若已证明有更短的物理解或更窄的反制证书，取更紧的界。这里的 $T$ 计完整的生成与核验轮数，一次物理推进不能代替一轮。单给 800 ms 或 50 ms 不能推出任意地图的统一小数。

本仓库是一份由人提出问题、与 AI 协作推导和整理的数学研究稿，包含证明、构造和有限算术核算。没有发布比赛机器人、平台对局记录或硬件实测结果。规则是显式建模假设。若平台的数值精度或结算分支不同，需要重新核准相应物理不等式。

## 阅读路径

### 01　问题与规则

- [多重威胁、最晚选择及竞速代价](docs/01-threats-and-timing.md)
- [明确的数学裁判与四艇可达性](docs/02-mathematical-referee.md)
- [从历史相容表到线性响应张量](docs/03-information-and-tensors.md)
- [无接触时的隐藏角度与整数分界](docs/04-free-flight-angles.md)

### 02　完整博弈的求解

- [什么叫覆盖全部有效反制方向](docs/05-covering-counterstrategies.md)
- [只保指定承诺时的可行性与支撑数](docs/06-sparse-witnesses.md)
- [逐回合重算及安全接回](docs/07-safe-resolving.md)
- [按可达分组、几何维数和未决质量给上界](docs/08-growth-bounds.md)
- [不同观测何时可以复用一份随机数](docs/09-shared-randomness.md)
- [保持线性约束的取整和稀疏分解](docs/10-rounding-with-constraints.md)
- [逐轮生成计划的全场最优差](docs/11-finite-round-guarantees.md)

### 03　从发车构造的可达实例

- [两手必撞，保底为零仍可兑现所有首次偏离](docs/12-two-turn-endgame.md)
- [两手实例的完整物理排除](docs/13-two-turn-physics.md)
- [单路混合残局的可达性和隐藏状态](docs/14-single-contact-reachability.md)
- [为何中间推力 11 不能丢掉](docs/15-single-contact-game.md)
- [双路同时碰撞，独立抽签损失多少](docs/16-paired-contacts.md)
- [旧角度分布与最优混合](docs/17-inherited-distributions.md)
- [从实际反制到四轮上下界取等](docs/18-worked-four-rounds.md)

### 04　上亿个方向与小族策略

- [从两路舍入门槛构造单位矩阵](docs/19-separating-directions.md)
- [分母上限、二次增长和留距](docs/20-rational-spacing.md)
- [全部合法命令下的必要检验数上下界](docs/21-critical-directions.md)
- [大规模构造的分组和逐段核算](docs/22-matching-certificate.md)
- [一般支持上的最强反制链及直接分配](docs/23-interval-allocation.md)
- [单点反制族的精确值与支持误差](docs/24-singleton-value.md)
- [同时覆盖所有惩罚偏好的复杂度](docs/25-covering-all-preferences.md)
- [接管未知旧分布的查询障碍](docs/26-reading-an-unknown-prior.md)
- [只读取当前质量及少量抽查的最优误差](docs/27-six-probe-policy.md)

### 05　时间和验证

- [首回合 800 ms、普通回合 50 ms 的换算](docs/28-time-budgets.md)
- [独立复核步骤与全部数据目录](docs/29-verification.md)

## 复核资料

原 29 章配有 29 张 CSV，共 25,976 条数据行。多回合研究的[证据与复核说明](research/atg/README.md)另列。每篇标出可达性、给定旧分布、数值余量或时间费用等前提。大数属于可复算的有限核验，未作机器形式化证明。相关经典方法的出处在对应推导内给出。
