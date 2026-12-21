# 四艇多回合博弈中的算术张量几何

[返回四艇博弈](../../README.md) · [多回合报告 PDF](output/pdf/ATG_multiround_zh.pdf) · [末手报告 PDF](prior/output/pdf/ATG_racing_zh.pdf) · [原论文导读](prior/04_paper_zh.md) · [计算证书索引](22_reproduce_zh.md)

从[双路碰撞](../../docs/16-paired-contacts.md)出发，我们研究一条末手反制在什么时候仍会影响整局。最容易观察的例子在[第 14 节](14_walk_zh.md)。发车后第 41 手（从 0 计），只改 B1 是否多推 1，此后相对指令相同。这个单位的位移保留到最终碰撞，胜者从 B 变成了 A。两条 500 手回放可逐行比较，[B1 滑行](data/pulse_hold.csv)和 [B1 加推](data/pulse_missed.csv)。

## 三个问题，各自的适用范围

|问题|结论|范围|
|---|---|---|
|局部反制是否必须保留到整局|在指定的第 498 手公开入口，A 有统一必胜策略。可直接结算这棵子树，内部不再有整局首次偏离。|见[第 1 节](01_open_zh.md)的读数、历史与资源条件，以及[第 4 节](04_global_zh.md)的一般定理。|
|从发车能否给出精确保底|A 的最高保底为 $511/512$。只需再允许第 498 手两艇各推 30，保底就变成 1。|采用[指定的 500 手选路协议](14_walk_zh.md)。[双方全程自由的根值](21_release_zh.md)仍未知。|
|保留每个对手错误的身份要付出多少代价|[第 20 节](20_tensor_zh.md)计算了跨 38 个决策层的首次偏离数和线性张量表示预算。|采用指定的三端输入输出约定。预算不提供程序运行时间或胜率估计。|

运动与得分遵循[数学裁判](../../docs/02-mathematical-referee.md)。保底和条件胜率由物理分析、极小极大与整数核验给出。OpenAI 的 [Arithmetic tensor geometry](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf) 提供了度量线性表示及近似误差的工具。本文的赛车构造与推导属于本仓库的研究。

## 离线交互与阅读

克隆仓库或下载并解压 [GitHub 源码包](https://github.com/soyo174/four-pod-game-theory/archive/refs/heads/main.zip)，在浏览器中打开本目录的 HTML 文件。GitHub 文件页默认展示源码。

- [逐步选路](walk_zh.html) 可切换到“临界 8 次”，分别尝试两队选择相同和不同的艇，比较下一状态的保底。
- [双艇首推配对图](pair_map_zh.html) 可以查询 40,401 种推力组合。
- [多回合报告网页版](ATG_multiround_zh.html)和[末手报告网页版](prior/ATG_racing_zh.html)内嵌公式字体。保留目录结构即可跳转到本地证据。

## 按主题阅读

|主题|对应章节|
|---|---|
|末手研究|[前一份研究](prior/README_zh.md) · [128,424,321 组必要检验](prior/02_exact_count_zh.md) · [原文与版本](prior/SOURCES.txt)|
|从末段向前求解|[1 公开必胜](01_open_zh.md) · [2 首推配对](02_projection_zh.md) · [3 联合随机](03_random_zh.md) · [4 首次偏离与整局删减](04_global_zh.md)|
|算术张量几何|[5 表示与误差](05_atg_zh.md) · [6 跨回合的响应张量](06_marked_zh.md) · [7 两艇间的秩](07_rank_zh.md)|
|从发车构造历史|[8 复位与碰撞](08_loops_zh.md) · [9 整局得分](09_root_zh.md) · [10 记忆](10_memory_zh.md) · [11 隐藏推力](11_blind_zh.md) · [12 私有角度](12_private_zh.md) · [13 有效偏离](13_active_zh.md)|
|500 手受限赛程|[14 同时选路](14_walk_zh.md) · [15 最优防守](15_frontier_zh.md) · [16 历史与反制](16_full_zh.md) · [17 末手记录](17_records_zh.md)|
|整局的三个指标|[18 覆盖与条件胜率](18_curve_zh.md) · [19 最小熵](19_entropy_zh.md) · [20 表示预算](20_tensor_zh.md)|
|检验与证据|[21 解除限制](21_release_zh.md) · [22 复核与数据](22_reproduce_zh.md) · [结果目录](results/)|

## 从仓库根目录复核

建议使用 Python 3.12。默认运行使用 Python 标准库，保留断言，核对 34 组结果及前一份末手证书的摘要。

```sh
cd research/atg
python -B verify_all.py
```

如需独立生成末手路径、逐位比较整数证书，并交叉检查仓库根目录的原始 CSV，可在同一目录使用以下完整模式。需安装支持 `__uint128_t` 的 GCC 或 Clang，可通过 `CXX` 指定编译器。

```sh
python -B verify_all.py --rebuild --repo ../..
```

[SHA-256 清单](MANIFEST.sha256)覆盖两份研究包的 150 个原始文件。仓库另加本页、换行规则及临时文件忽略规则。上述复核属于计算机辅助核验，未进行形式化证明或线上比赛验证。
