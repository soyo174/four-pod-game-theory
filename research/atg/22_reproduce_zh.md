# 原文、计算证书与复核

## 22.1　推导依据

采用 OpenAI 的 [Arithmetic tensor geometry 原论文](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf)，版本为 2026 年 12 月 11 日公布的 104 页 PDF。前一份研究的[原文导读](prior/04_paper_zh.md)按证明依赖梳理了全文。本次用到的共享指标、平面谱与稳健比较分别接到第 5、6、9、12、16、20 节。文件指纹、原文版本和源码链接见 [来源记录](prior/SOURCES.txt)。几何预算是本报告按原论文的线长与对数维数规则归一化的量。

赛车基准是 [soyo174 的 Four-Pod Game Theory](https://github.com/soyo174/four-pod-game-theory/tree/f646dd69c9932a69af7fcc45cb57bfb6d2a85528) 提交 `f646dd69c9932a69af7fcc45cb57bfb6d2a85528`。以 [02 数学裁判](https://github.com/soyo174/four-pod-game-theory/blob/f646dd69c9932a69af7fcc45cb57bfb6d2a85528/docs/02-mathematical-referee.md)、[05 联合反制](https://github.com/soyo174/four-pod-game-theory/blob/f646dd69c9932a69af7fcc45cb57bfb6d2a85528/docs/05-covering-counterstrategies.md)、[16 双路接触](https://github.com/soyo174/four-pod-game-theory/blob/f646dd69c9932a69af7fcc45cb57bfb6d2a85528/docs/16-paired-contacts.md)为直接基准。第 4 节使用完美记忆下的自身序列流量和有限极小极大，背景可参阅 [Koller、Megiddo 与 von Stengel](https://pdfs.semanticscholar.org/5ec2/6550509b747e3b213206b0eb668a25e9d249.pdf) 及 [von Stengel 的对偶性讨论](https://arxiv.org/abs/2205.11196)。

第 14 节引入的合法选路协议、第 17 至 20 节的数值和第 21 节的放开检验，均为本次基于仓库规则的推导。原论文没有讨论这场赛车。文中“精确”表示在指定有限模型下有互相匹配的证明或整数计算，不意味着已获同行评议或形式化证明，也不表示已经检索并确认学界优先权。

## 22.2　从压缩包复核

在解压后的研究目录运行。建议 Python 3.12。Python 代码只用标准库，勿开启 `-O`。完整模式还要支持 `__uint128_t` 的 C++17 编译器，可用 `CXX` 指定 GCC 或 Clang。所有本地读写都在研究目录及其子目录中。

|命令|执行内容|
|---|---|
|`python -B verify_all.py`|重算多回合各组。使用随包分数对统计，旧末手证书做快速检查|
|`python -B verify_all.py --certificate`|另从整数分母重建分数对，并核验旧证书的 128,424,321 组必要检验|
|`python -B verify_all.py --rebuild`|再从头生成旧证书的整数路径，逐位比较|
|`python -B verify_all.py --rebuild --repo PATH`|还将 `PATH` 下相应仓库版本的轨迹、事件及证据表交叉核对|

`--write` 用于生成衍生证据，日常复核无需加它。`data` 保存轨迹与证书，`results` 保存计算摘要和大整数，`prior` 保存前一份研究及其原始整数证书。打包时附全文件 SHA-256 清单，临时编译文件不入包。HTML 内嵌公式字体，可离线阅读，解压后才能访问各本地证据链接。建议先在浏览器中打开同目录的 [逐步选路](walk_zh.html) 或 [末两手推力图](pair_map_zh.html)。

## 22.3　逐项查阅

|要复核的问题|首选文件|
|---|---|
|双方全程自由时哪些结论仍成立|[放开约束检验](results/pulse_release.json)、[公开必胜](results/public.json)、[真实接触](results/contacts.json)|
|最早的一次选路如何改变胜负|[第 41 手不加推](data/pulse_hold.csv) 与 [加推](data/pulse_missed.csv)|
|任意剩余轮数的值|[逐步选路](walk_zh.html)、[状态及后继](data/pulse_value.csv)、[种子逐对测试](results/pulse_game.json)|
|为何必须分开 0 与 360|[艇号与高推力读数](data/pulse_high.csv)、[低推力方向](results/pulse_final.json)|
|保底、覆盖、条件严格胜率|[权重证据](results/pulse_front.json)、[最小熵](results/pulse_entropy.json)|
|最优面的几何和完整偏离条数|[分段整数](results/pulse_exact.json)、[宽界](results/pulse_atg.json)、[不同算法回放](results/pulse_audit.json)|
|最后两手有哪些推力组合能赢|[可交互的 40,401 格](pair_map_zh.html)、[完整判定](data/free_pairs.csv)|
|物理回放、线性预算与一般递推|[回放](results/replay.json)、[加权近似](results/singular.json)、[张量](results/tensor.json)、[秩](results/rank.json)、[博弈](results/game.json)|

**核验层次。** 主物理证书对连续变量用向外区间和可检验的不等式，对整数选择用分组、分类及精确计数。随机压力测试和浮点重放仅用于独立检查。新程序的校验以每组断言及计算输出与存档比较为准。没有穷举整张自由根局，未处理的自由策略若触发仓库未定出口，第 4 节一般结论要按每种固定赋分分别使用。
