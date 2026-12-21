# 四艇博弈中的算术张量几何

**2026 年 12 月 21 日研究稿**　[离线排版版](ATG_racing_zh.html) · [打印版](output/pdf/ATG_racing_zh.pdf) · [原始版本与文件摘要](SOURCES.txt) · [完整复算](05_reproduce_zh.md)

本稿将 OpenAI 的 [Arithmetic tensor geometry](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf) 与 [Four-Pod Game Theory](https://github.com/soyo174/four-pod-game-theory/tree/f646dd69c9932a69af7fcc45cb57bfb6d2a85528) 的双路接触入口结合。主要结果分为三类，证据来源不同。

1. **线性表示及误差。** 同向两路反制给出 $T_{ijk}=\mathbf1_{\{j\le i\le k\}}$。各自沿命令轴差分，得到三端共享标签。由平面谱可计算不等长门槛分段的精确预算，证明为什么额外两层空命令会迫使完整下界。ATG 定理 8.1 和 8.3 进一步提供模 2、混合误差和逐段相关性的保证。
2. **有限构造。** 原第 21 章的范围是 $128\,305\,679\le N_J\le128\,424\,321$。新证书用完两个轴的有效小门槛并加入两个单轴端点，得到 $N_J=128\,424\,321$。这部分来自有理数排序、组合配对和整数核验。
3. **实际决策。** 相同的两艇边际分布和相同张量谱值，可以对应 99.5% 与 51% 两个最优最低条件胜率。关键在于联合支持的极大点。一般区间上的随机记录还可压到一片森林和至多一个不平衡环。

## 六部分正文

**可直接用于回归测试的新结论。** 对同路序的 $m$ 个隐藏记录，若候选模块用固定的门槛联合概率表示胜负，逐条读取条件胜率，验证整张同向表是否正确最少需要 $2m$ 次非空区间测试。允许测试相邻空区间时恰好只需 $2m-1$ 次。均匀偶数情形还可用两张确定保底表逐个检查单点。详见[第 5.4、5.5 节](01_tensor_theorems_zh.md)及[测试生成器](probe_tools.py)。

|正文|要解决的问题|
|---|---|
|[三端线性表示与误差](01_tensor_theorems_zh.md)|哪些结果真正用了 ATG，何时相关性界不能套到原表平均误差上。|
|[必要反制数精确解](02_exact_count_zh.md)|如何把 118,642 项缺口填满，为何两条单轴仍可单独加入。|
|[联合分布与策略反例](03_strategy_zh.md)|如何从真实可报送的六组单艇方向得到三点反例，只有边际时能知道多少。|
|[区间图、整数分配与外幂](06_interval_geometry_zh.md)|为什么精确保留各行与只保共同下限所需分母不同，附录 B 如何计算两组记录的共同变化。|
|[104 页论文导读](04_paper_zh.md)|逐节梳理第 1 至 17 节及两个附录，列出可迁移与尚无条件使用的部分。|
|[复算与证书](05_reproduce_zh.md)|如何从位路径、整数根式比较和锁定的上游输入独立核查。|

## 快速复核

默认核验只需 Python 3.10+ 和支持 128 位整数的 64 位 GCC 或 Clang，无需下载上游数据。代数检查另需 NumPy。请在解压的目录中运行。

```sh
python -B check_certificate.py
python -B check_theory.py
python -B check_intervals.py
python -B probe_tools.py
```

[完整扫描结果](results/audit.json) · [张量与策略检查](results/theory.json) · [区间与外幂检查](results/intervals.json) · [分配算法](interval_tools.py)

计算机辅助证明使用指定实数裁判、整数目标和固定入口。它不证明从开局可以强迫进入该局面，也没有进行线上胜率测试。三端平面是线性表示的计量约定，普通的分支、比较、前缀和查询不受该成本直接限制。本稿没有经过形式化证明器或同行审查，未提出全球首创性声明。
