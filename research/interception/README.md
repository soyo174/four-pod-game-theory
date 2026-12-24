# 一对一拦截与可保证延误量

[从正面拦截和提前布防开始](stationary/推导.md) · [碰撞法向、时刻与入射速度的联合区域](oblique/推导.md) · [移动斜撞的整数边界](oblique/斜撞算例.md)

在固定开盾后滑行的斜撞算例中，45 个入射速度状态有 21 个能保证延误至少 6 手，另外 24 个有可执行反例。[逐点分类](oblique/classification.csv)区分了投影证明、整数覆盖和裁判反例。中心样例的精确延误约为 5.999378 手。结论限于文中给定的终点局面及策略。

## 从速度集合反推行动序列

1. [消去碰撞法向和时刻](velocity/README.md)，对同一组 45 个速度求出 [37 个不同的延误临界值](velocity/table.csv)。可按给定的有理数门槛查询全部合格速度。
2. [反向求解最早保证拦截](reverse/README.md)，把合格速度与位置、速度和朝向的联合可达条件结合。在 [36 个正面局面](reverse/family.csv)中，门槛在 $[15/7,43/7]$ 手时可求出最早保证接触时刻。另一个斜撞算例给出两手准备后第 3 手开盾的[完整指令](reverse/plans.json)，可保证延误约 6.017399 手。该例只证明第 3 手是最早接触回合，回合内的全局最早时刻仍待证明。

## 复现

在仓库根目录用 PowerShell 运行。需要 Go 和 Python 3，保留 Python 断言。各目录附验证日志。速度表重建及查询测试还用到支持 128 位整数的 GNU C++17，符号核对需要 SymPy。裁判副本来自赛车项目的 local/referee，保留[许可](referee/LICENSE)。

~~~powershell
& './research/interception/stationary/check.ps1'
& './research/interception/oblique/check.ps1'
python ./research/interception/velocity/build.py
python ./research/interception/velocity/check.py
python ./research/interception/velocity/symbolic.py
& './research/interception/velocity/check.ps1'
python ./research/interception/reverse/solve.py --all
& './research/interception/reverse/check.ps1'
~~~
