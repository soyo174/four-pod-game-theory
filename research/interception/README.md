# 一对一拦截与可保证延误量

[从正面拦截和提前布防开始](stationary/推导.md) · [碰撞法向、时刻与入射速度的联合区域](oblique/推导.md) · [移动斜撞的整数边界](oblique/斜撞算例.md)

在固定开盾后滑行的斜撞算例中，45 个入射速度状态有 21 个能保证延误至少 6 手，另外 24 个有可执行反例。[逐点分类](oblique/classification.csv)区分了投影证明、整数覆盖和裁判反例。中心样例的精确延误约为 5.999378 手。结论限于文中给定的终点局面及策略。

## 复现

在仓库根目录用 PowerShell 运行。需要 Go 和 Python 3，保留 Python 断言。两个目录都附有原始验证日志。裁判副本来自赛车项目的 local/referee，保留[许可](referee/LICENSE)。

~~~powershell
& './research/interception/stationary/check.ps1'
& './research/interception/oblique/check.ps1'
~~~