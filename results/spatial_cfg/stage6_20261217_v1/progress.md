# Stage 6 阶段记录

E22 完成 10 图、4 区间、7 步教师诊断。主区间 S1 对 C/U 最强，S3 对 D 最强。

E23 完成坐标、Haar、identity、常数、双分支、零压缩与原生图像一致性检查。4 图 5 步反事实中，共享 S1A 将相对 G 误差从独立映射的 4.08 降至 1.71。残差恢复改善求解器更新误差，需验证最终图像。

E24 初筛选出 S1B，6 图 LPIPS20 0.6756，相对 Full12 加速 1.352×。仅展开该规则。

E24 扩展后进入开发的空间组 ['S1B_safe']。E25 以4图单步干预的四项平均秩分配预算。

N12K10_Risk 省略 (7, 10)

N12K8_Risk 省略 (2, 7, 9, 11)

N10K8_Risk 省略 (5, 9)

E24 初筛解码检查确认 S0A/S2A 各6张和 S3A 3张非有限。取消 p=.75 和仅保末两步，改为保守诊断。30 图补做 S1A_safe 对照、Full10 迁移、Full11 近邻。S1A_safe 同 N LPIPS 0.722，S1B_safe 0.191。

E25 开发组 N12K8_P2 比 Risk 明显更接近 Full12。验证和测试固定保留 N12K8_P2 和 S1B_safe 分析保真与结构效应，其余按既定规则。空间尚无独立优势，不组合。

E26 根据 development 组均值相对 Full20 的最大归一化损失，再按 LPIPS20 排序。valid 选入 ['Full20', 'Full12', 'Full10', 'Full9', 'Full8', 'Full11', '20_P2', '12_Cache2', 'S1B_ten', 'N12K10_P2', 'N12K10_Risk', 'N12K8_Uniform', 'N12K8_Risk', 'N10K8_P2', 'N10K8_Risk', 'N12K8_P2', 'S1B_safe']。

E26 验证组40图已齐。N12K10_Risk 的 ImageReward 为 1.1015，P2 为 1.0726，但 P2 同 N LPIPS 更低。冻结前追加固定 P2 对照以检验同预算差异，保留 120 个独立 ID。Full11 作为实测近邻。

E26 根据 valid 组均值相对 Full20 的最大归一化损失，再按 LPIPS20 排序。test 选入 ['Full20', 'Full12', 'Full10', 'Full9', 'Full8', 'Full11', '20_P2', '12_Cache2', 'S1B_ten', 'N12K10_Risk', 'N12K8_Risk', 'N10K8_P2', 'N12K8_P2', 'S1B_safe', 'N12K10_P2']。

2026-12-17 13:52 CST 用户要求关机前暂停。SIGINT 中止 generate test test，父脚本均已退出，非硬件告警。正式冻结15配置，14组完整，第15组完成6张，共216/1800。重启后先复核 /data 挂载、GPU、资源监控与 HALT，满足安全条件再从项目目录执行 bash experiments/spatial_cfg/stage6/confirm.sh 续跑，保留 freeze.json，不重跑 setup 或筛选。之后用同目录 run.sh figures 和 run.sh audit 验证并完成报告。figures.py、audit.py 已写，尚未运行。
