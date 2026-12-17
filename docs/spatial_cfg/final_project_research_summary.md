# How Should We Spend the Diffusion Inference Budget?

## 研究主线

对扩散模型，一张图的预算可以花在更多求解时刻、更多次完整的无条件分支，或每一步更完整的空间上下文。Full20 是每步都计算条件和无条件预测的 20 步参照。少步采样直接减少时刻，时间复用保留条件分支并估计额外引导，空间近似减少 Transformer 处理的位置。评估需要一起看同步端到端时间、文本对齐、偏好和相对同种子参照图的保真度。

## 六阶段如何收敛

|阶段|做了什么|关键证据与下一步|
|---|---|---|
|[1](experiment_report.md)|降低 U 的空间分辨率或删点|Asym1 / 32 达 1.206×，6 个 COCO 样本 LPIPS .822。局部便宜的 U 可能严重破坏 CFG|
|[2](stage2_experiment_report.md)|拆开空间上下文、位置匹配和差分重建|晚期截断实测 1.122×。空间近似缺少全局上下文，恢复坐标不能补齐多层误差|
|[3](stage3_experiment_report.md)|学习低成本引导估计器|所选学生 1.382×、LPIPS .297。教师输入下的可预测性没有稳定转化为闭环泛化|
|[4](stage4_experiment_report.md)|研究历史差分、频谱、预测和部分 FFN 刷新|50 组确认中 Prefix14 P2 将 Cutoff14 的 .0561 降至 .0465，时间约 1.29 秒。25% FFN 刷新仍耗 1.471 秒，保留全网大部分计算且有索引成本|
|[5](stage5_experiment_report.md)|缩短网格再隔步复用或分频预测|Full12 约 1.503×。N10K5 Cache2 到 2.092×，LPIPS .362。短网格跨步变化更大，激进预测损失明显|
|[6](stage6_experiment_report.md)|比较局部更新合并、温和时间预算与同速纯少步|新 120 组中 N12K8_P2 与 Full10 都约 .856 秒，LPIPS .190 对 .238。保守空间压缩没有稳定胜过同速少步|

历史表使用各阶段自己的计时和质量样本，规模、提示、预热与对照范围有差异。跨阶段只展示研究过程。正式方法取舍依据 Stage 6 同一组数据的配对比较。Stage 5 的 120 组已排除，两个阶段的门槛结论可能随样本改变。

## 与已有工作的关系

[ToMeSD](https://arxiv.org/abs/2303.17604)提供扩散网络 token 合并路线，[Importance-Based Token Merging](https://arxiv.org/abs/2411.16720)已使用 CFG 相关重要性。[结构与细节分阶段合并](https://openaccess.thecvf.com/content/CVPR2025/papers/Fang_Attend_to_Not_Attended_Structure-then-Detail_Token_Merging_for_Post-training_DiT_CVPR_2025_paper.pdf)和 [ToMA](https://proceedings.mlr.press/v267/lu25v.html)提示需要考虑时刻与注意力。这里以固定 2×2 区域、当前浅层差分局部方差、共享两支映射、连续块更新旁路构造受控对照。未复现论文全部算子或其基准。

[Adaptive Guidance](https://arxiv.org/html/2312.12487v1)启发截断与历史预测。[THG](https://yhl.ee/THG/)讨论条件与引导的不同更新速率。本项目保留原求解器并替换部分步的引导输入。[FasterCache](https://arxiv.org/html/2410.19355v1) 和 [FreqCa](https://arxiv.org/html/2510.08669v1)启发频带与时间连续性的分解。最终 P2 用已有轨迹拟合标量，避免在线频率变换。[少步还是更低单步成本](https://openaccess.thecvf.com/content/ICCV2025/papers/Du_Fewer_Denoising_Steps_or_Cheaper_Per-Step_Inference_Towards_Compute-Optimal_Diffusion_ICCV_2025_paper.pdf)与项目的预算问题直接相关。这里的贡献是对同一 PixArt-Σ 的实测、机制干预和独立配对验证，不主张首创或跨模型最优。

## 可直接用于汇报的四页

1. **代理打分有效，闭环仍可能失败。** 图 01、05。差分方差选出的一半区域只包含 36.1% 的差分更新能量，随机约 49.9%。共享映射把 G 相对误差从 4.08 降到 1.71，仍然很大。
2. **保留入口细节能挽救直接合并。** 图 03、04。保守设置 30 图同 N LPIPS 从 .722 降到 .191。独立测试的 S1B_safe 比 Full11 慢 1.58%，LPIPS20 仍高 .0481。
3. **同一时间可以换到更多求解步。** 图 06、07。N12K8_P2 与 Full10 在 120 组中有 103 组更接近 Full20，LPIPS20 差区间 [−.0575,−.0388]。相对 Full12，奖励均值仍下降 .0496。
4. **最快、最接近原图与默认生成需要不同选择。** 图 08、09。默认 Full12，高保真 20_P2，约 1.7× 展示 N12K8_P2。约 1.87× 的 N10K8_P2 优于 Full9 的保真度，但奖励区间未过激进门槛。

图表与日志位置、失败样本和口径见[第六阶段报告](stage6_experiment_report.md)。单模型、单卡的结果不能推出其他调度器、分辨率、批量或硬件的最优分配。
