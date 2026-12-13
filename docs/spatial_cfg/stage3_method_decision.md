# Stage 3 最终方法决策

日期：2026-12-13；依据 `stage3_20261213_v1` 的E9–E12实测，连同E1–E8机制结果。

低空间分辨率Guidance具有一定Oracle上限，但本轮轻量CNN在独立prompt上的预测仍弱，未证明低频任务明显比完整Guidance更容易蒸馏，也未形成超过简单时间/少步基线的可靠保真加速方法。

## 低频是否更容易蒸馏

6 COCO pilot中早期LF16/LF32/LF8的LPIPS分别为0.0317/0.0225/0.1420；中期LF32/LF16为0.0562/0.0998。支持将LF16作为早期候选、LF32作为中期候选，不支持LF8。它是最低已测试的可用候选，不是普遍质量阈值保证。前14步LF32+后6步C-only的pilot LPIPS为0.0968，最终60新prompt为0.1371，因此短窗结果不能等同于连续14步无损。Fourier与理想低通离线数值一致，bilinear存在额外离散化误差；FP16闭环对微小舍入扰动仍敏感。

同Block13、同参数量的Full64与LF32均未学到强泛化引导，延长到3600总迭代没有更新其最佳checkpoint。最好离线模型是lf32_layer27_long，验证relative-L2=0.9090、cosine=0.4066、幅值比=0.5272，MSE相对Zero改善17.6%，仍未通过预设预测门槛。Block27优于6/13，latent或latent+epsilon_c近零方向信息。小样本过拟合成功说明实现具有拟合能力；独立泛化和闭环不足，不能据此证明所有Conditional信息或所有轻量蒸馏不可行。未扩展数据、模型或on-policy。新60prompt中，LF32相对C-only的LPIPS差值为-0.0578，CI[-0.0759,-0.0396]，表明有限改善；但相对同Block13 Full64学生差值仅-0.0027，CI[-0.0108,0.0048]。不能把弱信号说成完全没学到，也不能把小差异包装成低频任务已被解决。

Full/LF同Block13、同结构和参数量的对照保留，不能用Block27优于13冒充频率压缩收益。输入hidden池化程度也随q变化，因此本实验是部署任务难度比较，不是纯粹只改变标签频谱的因果分离。训练规模只有30独立prompt，不能推广成低频不可预测的普遍结论。

## Conditional信息与U替代

Block27输出包含相对更多可预测信息，Block6弱；latent和epsilon_c自身不足。最佳候选约304,464参数，64通道、3残差块，所有PixArt权重冻结。训练FP32损失、FP16 autocast；部署FP16 Expert，归一化/频率统计FP32。
完全删除U的推理路径已经实际运行并通过branch audit，但生成结果和原Full CFG差异明显。最终所选混合调度仍需早期6次U，不能称为完全删除U且保真成功。

## 动态空间分辨率与方案B

早期LF16、后续LF32的Oracle在pilot约0.10 LPIPS，与固定LF32相近，没有证明动态空间分辨率必须存在。当前C backbone成本占主导，优先解决引导预测，不能仅凭更小q推断端到端收益。没有训练复杂Router。

B2原位置平均聚合在q32的LF误差1.333、cosine0.102，比删除token好但仍很不准确。聚合保留区域信息不代表Transformer与下采样交换；B1也改变噪声统计。因此B3不触发，不将方案B推进正式速度/闭环开发。补充2 COCO+1诊断的单元中心平移控制中，q32中心对齐LF误差1.084、cosine0.100；DC不随平移改变，见e11_alignment_summary.csv。该控制与主6-prompt表分开报告。

## 真实速度与竞争基线

最终所选混合学生best_middle_student：前6 Full、中间8 Expert、最后6 C-only，测试LPIPS=0.2970，pipeline加速1.382×。cutoff14为LPIPS=0.0497、1.142×；Full16为0.0887、1.201×；Full12为0.1824、1.504×。Full12在实测均值上同时更快、配对LPIPS更低。学生的单步额外成本虽小，预测误差仍是主要问题。全14步学生可在工程上完全去掉U，但与Full CFG差异大，不支持同等保真替代；当前最佳混合方法本身仍使用6个U步骤。

以下质量来自新60 COCO image groups，速度来自同两条验证prompt上的交错5次实测；同两prompt配对结果另见speed_quality_same_prompts.csv。LPIPS是Full输出保真，不是绝对质量。

| variant | median_seconds | speedup | lpips | ssim | clip_delta | pareto |
| --- | --- | --- | --- | --- | --- | --- |
| cache2 | 1.20346 | 1.26014 | 0.19058 | 0.80313 | -0.00122 | False |
| conditional | 0.88996 | 1.70405 | 0.51947 | 0.47232 | -0.03147 | True |
| cutoff14 | 1.32820 | 1.14179 | 0.04969 | 0.96004 | -0.00022 | True |
| extrapolate2 | 1.20320 | 1.26041 | 0.18658 | 0.80404 | -0.00106 | False |
| full12 | 1.00836 | 1.50396 | 0.18238 | 0.80739 | -0.00090 | True |
| full16 | 1.26310 | 1.20064 | 0.08868 | 0.91082 | 0.00044 | True |
| full18 | 1.38859 | 1.09213 | 0.07975 | 0.92062 | 0.00047 | False |
| full20 | 1.51653 | 1.00000 | 0.00000 | 1.00000 | 0.00000 | True |
| s0_full64 | 0.92228 | 1.64433 | 0.46431 | 0.52995 | -0.02690 | True |
| s0_full64_long | 0.92375 | 1.64172 | 0.46431 | 0.52995 | -0.02690 | False |
| s0_selected_schedule | 1.09711 | 1.38230 | 0.30602 | 0.70111 | -0.01433 | False |
| s1_lf32 | 0.92811 | 1.63401 | 0.46163 | 0.53210 | -0.02533 | True |
| s1_lf32_long | 0.92842 | 1.63346 | 0.46163 | 0.53210 | -0.02533 | False |
| s2_lf16 | 0.92809 | 1.63403 | 0.47192 | 0.52823 | -0.02551 | False |
| selected_student | 1.09761 | 1.38167 | 0.29705 | 0.70932 | -0.01297 | False |

组件（独立microbenchmark，不机械相加）：

| operation | median_ms |
| --- | --- |
| conditional_native | 32.44132 |
| feature_pooling | 0.06381 |
| input_packing | 0.04093 |
| expert | 0.88279 |
| guidance_recovery | 0.13577 |

功能feature tap/池化、x/c打包、Expert、Fourier恢复和context安装/移除计入真实pipeline。分析hook、Teacher诊断、tensor保存不进入计时；GPU未锁频/预约，速度只有2prompt，不能把这些数字当成跨机器或所有prompt定律。

## 课程项目可主张的贡献

- 在token空间统一Nyquist与频谱边界，区分理想低通、实际粗网格恢复、FP16闭环敏感性；发现短窗口结果不能保证前14连续近似。
- 在冻结PixArt下实现可部署的单C Expert路径，并完成过拟合、prompt独立验证、目标/层/输入/预算消融与完全删除U的实测审计。
- 证明当前区域聚合仍不能可靠保留需要的低频G，保留负结果并停止复杂开发。
- 用新COCO留出、真实成本和简单时间/少步基线检验假设，给出可复现的性能边界。

这些是本项目的实证与工程贡献。小Guidance模型、CFG蒸馏、低分辨率class direction、频段差异、时间截止/缓存均有已有工作；不是本项目首次提出。参考[Plug-and-Play Diffusion Distillation](https://arxiv.org/abs/2406.01954)、[ElasticDiffusion](https://elasticdiffusion.github.io/)、[FasterCache](https://arxiv.org/abs/2410.19355)、[Adaptive Guidance](https://arxiv.org/abs/2312.12487)、[FDG](https://arxiv.org/abs/2506.19713)。

## 最终采用与边界

当前保守工程主线继续保留cutoff14；按时间预算选正确scheduler的少步Full CFG。学生与聚合作为机制研究和可复现负面结果，不强行包装为新的SOTA加速方法。

S3/LF8因E9明显失真跳过；300–500及1000–2000扩展、student-trajectory/on-policy和复杂loss因基础预测门槛未通过而未触发；B3因B2低频误差过大停止；未训练Router或动态多分辨率模型；未用小样本FID作结论，也未伪造计数/属性自动评分。

资源或网络没有阻塞本轮；没有大下载。所有未触发项依据实测门槛，不是等待确认。数据规模、更多训练、全局交互和其他条件范围仍未穷尽；本轮只否定所测试的具体实现达到既定质量/速度目标。

报告：[stage3_experiment_report.md](stage3_experiment_report.md)。产物：`/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1`。源码与配置：`experiments/spatial_cfg/stage3/`；小型汇总：`results/spatial_cfg/stage3_20261213_v1/`。不自动commit/push。
