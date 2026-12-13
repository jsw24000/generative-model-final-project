# Stage 3：Frequency-Aware Spatial Guidance Distillation 实验报告

日期：2026-12-13；运行 `stage3_20261213_v1`。本报告由实际CSV/JSON生成；不预设方案成功，不把Oracle压缩当真实加速。

## 实验结论

低空间分辨率Guidance具有一定Oracle上限，但本轮轻量CNN在独立prompt上的预测仍弱，未证明低频任务明显比完整Guidance更容易蒸馏，也未形成超过简单时间/少步基线的可靠保真加速方法。

## E1–E8动机与方法

E1发现空间冗余但双线性Anchor恢复误差较高；E3/E5显示共有偏差抵消仍受累计上下文误差限制；E6的完整C信息有用但逐层恢复成本过高；E7的16维固定线性投影失败不代表完整C特征不可学习。E8显示频谱随时间改变，短窗口低频Oracle具有潜力，且cutoff14获得已有独立确认。
本轮把目标从完整G恢复改成必要空间引导的预测，冻结全部PixArt参数，学生仅替代U分支。已有工作和边界见实验设计。

## 配置、数据独立性与资源

官方PixArt-Sigma-XL-2-1024-MS、revision `e102b3591cc82e97071b8b4cb90d834d0c487207`，原本地Torch2.8+cu128、Diffusers0.33.1，FP16、1024px、20步DPM-Solver++、CFG4.5、空negative prompt、关闭resolution binning。少步Full基线各自重新设置正确scheduler timesteps。
66条Stage1轨迹用于E9；6 COCO+6人工诊断为E9闭环pilot。初始学生训练30个COCO image groups，验证10个，另10旧COCO留作审计；这些旧样本不是新的最终测试。60个全新COCO image groups在模型/调度冻结后用于最终测试。全部划分在 `split_manifest.json`，相同image的caption或seed不跨组。
只采集前14步，初始共560个样本。每样本保存x、epsilon_c、t、sigma/log-SNR、G及候选层特征。6/13/27为零起始Block输出，在GPU池化32×32；Block13另存64×64用于Full学生公平对照。训练输入单独用batch-one C提取，与部署一致；标签为原生batch-two Teacher C−U。采集时FP32标签与旧轨迹逐元素一致；分片FP16量化误差在audit.json另列，不能把存储量化后的标签称为逐元素相同。FP16 batch形状差异单列保存在各shard meta。
原始特征FP16分片，mmap逐prompt读取，不一次加载全量CPU内存。数值库线程2、Torch interop1、4 CPU affinity、nice10、workers0，单主进程串行、GPU guard、5秒资源日志；完整汇总见 `resource_summary.csv`。没有模型、COCO或评价权重重新下载。
初始特征分片8.841 GiB，成功采集phase耗时95.2s（首次缺目录的失败尝试另有日志）；训练及续训主进程wall time合计866.5s，训练GPU峰值allocated=0.912GiB。全phase采样峰值RSS=21.825GiB，最低available RAM=175.381GiB，host CPU峰值=2.20%，进程CPU峰值=176.4%（100%=1逻辑核）。CPU/RSS是5秒采样峰值，不是假定的瞬时上限。

## E9：频率与实际空间表达

16通道是2×2 latent patch的4×4值，仅在64×64 token空间FFT。q32/16/8采用径向严格小于0.25/0.125/0.0625 cycles/token；q64独立identity保留二维频谱角落。目标边界频率全部删除以避免Nyquist歧义和aliasing。
低通后原点对齐周期采样，Fourier补零恢复；bilinear使用相同坐标和周期边界。低通标签是径向圆盘支撑，而Fourier插值器的可表达支撑是逐轴Nyquist矩形；有效Teacher标签的角落能量为零，学生预测误差可含矩形角落能量，本轮没有另加径向输出投影，误差计入频带诊断。理想滤波误差与额外离散化误差分开。所有统计FP32。离线phase为0–5/6–13/14–19，闭环等长窗口为0–5/7–12/14–19。



| q | recovery | phase | relative_l2_mean | retained_energy_mean | extra_discretization_relative_l2_mean | scheduler_update_relative_error_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | bilinear | early | 0.62299 | 0.62483 | 0.12829 | 0.52697 |
| 8 | bilinear | late | 0.98912 | 0.02453 | 0.05404 | 0.14763 |
| 8 | bilinear | middle | 0.90027 | 0.20200 | 0.13299 | 0.31167 |
| 8 | fourier | early | 0.60372 | 0.62483 | 0.00000 | 0.51161 |
| 8 | fourier | late | 0.98764 | 0.02453 | 0.00000 | 0.14741 |
| 8 | fourier | middle | 0.88804 | 0.20200 | 0.00000 | 0.30636 |
| 16 | bilinear | early | 0.54655 | 0.69941 | 0.09885 | 0.46736 |
| 16 | bilinear | late | 0.96294 | 0.08390 | 0.10656 | 0.14365 |
| 16 | bilinear | middle | 0.78132 | 0.40298 | 0.18233 | 0.26244 |
| 16 | fourier | early | 0.53302 | 0.69941 | 0.00000 | 0.45680 |
| 16 | fourier | late | 0.95702 | 0.08390 | 0.00000 | 0.14274 |
| 16 | fourier | middle | 0.75620 | 0.40298 | 0.00000 | 0.25206 |
| 32 | bilinear | early | 0.48455 | 0.75929 | 0.10449 | 0.41686 |
| 32 | bilinear | late | 0.87770 | 0.26289 | 0.18422 | 0.13076 |
| 32 | bilinear | middle | 0.61289 | 0.63350 | 0.19557 | 0.19938 |
| 32 | fourier | early | 0.47264 | 0.75929 | 0.00000 | 0.40702 |
| 32 | fourier | late | 0.85808 | 0.26289 | 0.00000 | 0.12779 |
| 32 | fourier | middle | 0.57883 | 0.63350 | 0.00000 | 0.18682 |


Scheduler反事实复制DPM完整历史，每次从同一状态和历史比较更新。q64的有效预测误差还含原生FP16代数重排底噪，不把它解释成频率损失。

E9闭环仍每步计算完整C/U，再以当前状态G干预。以下均为Oracle，不计入真实速度成果：


| variant | n | lpips | lpips_ci_low | lpips_ci_high | ssim | clip_delta |
| --- | --- | --- | --- | --- | --- | --- |
| full20 | 6 | 0.00000 | 0.00000 | 0.00000 | 1.00000 | 0.00000 |
| oracle16_bilinear_first14 | 6 | 0.19414 | 0.15337 | 0.24081 | 0.82714 | -0.00248 |
| oracle16_early | 6 | 0.03168 | 0.01808 | 0.05196 | 0.96710 | 0.00021 |
| oracle16_first14_conly | 6 | 0.14663 | 0.12213 | 0.17472 | 0.86736 | -0.00023 |
| oracle16_first14_full | 6 | 0.12455 | 0.09745 | 0.15756 | 0.88162 | 0.00095 |
| oracle16_ideal_first14 | 6 | 0.14681 | 0.12221 | 0.17599 | 0.86732 | -0.00075 |
| oracle16_late | 6 | 0.04084 | 0.03042 | 0.05062 | 0.97055 | -0.00049 |
| oracle16_middle | 6 | 0.09979 | 0.07868 | 0.12983 | 0.90361 | 0.00210 |
| oracle16early_32middle_conly | 6 | 0.10264 | 0.08589 | 0.12965 | 0.91361 | -0.00180 |
| oracle32_bilinear_first14 | 6 | 0.11621 | 0.09277 | 0.14783 | 0.90072 | -0.00054 |
| oracle32_early | 6 | 0.02250 | 0.01089 | 0.04292 | 0.97740 | 0.00008 |
| oracle32_first14_conly | 6 | 0.09681 | 0.08048 | 0.12114 | 0.91929 | -0.00129 |
| oracle32_first14_full | 6 | 0.07231 | 0.05179 | 0.10422 | 0.93511 | 0.00180 |
| oracle32_ideal_first14 | 6 | 0.10126 | 0.08275 | 0.13049 | 0.91453 | -0.00286 |
| oracle32_late | 6 | 0.03046 | 0.02316 | 0.03757 | 0.97643 | -0.00033 |
| oracle32_middle | 6 | 0.05619 | 0.04007 | 0.08155 | 0.94799 | -0.00084 |
| oracle8_early | 6 | 0.14201 | 0.09163 | 0.19585 | 0.85640 | -0.00149 |
| oracle8_first14_conly | 6 | 0.25861 | 0.19701 | 0.33001 | 0.77726 | -0.01211 |
| oracle8_first14_full | 6 | 0.24751 | 0.18552 | 0.32331 | 0.78091 | -0.00604 |
| oracle8_late | 6 | 0.04383 | 0.03283 | 0.05415 | 0.96855 | -0.00030 |
| oracle8_middle | 6 | 0.14922 | 0.11015 | 0.19799 | 0.85551 | 0.00286 |
| oracle8early_32middle_conly | 6 | 0.16847 | 0.12408 | 0.21637 | 0.84825 | -0.00044 |


6 COCO pilot中早期LF16/LF32/LF8的LPIPS分别为0.0317/0.0225/0.1420；中期LF32/LF16为0.0562/0.0998。支持将LF16作为早期候选、LF32作为中期候选，不支持LF8。它是最低已测试的可用候选，不是普遍质量阈值保证。前14步LF32+后6步C-only的pilot LPIPS为0.0968，最终60新prompt为0.1371，因此短窗结果不能等同于连续14步无损。Fourier与理想低通离线数值一致，bilinear存在额外离散化误差；FP16闭环对微小舍入扰动仍敏感。

![e9_closed_loop_quality](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/e9_closed_loop_quality.png)

![e9_window_sensitivity](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/e9_window_sensitivity.png)

## E10：轻量学生与学习结果

每个学生默认64通道、3个残差CNN block（GroupNorm、SiLU、3×3卷积）、1×1通道投影和16维正余弦timestep MLP。高维通道投影在空间池化后执行；主干参数量跨分辨率一致。Full64使用完整空间目标；LF32/LF16使用抗混叠低频采样目标。Full Guidance Student中的Full指空间64×64，并非20步都执行学生：本轮所有静态学生只用于前14步、后6步C-only，以保持时间策略一致。
训练先做2prompt过拟合，再做独立prompt验证；AdamW lr1e-3、weight_decay1e-4、batch4、FP16 autocast/GradScaler，FP32损失。目标按训练集每step RMS归一化，输入按训练集各通道RMS归一化；推理反归一化不访问真实G范数。3个验证prompt另做当前学生状态的Teacher诊断，误差曲线使用Block27 long学生前14步Expert的候选轨迹，并非最终混合调度；额外Teacher只用于该诊断，不进入部署图像或速度测试。空间线性基线保留timestep偏移但去除非线性空间残差块。各模型具体updates、优化器、RNG与配置均在checkpoint。看到初始开发集结果后另做同数据、同结构的3600总updates续训，独立`*_long`目录保留初始实验；这是预算补充而非预注册配置。long行的seconds_this_process仅为续训耗时，实际总耗时应加相应初始行，updates为累计训练步数。



| model | q | layer | inputs | parameters | training_prompts | validation_prompts | updates | seconds_this_process | relative_l2 | cosine | amplitude_ratio | normalized_mse | zero_mse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lf32_hidden | 32 | 13 | hidden | 302416 | 30 | 10 | 1200 | 47.59789 | 0.97507 | 0.24062 | 0.44337 | 0.75396 | 0.79658 |
| lf32_layer27 | 32 | 27 | all | 304464 | 30 | 10 | 1200 | 47.61733 | 0.93279 | 0.36186 | 0.52235 | 0.68362 | 0.79658 |
| lf32_layer27_long | 32 | 27 | all | 304464 | 30 | 10 | 3600 | 96.61167 | 0.90902 | 0.40665 | 0.52724 | 0.65634 | 0.79658 |
| lf32_layer6 | 32 | 6 | all | 304464 | 30 | 10 | 1200 | 48.26584 | 0.99803 | 0.08058 | 0.16383 | 0.79497 | 0.79658 |
| lf32_xc | 32 | 13 | xc | 230736 | 30 | 10 | 1200 | 38.86077 | 0.99373 | 0.07175 | 0.11126 | 0.78957 | 0.79658 |
| lf32_xt | 32 | 13 | xt | 229712 | 30 | 10 | 1200 | 38.47839 | 0.99490 | 0.06386 | 0.10844 | 0.79110 | 0.79658 |
| linear_lf32 | 32 | 13 | all | 82128 | 30 | 10 | 1200 | 36.60467 | 0.98540 | 0.21560 | 0.36568 | 0.77093 | 0.79658 |
| overfit_lf32 | 32 | 13 | all | 304464 | 2 | 2 | 800 | 47.01992 | 0.36707 | 0.92556 | 0.90301 | 0.13820 | 1.00000 |
| s0_full64 | 64 | 13 | all | 304464 | 30 | 10 | 1200 | 85.85462 | 0.97045 | 0.22947 | 0.36384 | 0.77191 | 0.82209 |
| s0_full64_long | 64 | 13 | all | 304464 | 30 | 10 | 3600 | 175.95750 | 0.97045 | 0.22947 | 0.36384 | 0.77191 | 0.82209 |
| s1_lf32 | 32 | 13 | all | 304464 | 30 | 10 | 1200 | 47.77006 | 0.97193 | 0.26794 | 0.45958 | 0.74560 | 0.79658 |
| s1_lf32_long | 32 | 13 | all | 304464 | 30 | 10 | 3600 | 96.51083 | 0.97193 | 0.26794 | 0.45958 | 0.74560 | 0.79658 |
| s2_lf16 | 16 | 13 | all | 304464 | 30 | 10 | 1200 | 47.81132 | 0.96806 | 0.24678 | 0.41417 | 0.75511 | 0.80226 |


overfit_lf32行在同2个训练prompt上评估，用于拟合正确性；它不是泛化结果。其余正式行使用10个独立验证prompt。Zero Guidance相对L2=1，cosine在非零目标上为0。表中的relative-L2针对各自目标，不能仅因低频目标绝对MSE更小就声称更容易学习；需同时看归一化误差、方向、幅值和闭环。不同q也改变了输入hidden的池化程度和有效感受野，所以这是部署任务的对照，不能把所有变化仅归因于标签频谱。

验证集闭环（用于选择，非最终测试）：


| variant | n | lpips | ssim | clip_delta |
| --- | --- | --- | --- | --- |
| best_early_student | 10 | 0.38510 | 0.59073 | 0.00224 |
| best_early_student_long | 10 | 0.36088 | 0.62407 | 0.00114 |
| best_lf | 10 | 0.44508 | 0.53508 | -0.00610 |
| best_lf_long | 10 | 0.43273 | 0.55240 | -0.01115 |
| best_middle_student | 10 | 0.28551 | 0.71207 | -0.00179 |
| best_middle_student_long | 10 | 0.28713 | 0.71444 | -0.00148 |
| best_refresh | 10 | 0.42142 | 0.55547 | -0.00227 |
| best_refresh_long | 10 | 0.39991 | 0.57971 | 0.00031 |
| cache2 | 10 | 0.19733 | 0.80370 | 0.00133 |
| conditional | 10 | 0.49961 | 0.47566 | -0.01718 |
| cutoff14 | 10 | 0.05009 | 0.96323 | 0.00033 |
| extrapolate2 | 10 | 0.19132 | 0.81245 | -0.00225 |
| full12 | 10 | 0.15233 | 0.84429 | -0.00202 |
| full16 | 10 | 0.09449 | 0.91318 | -0.00142 |
| full18 | 10 | 0.07542 | 0.93153 | -0.00276 |
| full20 | 10 | 0.00000 | 1.00000 | 0.00000 |
| oracle16early32middle | 10 | 0.14494 | 0.86790 | 0.00216 |
| oracle32_first14 | 10 | 0.13099 | 0.88196 | -0.00125 |
| s0_full64 | 10 | 0.47949 | 0.50250 | -0.02494 |
| s0_full64_long | 10 | 0.47949 | 0.50250 | -0.02494 |
| s1_lf32 | 10 | 0.47688 | 0.51600 | -0.01536 |
| s1_lf32_long | 10 | 0.47688 | 0.51600 | -0.01536 |
| s2_lf16 | 10 | 0.46316 | 0.52056 | -0.02149 |


同Block13、同参数量的Full64与LF32均未学到强泛化引导，延长到3600总迭代没有更新其最佳checkpoint。最好离线模型是lf32_layer27_long，验证relative-L2=0.9090、cosine=0.4066、幅值比=0.5272，MSE相对Zero改善17.6%，仍未通过预设预测门槛。Block27优于6/13，latent或latent+epsilon_c近零方向信息。小样本过拟合成功说明实现具有拟合能力；独立泛化和闭环不足，不能据此证明所有Conditional信息或所有轻量蒸馏不可行。未扩展数据、模型或on-policy。新60prompt中，LF32相对C-only的LPIPS差值为-0.0578，CI[-0.0759,-0.0396]，表明有限改善；但相对同Block13 Full64学生差值仅-0.0027，CI[-0.0108,0.0048]。不能把弱信号说成完全没学到，也不能把小差异包装成低频任务已被解决。

![e10_learning_curves](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/e10_learning_curves.png)

![e10_budget_refinement](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/e10_budget_refinement.png)

![e10_targets_layers_inputs](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/e10_targets_layers_inputs.png)

## E11：小规模聚合机制

E4旧数据只存全频标量，无法反推低频误差，因此对6 COCO+2诊断、4代表step做少量重算。B0是原Anchor删除；B1是低分辨率latent；B2比较初始patch projection/位置编码平均与紧凑网格位置。C/U相同支撑和算子，额外完整C成本不能省略。低频指标使用E9同一定义和恢复协议。



| q | method | lf_relative_l2_mean | lf_cosine_mean | lf_amplitude_ratio_mean | branch_bias_cosine_mean | effective_cfg_relative_error_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | B0_pruning | 3.48855 | -0.00489 | 3.30673 | 0.99984 | 0.06052 |
| 16 | B1_low_latent | 1.49673 | 0.04774 | 1.08931 | 0.99992 | 0.03618 |
| 16 | B2_aggregate_compact_pos | 1.56879 | 0.04956 | 1.17432 | 0.99991 | 0.03686 |
| 16 | B2_aggregate_original_pos | 1.54729 | 0.04617 | 1.12059 | 0.99991 | 0.03702 |
| 32 | B0_pruning | 3.18694 | -0.00663 | 3.00116 | 0.99966 | 0.07597 |
| 32 | B1_low_latent | 1.43251 | 0.10520 | 0.99815 | 0.99991 | 0.03997 |
| 32 | B2_aggregate_compact_pos | 1.37777 | 0.10546 | 0.93264 | 0.99990 | 0.03849 |
| 32 | B2_aggregate_original_pos | 1.33289 | 0.10181 | 0.86889 | 0.99990 | 0.03744 |


B2原位置平均聚合在q32的LF误差1.333、cosine0.102，比删除token好但仍很不准确。聚合保留区域信息不代表Transformer与下采样交换；B1也改变噪声统计。因此B3不触发，不将方案B推进正式速度/闭环开发。补充2 COCO+1诊断的单元中心平移控制中，q32中心对齐LF误差1.084、cosine0.100；DC不随平移改变，见e11_alignment_summary.csv。该控制与主6-prompt表分开报告。

![e11_low_frequency_bias](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/e11_low_frequency_bias.png)

补充坐标控制：B2区域单元中心相对原点偏移(64/q−1)/2个原始token；下表为2 COCO+1诊断、0/4/9步的小规模平移控制，和6 COCO主表分开。DC对平移不变。

| coordinates | dc_cosine_mean | dc_relative_l2_mean | group | lf_cosine_mean | lf_relative_l2_mean | prompt_groups | q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| origin0 | -0.06914 | 1.62950 | coco | 0.09469 | 1.08688 | 2 | 32 |
| cell_center | -0.06914 | 1.62950 | coco | 0.09952 | 1.08416 | 2 | 32 |
| opposite_shift | -0.06914 | 1.62950 | coco | 0.08589 | 1.09158 | 2 | 32 |
| origin0 | 0.16461 | 1.51886 | coco | 0.07502 | 1.19199 | 2 | 16 |
| cell_center | 0.16461 | 1.51886 | coco | 0.09905 | 1.17782 | 2 | 16 |
| opposite_shift | 0.16461 | 1.51886 | coco | 0.04477 | 1.20939 | 2 | 16 |
| origin0 | 0.25631 | 1.46009 | diagnostic | 0.17326 | 1.36210 | 1 | 32 |
| cell_center | 0.25631 | 1.46009 | diagnostic | 0.17576 | 1.36074 | 1 | 32 |
| opposite_shift | 0.25631 | 1.46009 | diagnostic | 0.16753 | 1.36605 | 1 | 32 |
| origin0 | 0.26825 | 1.37226 | diagnostic | 0.09676 | 1.38110 | 1 | 16 |
| cell_center | 0.26825 | 1.37226 | diagnostic | 0.08655 | 1.39008 | 1 | 16 |
| opposite_shift | 0.26825 | 1.37226 | diagnostic | 0.08759 | 1.38803 | 1 | 16 |

## E12：独立测试、真实速度与竞争基线

模型选择只用旧开发集离线验证与validation闭环，最终新60prompt不参与选择。选择记录：`best_middle_student`，部署配置 `{'expert': 'lf32_layer27', 'schedule': 'middle_student'}`。



| variant | n | lpips | lpips_ci_low | lpips_ci_high | ssim | clip_delta | clip_delta_ci_low | clip_delta_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cache2 | 60 | 0.19058 | 0.17484 | 0.20603 | 0.80313 | -0.00122 | -0.00441 | 0.00196 |
| conditional | 60 | 0.51947 | 0.50108 | 0.53720 | 0.47232 | -0.03147 | -0.03951 | -0.02368 |
| cutoff14 | 60 | 0.04969 | 0.04526 | 0.05376 | 0.96004 | -0.00022 | -0.00148 | 0.00101 |
| extrapolate2 | 60 | 0.18658 | 0.17199 | 0.20061 | 0.80404 | -0.00106 | -0.00371 | 0.00148 |
| full12 | 60 | 0.18238 | 0.16469 | 0.20116 | 0.80739 | -0.00090 | -0.00366 | 0.00182 |
| full16 | 60 | 0.08868 | 0.07893 | 0.09964 | 0.91082 | 0.00044 | -0.00120 | 0.00207 |
| full18 | 60 | 0.07975 | 0.06780 | 0.09280 | 0.92062 | 0.00047 | -0.00080 | 0.00175 |
| full20 | 60 | 0.00000 | 0.00000 | 0.00000 | 1.00000 | 0.00000 | 0.00000 | 0.00000 |
| oracle32_first14 | 60 | 0.13706 | 0.12690 | 0.14644 | 0.87294 | -0.00137 | -0.00400 | 0.00111 |
| s0_full64 | 60 | 0.46431 | 0.44565 | 0.48355 | 0.52995 | -0.02690 | -0.03421 | -0.01969 |
| s0_full64_long | 60 | 0.46431 | 0.44565 | 0.48355 | 0.52995 | -0.02690 | -0.03421 | -0.01969 |
| s0_selected_schedule | 60 | 0.30602 | 0.29148 | 0.31947 | 0.70111 | -0.01433 | -0.01985 | -0.00912 |
| s1_lf32 | 60 | 0.46163 | 0.44351 | 0.48114 | 0.53210 | -0.02533 | -0.03159 | -0.01932 |
| s1_lf32_long | 60 | 0.46163 | 0.44351 | 0.48114 | 0.53210 | -0.02533 | -0.03159 | -0.01932 |
| s2_lf16 | 60 | 0.47192 | 0.45383 | 0.49069 | 0.52823 | -0.02551 | -0.03174 | -0.01975 |
| selected_student | 60 | 0.29705 | 0.28358 | 0.30982 | 0.70932 | -0.01297 | -0.01883 | -0.00788 |


LPIPS/SSIM沿用256px图像协议。LPIPS是和Full20的配对保真，不等于绝对生成质量；Recap-CLIP为FP32原始余弦，不能可靠评价数量、OCR和关系。本轮没有把小样本FID当主要指标，没有伪造属性分数。95%区间使用2000次prompt/image-group bootstrap，随机种子20261213。

速度是同两条validation prompt上的真实pipeline实测，2warmup+5次重复，交错/轮换顺序、CUDA同步、同FP16和GPU，无分析性保存或Teacher诊断。保留学生功能所需feature tap及池化并计费。文本编码、denoiser、scheduler、VAE和PIL全部计时；模型常驻，功能context安装/移除也计入pipeline。未预约GPU或锁频，GPU guard每trial检查竞争。



| variant | median_seconds | speedup | denoiser_seconds_profiled | peak_allocated_gib |
| --- | --- | --- | --- | --- |
| cache2 | 1.20346 | 1.26014 | 0.96396 | 14.46827 |
| conditional | 0.88996 | 1.70405 | 0.65024 | 14.46802 |
| cutoff14 | 1.32820 | 1.14179 | 1.08974 | 14.46802 |
| extrapolate2 | 1.20320 | 1.26041 | 0.96380 | 14.46851 |
| full12 | 1.00836 | 1.50396 | 0.76487 | 14.46753 |
| full16 | 1.26310 | 1.20064 | 1.02107 | 14.46753 |
| full18 | 1.38859 | 1.09213 | 1.14912 | 14.46753 |
| full20 | 1.51653 | 1.00000 | 1.27817 | 14.46753 |
| s0_full64 | 0.92228 | 1.64433 | 0.67104 | 14.47681 |
| s0_full64_long | 0.92375 | 1.64172 | 0.67107 | 14.47681 |
| s0_selected_schedule | 1.09711 | 1.38230 | 0.84450 | 14.47681 |
| s1_lf32 | 0.92811 | 1.63401 | 0.67580 | 14.47025 |
| s1_lf32_long | 0.92842 | 1.63346 | 0.67523 | 14.47025 |
| s2_lf16 | 0.92809 | 1.63403 | 0.67514 | 14.46857 |
| selected_student | 1.09761 | 1.38167 | 0.85104 | 14.47025 |


速度样本2、质量样本60，不能伪装为同60样本时间。另保存 `speed_quality_same_prompts.csv`，在同两个timing prompts上配对速度与质量。参数、模型文件和GPU常驻开销也适用于所有baseline，峰值显存是Torch allocated，非整卡保留。

独立同步组件microbenchmark（不将中位数机械相加）：


| operation | median_ms |
| --- | --- |
| conditional_native | 32.44132 |
| feature_pooling | 0.06381 |
| input_packing | 0.04093 |
| expert | 0.88279 |
| guidance_recovery | 0.13577 |


最终所选混合学生best_middle_student：前6 Full、中间8 Expert、最后6 C-only，测试LPIPS=0.2970，pipeline加速1.382×。cutoff14为LPIPS=0.0497、1.142×；Full16为0.0887、1.201×；Full12为0.1824、1.504×。Full12在实测均值上同时更快、配对LPIPS更低。学生的单步额外成本虽小，预测误差仍是主要问题。全14步学生可在工程上完全去掉U，但与Full CFG差异大，不支持同等保真替代；当前最佳混合方法本身仍使用6个U步骤。

60新prompt的配对LPIPS差值（candidate−reference，负值表示更接近Full；CI按同一image group差值bootstrap）：

| candidate | reference | metric | prompt_groups | candidate_minus_reference | ci_low | ci_high | candidate_win_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s1_lf32 | conditional | lpips_vgg_256 | 60 | -0.05784 | -0.07588 | -0.03964 | 0.85000 |
| selected_student | conditional | lpips_vgg_256 | 60 | -0.22242 | -0.24247 | -0.20171 | 1.00000 |
| selected_student | full12 | lpips_vgg_256 | 60 | 0.11467 | 0.09591 | 0.13328 | 0.06667 |
| s1_lf32 | s0_full64 | lpips_vgg_256 | 60 | -0.00268 | -0.01081 | 0.00478 | 0.53333 |
| selected_student | s0_selected_schedule | lpips_vgg_256 | 60 | -0.00897 | -0.01323 | -0.00481 | 0.73333 |
| oracle32_first14 | cutoff14 | lpips_vgg_256 | 60 | 0.08738 | 0.08005 | 0.09448 | 0.00000 |

## 诊断提示词闭环

10个人工挑战prompt额外生成Full20、C-only、cutoff14、Full16、Full/LF学生、所选混合调度及Oracle32。它们来自固定手写diagnostics，不是COCO最终独立测试。数值在quality_summary.csv的diagnostic cohort，图像在images/diagnostic/，属性观察单列。

![speed_quality_pareto](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/speed_quality_pareto.png)

![selected_cfg_schedule](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/selected_cfg_schedule.png)

![teacher_student_state_shift](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/teacher_student_state_shift.png)

## 正确性与可恢复性

- 频率测试覆盖Full频谱角落、strict Nyquist、带限roundtrip、bilinear坐标、aliasing、Parseval及16通道patch重排。
- Hidden采集和部署采用相同数学area算子；LF16训练复用32网格再池化，部署直接64→16，FP16分步/内核舍入不同。真实feature与Expert预测的差异上限单列pooling_numerical_controls.json，不宣称bitwise feature一致。
- Expert零输出、梯度和timestep反归一化测试通过；实际checkpoint native hook、Stage1最终latent及Teacher标签identity控制通过。
- Zero Expert与C-only最终latent相同，20步均无U调用。学生部署图像逐步审计expert阶段batch=1、无Teacher隐藏调用。
- prompt/image_id所有组互斥；模型选择记录先于最终测试；训练optimizer/scaler/CPU与CUDA RNG状态完整。
- 原baseline/core及安装源码各phase SHA不变，Stage1/2文件未修改。审计核查 1564 个1024px输出（含复用链接），其中相同checkpoint/相同调度复用 106 个输出。
- 进度按prompt/image原子写入，训练按完整epoch保存；重跑原命令恢复。正式测试中曾主动暂停本进程以降低无损PNG压缩级别、复用SHA相同的checkpoint输出，已完成样本与锁定selection保留，旧资源日志存档在attempts/；该IO优化不改变图像像素或推理协议。

## 图像观察与科学边界

助手已视觉检查E9诊断面板和两个COCO验证案例：apple/pear的计数错误在Full baseline已存在，不能归因于学生；蓝立方体/红球关系在这些Oracle例子中保持。验证集woman/TV和surfer例子中，混合学生保留广义语义，但改变TV位置、房间构图、人物姿态或浪管形态；C-only改变更大，cutoff14/Full16较接近baseline。新测试集的成功/失败案例由case_index.csv标出，所有图来自真实生成。

助手已逐图视觉检查10个固定诊断prompt的Full20、所选混合学生、cutoff14与Full16，共40条属性观察（未盲评，不是独立人类评测，不汇总成自动准确率）。数量、精确文字、小目标/远景、前后关系等错误在Full baseline中也已存在：例如苹果/梨仅可见2+1，OPEN字形错误，黄色鸟是近景大鸟，杯子看似在盒上。不能把这些原有失败全部归因于学生。学生通常保留蓝立方体/红球关系、两只黑白狗、粉墙绿地与市场主题，但改变房间几何、织物纹理、枝条和人物位置，并使文字更破碎。逐项记录见diagnostic_attribute_observations.csv，原始图可核查。

新测试集中相对最好案例COCO image132499（clock tower，LPIPS0.1376）保留高砖塔与蓝天，但学生钟面由白变绿、装饰细节变化，仍非近乎无损的“成功”。最差案例image500477（剪羊毛，LPIPS0.4104）明显改变可见人物面部、手臂及羊毛堆构图。广义文本语义可以仍然成立；这些首先是Full参考的保真失败，不能只凭LPIPS认定绝对质量。面板为真实生成图，且各案例来源、prompt/seed和成败筛选依据可追溯。


所有图表来自CSV或真实生成图，海盐珊瑚配色，高质量PNG/PDF与绘图脚本保留。`case_index.csv`标记test来源、image_id及LPIPS；prompt文本与seed可回查manifest。诊断提示词为人工编写，不是COCO。成功与失败案例不能泛化为全数据结论。
训练规模、固定timestep/CFG/分辨率、少量种子、空negative prompt限制了外推；没有证明其它模型、CFG尺度、negative prompt或scheduler同样成立。没有自动部署、commit或push。

![test coco_000000132499](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/case_coco_000000132499.png)

![test coco_000000564484](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/case_coco_000000564484.png)

![test coco_000000445313](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/case_coco_000000445313.png)

![test coco_000000500477](/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/figures/case_coco_000000500477.png)

## 文件与产物

代码：`experiments/spatial_cfg/stage3/`；轻量汇总：`results/spatial_cfg/stage3_20261213_v1/`。
全部特征、checkpoint、生成图片、日志和图表：`/data/generative-model-final-project/outputs/spatial_cfg/stage3_20261213_v1/`。
Checkpoint索引：`checkpoints/*/best.pt` 与 `last.pt`，附optimizer、配置、RNG、split IDs。具体路径及updates见 `audit.json`。
阶段性未做项目及原因：S3/LF8因E9明显失真跳过；300–500及1000–2000扩展、student-trajectory/on-policy和复杂loss因基础预测门槛未通过而未触发；B3因B2低频误差过大停止；未训练Router或动态多分辨率模型；未用小样本FID作结论，也未伪造计数/属性自动评分。

相关工作：[Plug-and-Play Diffusion Distillation](https://arxiv.org/abs/2406.01954)、[FasterCache](https://arxiv.org/abs/2410.19355)、[ElasticDiffusion](https://elasticdiffusion.github.io/)、[Adaptive Guidance](https://arxiv.org/abs/2312.12487)、[DiTFastAttn](https://arxiv.org/abs/2406.08552)、[FDG](https://arxiv.org/abs/2506.19713)。不把小模型蒸馏、低分辨率class direction、频段差异或时间截止本身宣称原创。
