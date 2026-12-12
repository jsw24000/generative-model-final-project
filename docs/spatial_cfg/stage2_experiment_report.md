# Stage 2：PixArt-Σ CFG 差分表征与上下文恢复实验报告

运行日期：2026-12-12；运行 `stage2_20261212_v1`。本文数值由真实CSV和审计结果生成。

## 结论

空间Guidance、稀疏网络上下文偏差和生成轨迹敏感性是三个不同问题。中间层匹配确实比非匹配准确，浅层差分也较平滑；但连续稀疏传播破坏差分，简单恢复无法使整个网络保真。
补齐上下文改善单层注意力，但成本较高，单层改善不能直接外推到完整传播。
条件引导和轻量线性恢复只带来有限空间恢复收益，真实Anchor预测偏差仍占主导。
短期历史可降低Oracle空间恢复误差；真实稀疏残差仍须与简单时间缓存比较，不能把Teacher残差潜力当作实际加速。
本轮不将任一高失真方案称为保真加速成功；可实施方案及创新边界见 `stage2_method_decision.md`。

## 数据、模型与统计单位

沿用官方PixArt-Sigma-XL-2-1024-MS，revision `e102b3591cc82e97071b8b4cb90d834d0c487207`，FP16、1024×1024、20步DPM-Solver++、CFG4.5、空negative prompt、关闭resolution binning、batch1。
本地Torch2.8.0+cu128、Diffusers0.33.1、Transformers4.51.3。没有改变精度/后端来偏袒某一配置，没有训练PixArt。
复用Stage1的66轨迹（50 COCO2014 validation、10人工诊断、6额外seed）。它是项目固定子集，不是论文未公开的30K精确列表。
机制研究与闭环主表固定6 COCO+6诊断，覆盖背景/计数/关系/小目标/纹理/文字。E5全部20步×28层，E6选3步×5个代表层。
E7 30/5/15 COCO prompt独立训练/验证/测试，所有诊断留出；E8校准35/测试15。额外seed不作为独立prompt。
先对每条轨迹求时间均值再跨prompt统计，诊断与种子敏感性组单列。小样本均值不是普遍性保证。

## 正确性与资源

5项单元测试通过：完整patch的FP32投影等价、DPM多步状态隔离、局部引导anchor一致性、残差恢复恒等控制，以及频率分界/Parseval能量一致性。
实际checkpoint的100% forward逐元素一致；12个真实闭环Full CFG最终latent与Stage1逐元素相同。
完整KV+anchor Q与完整Q的最大相对误差为0.000559；normalized KV线性恢复顺序控制为0.001549，处于FP16不同形状/顺序的数值误差范围。绝对最大差、RMS逐层保存在numerical_controls.csv，不能只按最大绝对值判断失败。
P0/P1 FP32投影最大差为0；FP16完整/打包Conv内核产生微小输入舍入，可沿28层放大，分别报告最终差异，不归因于位置身份错误。
5秒采样最大RSS 22.41 GiB，最低available RAM 174.71 GiB，系统CPU峰值 1.85%，本进程CPU峰值 175.4%（100%=一个逻辑核）。最大线程数 12，包含后台线程。全系统Swap进/出峰值 507.0/0.0 页/秒；仅有一个高于阈值的5秒窗口，没有连续3窗口的持续压力。当时available RAM约179.9GiB。
所有主要任务串行，intra/inter-op=2/1，进程nice10、4 CPU affinity。每5秒记录资源并在小单元检查GPU竞争；未发生压力停机。无模型或数据重下载。
baseline、Stage1 core和安装源码SHA256不变；评价包仅安装在独立stage2-eval环境。

## E4：输入组织与位置

2 COCO+1诊断，0/9/19步，两档密度。下表为2 COCO、25%支撑，均匀恢复到128×128 latent。

| method | relative_l2_mean | c_relative_l2_mean | u_relative_l2_mean | cfg_relative_error_mean |
| --- | --- | --- | --- | --- |
| P0_gather | 3.1097 | 1.0401 | 1.0396 | 0.1526 |
| P1_patch_first | 3.1144 | 1.0401 | 1.0395 | 0.1533 |
| P2_compact_pos | 2.2370 | 1.0481 | 1.0477 | 0.0997 |
| P3_oracle_iid_noise_corrected | 1.6371 | 0.9414 | 0.9414 | 0.0687 |
| P3_oracle_residual_rescaled | 1.6820 | 0.9382 | 0.9381 | 0.0686 |
| P3_raw_area | 1.2270 | 0.9417 | 0.9416 | 0.0573 |

P1数学上与P0等价，不能将FP16内核舍入漂移解释为patch改变。
P2使用checkpoint自己的base_size/interpolation_scale生成compact sincos；位置差已实测，不假定等价或极大。
P3_raw_area改变噪声方差；teacher残差rescaled仅是诊断，不保证iid。另做已知独立Gaussian噪声的Oracle控制：对不重叠area噪声乘下采样factor，恢复约单位方差，full/low两者统一尺度比较。
该Oracle依赖最终clean latent，且低分辨率预测目标与原始anchor不同，不是可部署观察值。E4小样本未显示足够保真的G，因此不扩展P3到大规模闭环或E7训练。

## E5：差分是浅层有效、深层易失真的信号

中间层`D=U-C`，输出G=`C-U`，符号明确区分。下表是6 COCO的20步均值；Local使用真实当前层输入，Cumulative从第0层连续稀疏。

| layer | d_over_c_mean | d_reconstruction_error_mean | delta_reconstruction_error_mean | matched_relative_l2_mean | asym_relative_l2_mean | local_matched_relative_l2_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0092 | 0.1019 | 0.1019 | 0.1083 | 2.2203 | 0.1083 |
| 6 | 0.0830 | 0.3661 | 0.4440 | 0.9188 | 5.5723 | 0.4020 |
| 13 | 0.1241 | 0.5615 | 0.5746 | 1.2340 | 4.9938 | 0.2171 |
| 20 | 0.0830 | 0.6121 | 0.6319 | 1.5495 | 7.3088 | 0.3003 |
| 27 | 0.0429 | 0.6919 | 0.6403 | 2.7912 | 10.5846 | 0.2368 |

共有偏差抵消必须相对于真实D评价：bias cosine高仍可能剩余数倍于D的误差。
Local明显优于Cumulative，表明局部近似能力和累计传播稳定性不同；不能仅以某一层attention相似宣布全网可共享。
ΔD并非普遍更易恢复，因此不展开可选差分流累加，避免把新误差不断积分。
首个文本注入前self-attention的C/U输入差分接近零，绝对RMS单列；块输出的D与当前块新增delta-D分开。
代表层self-attention、cross-attention、FFN输入/输出仅保存标量，详见e5_submodules_summary.csv，没有加速文本cross-attention。
2提示词×3步×3层的U替换/完整后缀干预表明：小hidden误差仍可造成较大G误差；该后缀仍完整计算，属于Oracle机制分析，绝不计加速。

| group | layer | method | hidden_relative_l2_mean | relative_l2_mean | cfg_relative_error_mean |
| --- | --- | --- | --- | --- | --- |
| coco | 6 | asym | 0.2143 | 8.4292 | 0.5376 |
| coco | 6 | matched | 0.0529 | 0.6155 | 0.0275 |
| coco | 6 | oracle | 0.0201 | 0.3210 | 0.0111 |
| coco | 13 | asym | 0.4095 | 9.4519 | 0.6291 |
| coco | 13 | matched | 0.1271 | 0.9513 | 0.0447 |
| coco | 13 | oracle | 0.0527 | 0.4838 | 0.0200 |
| coco | 20 | asym | 0.3391 | 10.7715 | 0.7451 |
| coco | 20 | matched | 0.0835 | 1.2019 | 0.0653 |
| coco | 20 | oracle | 0.0387 | 0.6787 | 0.0335 |
| diagnostic | 6 | asym | 0.2193 | 6.5816 | 0.4143 |
| diagnostic | 6 | matched | 0.0550 | 0.4864 | 0.0226 |
| diagnostic | 6 | oracle | 0.0221 | 0.2651 | 0.0107 |
| diagnostic | 13 | asym | 0.3706 | 7.9754 | 0.5192 |
| diagnostic | 13 | matched | 0.1385 | 0.8224 | 0.0335 |
| diagnostic | 13 | oracle | 0.0571 | 0.3747 | 0.0158 |
| diagnostic | 20 | asym | 0.3226 | 9.4377 | 0.6404 |
| diagnostic | 20 | matched | 0.0830 | 0.9945 | 0.0449 |
| diagnostic | 20 | oracle | 0.0298 | 0.4491 | 0.0196 |

![E5 layer/timestep](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/e5_layer_timestep_heatmaps.png)

## E6：上下文恢复的局部收益与多层成本

固定真实U anchor query，比较anchor-only KV、C补齐、Asym/Matched差分、Oracle差分和完整U KV。
raw hidden恢复后再LayerNorm与normalized projected KV恢复并不等价；两种空间分别测量，线性投影的交换关系只在同一归一化空间检验。
单层注意力的6 COCO、5层×3步均值如下，固定真实U Query以隔离上下文：

| method | relative_l2_mean | rmse_mean |
| --- | --- | --- |
| asym | 0.6749 | 1.2942 |
| cshare | 0.1365 | 0.2177 |
| matched | 0.2122 | 0.3599 |
| oracle_difference | 0.0587 | 0.1185 |
| oracle_difference_KV | 0.0581 | 0.1178 |
| oracle_full | 0.0000 | 0.0000 |
| sparse | 0.4722 | 0.9728 |

本地完整C、两个稀疏分支逐层推进；恢复非anchor真正进入后续self-attention KV。C也使用完整参考上下文，不能把只有U变路径的结果称为原E3严格独立匹配。
更改上下文后重新测量bias相关，见下表（6 COCO×3步），未沿用E3相关性。

| method | relative_l2_mean | cosine_mean | cfg_relative_error_mean | bias_cosine_mean |
| --- | --- | --- | --- | --- |
| asc_all | 1.7065 | 0.2461 | 0.0505 | n/a |
| asc_key | 0.6193 | 0.8154 | 0.0251 | n/a |
| asym_every1 | 0.8988 | 0.4884 | 0.0450 | 0.0376 |
| asym_uonly | 0.9043 | 0.4833 | 0.0450 | n/a |
| cshare_every1 | 0.9970 | 0.2244 | 0.0451 | 0.0178 |
| cshare_uonly | 1.0000 | 0.2208 | 0.0452 | n/a |
| matched_every1 | 0.8994 | 0.4880 | 0.0450 | 0.0317 |
| matched_every4 | 2.6497 | 0.1927 | 0.1444 | 0.9689 |
| matched_every7 | 3.2025 | 0.0564 | 0.1655 | 0.9269 |
| matched_key | 2.2732 | 0.1879 | 0.1332 | 0.9460 |
| matched_sensitive | 2.5032 | 0.1405 | 0.1397 | 0.8578 |

同一两个性能提示词的同步denoiser中位数均值（ms）：

| method | median_ms |
| --- | --- |
| asc_all | 49.9876 |
| asc_key | 60.1918 |
| asym_every1 | 76.1446 |
| asym_uonly | 74.5183 |
| cshare_every1 | 57.8281 |
| cshare_uonly | 55.9807 |
| full | 62.1299 |
| full_c | 31.6950 |
| matched_every1 | 78.0018 |
| matched_every4 | 58.4379 |
| matched_every7 | 55.1110 |
| matched_key | 56.6433 |
| matched_sensitive | 55.1844 |
| sparse_uc | 25.9734 |

每层Matched恢复的总成本超过Full，因此只生成两个失败案例；主表保留C-share与每4层Matched。固定5层ASC只共享self-attention输出，不共享文本cross-attention，也没有实现原论文联合策略搜索。
另外补充Full C+单稀疏U的C-share/Asym，不为简单共享方法强加稀疏C成本；表中`*_uonly`不属于Matched，因C完整计算而没有稀疏C偏差，bias cosine标为n/a。它有独立100%支撑控制与真实pipeline对照。
独立microbenchmark分开记录Gather/Scatter、1152维恢复、LayerNorm、QKV投影及attention，总成本不能由理论token比例推断。

![E6 context](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/e6_context_cost_accuracy.png)

## E7：条件先验的有限收益

同一25%Oracle Anchor，留出15 COCO，20步。频率误差列是高频重建误差能量/真实G总能量，和G自身的高频占比不同。

| method | relative_l2_mean | high_error_energy_over_g_mean | cfg_relative_error_mean | relative_l2_count |
| --- | --- | --- | --- | --- |
| R0_bilinear | 0.7369 | 0.3931 | 0.0429 | 15 |
| R1_local_idw | 0.7021 | 0.3682 | 0.0407 | 15 |
| R2_C_layer0 | 0.6995 | 0.3689 | 0.0404 | 15 |
| R2_C_layer13 | 0.6987 | 0.3684 | 0.0403 | 15 |
| R2_C_layer27 | 0.6955 | 0.3664 | 0.0401 | 15 |
| R3_clean_guided | 0.6906 | 0.3623 | 0.0400 | 15 |
| R4_all | 1.0020 | 0.4505 | 0.0501 | 15 |
| R4_c | 1.0013 | 0.4508 | 0.0501 | 15 |
| R4_h | 1.0008 | 0.4517 | 0.0501 | 15 |
| R4_h_t | 1.0019 | 0.4515 | 0.0501 | 15 |
| R4_xt | 1.0010 | 0.4503 | 0.0501 | 15 |
| R5_anchor_consistent | 0.6863 | 0.3630 | 0.0391 | 15 |
| R5_linear_residual | 0.7013 | 0.3982 | 0.0403 | 15 |

R1只用8个空间近邻；R2结合局部空间与16维C特征，比较0/13/27层；R3用实际scheduler的epsilon参数化：sigma表是sigma_t/alpha_t，`x0_hat=x_t/alpha_t-sigma_ratio*epsilon_c`。
R4/R5为固定ridge线性probe，参数量为 {'R4_xt': 288, 'R4_c': 288, 'R4_h': 272, 'R4_h_t': 288, 'R4_all': 800, 'R5_linear_residual': 1056}，拟合用时 4.88 秒，特征按prompt独立划分。
R4输入分别为x_t、epsilon_c、C投影、有无t、联合输入；R5在双线性基础上拟合残差，并区分强制Anchor一致性。
线性无Anchor失败只限定本轮16维固定投影与线性模型，不能推断所有C特征或小CNN均不可行。
真实E3 Asym/Matched及E6 C-share/每4层Matched Anchor均单独评估，Oracle恢复收益不足以消除网络观测偏差。R5仅在Oracle Anchor上训练，真实分布偏移明确保留；没有用测试样本调参。
下表为相同6个COCO机制提示词、0/9/19步的E6真实Anchor，包含训练/测试提示词，属于机制比较而非独立训练泛化结论：

| source | method | relative_l2 | cfg_relative_error |
| --- | --- | --- | --- |
| cshare_every1 | Cguided | 0.9702 | 0.0439 |
| cshare_every1 | R5 | 0.9793 | 0.0440 |
| cshare_every1 | bilinear | 0.9970 | 0.0451 |
| cshare_every1 | clean_guided | 0.9688 | 0.0439 |
| matched_every4 | Cguided | 2.2373 | 0.1201 |
| matched_every4 | R5 | 1.7824 | 0.0848 |
| matched_every4 | bilinear | 2.6497 | 0.1444 |
| matched_every4 | clean_guided | 2.2463 | 0.1205 |

只把较简单的clean-guided恢复推进Oracle及实际C-share闭环，其总pipeline成本也在性能主表；没有额外调用视觉专家辅助推理。
和Stage1已完成的R0 Oracle双线性闭环进行相同prompt、相同seed、相同VGG256协议的比较：G重建误差改善并没有带来更低图像变化，R3反而更差。不重新运行E1。

| group | r0_lpips | r3_lpips | r3_minus_r0 |
| --- | --- | --- | --- |
| coco | 0.1072 | 0.1402 | 0.0330 |
| diagnostic | 0.0978 | 0.1044 | 0.0066 |

![Oracle recovery paired changes](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/e7_oracle_recovery_closed_loop.png)

![E7 heldout](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/e7_prompt_heldout_recovery.png)

## E8：时间残差、频率与Scheduler

15个留出COCO的Oracle Anchor研究；差值按同一步、同一prompt的当前空间插值配对，delta<0才是改善。不同lag原本覆盖步数不同，表内的paired delta使用各自相同时间域。

| scale | lag | relative_l2_mean | paired_delta_vs_current_bilinear_mean | residual_norm_over_g_mean |
| --- | --- | --- | --- | --- |
| anchor_fit | 1 | 0.5920 | -0.1435 | 0.7398 |
| anchor_fit | 2 | 0.6951 | -0.0427 | 0.9091 |
| anchor_fit | 3 | 0.7307 | -0.0150 | 0.9687 |
| anchor_fit | 5 | 0.7805 | -0.0025 | 0.9953 |
| calibrated | 1 | 0.5966 | -0.1389 | 0.7561 |
| calibrated | 2 | 0.6969 | -0.0409 | 0.9205 |
| calibrated | 3 | 0.7311 | -0.0146 | 0.9749 |
| calibrated | 5 | 0.7808 | -0.0022 | 0.9973 |
| current_bilinear | 0 | 0.7369 | -0.0000 | n/a |
| none | 1 | 0.6303 | -0.1052 | 0.7925 |
| none | 2 | 0.7729 | 0.0351 | 1.0160 |
| none | 3 | 0.8294 | 0.0837 | 1.1095 |
| none | 5 | 0.8730 | 0.0900 | 1.1429 |
| oracle_fit | 1 | 0.5917 | -0.1438 | 0.7395 |
| oracle_fit | 2 | 0.6949 | -0.0429 | 0.9090 |
| oracle_fit | 3 | 0.7307 | -0.0150 | 0.9686 |
| oracle_fit | 5 | 0.7805 | -0.0025 | 0.9952 |

`none`不缩放；`calibrated`仅35训练prompt确定每步系数；`anchor_fit`用当前Oracle Anchor拟合，推理可用性取决于Anchor是否可信；`oracle_fit`用当前完整G拟合，仅作Oracle上界。
历史G本身、残差、scaled残差的绝对范数与频率占比分开保存，高频占比高不等于高频绝对能量大。
真实闭环缓存仅来自当前实际轨迹过去的full refresh，不读baseline历史；真实Matched/Asym残差观测没有Oracle完整U。
Scheduler反事实从同一x_t、step index、model_outputs历史分别深复制，逐步重放20步teacher历史。它测量一步状态误差，不是整个近似闭环的误差上界。
低/高频边界.25 cycles/token，额外低中高频统计边界.125/.25。Full、仅低频、仅高频、低+0.5高、高+0.5低采用相同早0–5/中7–12/晚14–19六步窗口。
分析把能量、恢复误差、epsilon误差、一步更新误差和最终图像变化分开；不能用某一个G relative error替代生成评价。

![E8 scheduler](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/e8_scheduler_counterfactuals.png)

对每个提示词的12种频率/窗口干预，比较Teacher一步指标与实际闭环LPIPS的Spearman，再跨6个COCO求均值。该统计以prompt为单位，不将72张相关图片假设为72个独立样本；N=6仅作机制探索。

| group | metric | mean | std | count |
| --- | --- | --- | --- | --- |
| coco | eps_relative_error | 0.0618 | 0.2423 | 6 |
| coco | error_over_full_update | 0.6235 | 0.1419 | 6 |
| coco | next_error_norm | 0.4685 | 0.3339 | 6 |
| coco | relative_l2 | 0.5979 | 0.1136 | 6 |

## 闭环生成与实际速度

下表图像为同一6 COCO，诊断另见quality_summary.csv；LPIPS/SSIM反映相对Full的变化，CLIP是独立文本图像对齐信号。

| variant | lpips_vgg_256_mean | ssim_256_mean | clip_cosine_mean | lpips_vgg_256_count |
| --- | --- | --- | --- | --- |
| algebra_full_k1_all | 0.0145 | 0.9863 | 0.3206 | 6 |
| asc_all_k1_all | 0.4829 | 0.5116 | 0.3247 | 1 |
| asc_key_k1_all | 0.2693 | 0.7441 | 0.3223 | 6 |
| cache_k2_all | 0.1943 | 0.8096 | 0.3168 | 6 |
| cache_k3_all | 0.2412 | 0.7709 | 0.3188 | 6 |
| cache_k5_all | 0.3509 | 0.6617 | 0.2927 | 6 |
| conditional_k1_all | 0.5465 | 0.5195 | 0.2618 | 6 |
| context_cshare_clean_k1_all | 0.4973 | 0.5619 | 0.2722 | 6 |
| context_cshare_k1_all | 0.4981 | 0.5616 | 0.2751 | 6 |
| context_matched_4_k1_all | 0.5111 | 0.4844 | 0.3080 | 6 |
| context_matched_k1_all | 0.2879 | 0.7311 | 0.3610 | 1 |
| contextu_cshare_k1_all | 0.4974 | 0.5631 | 0.2741 | 6 |
| extrapolate_k2_all | 0.1603 | 0.8432 | 0.3196 | 6 |
| extrapolate_k3_all | 0.2465 | 0.7516 | 0.3163 | 6 |
| extrapolate_k5_all | 0.3670 | 0.6488 | 0.2846 | 6 |
| full_k1_all | 0.0000 | 1.0000 | 0.3217 | 6 |
| late_cutoff_k1_all | 0.0453 | 0.9679 | 0.3211 | 6 |
| matched_k1_all | 0.6466 | 0.3962 | 0.2394 | 6 |
| oracle_clean_k1_all | 0.1402 | 0.8735 | 0.3216 | 6 |
| residual_asym_k2_all | 0.7110 | 0.2619 | 0.2253 | 6 |
| residual_matched_k2_all | 0.4037 | 0.6189 | 0.3155 | 6 |
| scaled_cache_k2_all | 0.1781 | 0.8287 | 0.3176 | 6 |

下表速度和质量严格使用同一两个提示词（1 COCO+1诊断）。2 warmup、5次重复，中位数后跨两提示词均值。pipeline包含文本编码、20步denoising、VAE、PIL后处理，不含PNG压缩与指标计算。

| variant | median_seconds | speedup | denoiser_ms_per_step | lpips_vgg_256 | clip_cosine | peak_allocated_gib |
| --- | --- | --- | --- | --- | --- | --- |
| algebra_full_k1_all | 1.4938 | 0.9793 | 64.0057 | 0.0034 | 0.3171 | 14.4604 |
| asc_key_k1_all | 1.4459 | 1.0118 | 61.6367 | 0.3045 | 0.3243 | 14.4602 |
| cache_k2_all | 1.1806 | 1.2391 | 48.3705 | 0.1450 | 0.3158 | 14.4606 |
| cache_k3_all | 1.0667 | 1.3715 | 42.8155 | 0.1893 | 0.3255 | 14.4605 |
| cache_k5_all | 0.9756 | 1.4994 | 38.2594 | 0.3061 | 0.3097 | 14.4609 |
| conditional_k1_all | 0.8617 | 1.6977 | 32.4813 | 0.4277 | 0.2946 | 14.4606 |
| context_cshare_clean_k1_all | 1.3911 | 1.0516 | 58.6560 | 0.3815 | 0.3143 | 14.4608 |
| context_cshare_k1_all | 1.3730 | 1.0654 | 58.2391 | 0.3804 | 0.3160 | 14.4609 |
| context_matched_4_k1_all | 1.2714 | 1.1507 | 53.1509 | 0.4466 | 0.3195 | 14.4610 |
| contextu_cshare_k1_all | 1.3462 | 1.0867 | 56.3099 | 0.3804 | 0.3162 | 14.4664 |
| extrapolate_k2_all | 1.1647 | 1.2561 | 47.6932 | 0.1037 | 0.3101 | 14.4611 |
| extrapolate_k3_all | 1.0738 | 1.3623 | 43.1307 | 0.1838 | 0.3200 | 14.4614 |
| extrapolate_k5_all | 0.9803 | 1.4924 | 38.5131 | 0.3084 | 0.3076 | 14.4614 |
| full_k1_all | 1.4629 | 1.0000 | 63.9259 | 0.0000 | 0.3172 | 14.4594 |
| late_cutoff_k1_all | 1.3040 | 1.1219 | 54.5641 | 0.0343 | 0.3228 | 14.4604 |
| matched_k1_all | 1.3028 | 1.1229 | 50.1468 | 0.6053 | 0.2708 | 14.4609 |
| oracle_clean_k1_all | 1.5019 | 0.9741 | 64.1109 | 0.0793 | 0.3269 | 14.4609 |
| residual_asym_k2_all | 1.3502 | 1.0835 | 56.9021 | 0.7913 | 0.2201 | 14.4614 |
| residual_matched_k2_all | 1.3522 | 1.0818 | 56.8118 | 0.3402 | 0.3160 | 14.4609 |
| scaled_cache_k2_all | 1.1711 | 1.2492 | 47.9486 | 0.1400 | 0.3155 | 14.4614 |

denoiser时间在另一次同步wrapper运行中测量；pipeline计时关闭分析/采集hooks，保留算法本身必需的上下文适配。缓存、额外稀疏C、投影、索引、插值均计入。
相同FP16、AttnProcessor2_0和Torch auto SDPA；kernel可随形状变化。没有GPU预约或锁频，只有两个计时提示词，属于探索性基准。
matched图像直接复用Stage1完成的E3文件，重新测量当前环境延迟，避免重做E3。
Oracle clean-guided仍计算完整U，仅研究恢复，不能作为可部署加速方案。

![Speed versus paired/semantic quality](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/speed_quality_frontier.png)

## 筛选后的COCO扩展

预设cache/extrapolation扩展门槛没有配置通过。因固定late cutoff在pilot显示低失真与约12%速度收益，另做自适应追加确认；cutoff14在pilot前已固定，没有搜索cutoff点。这不是预先注册的发现。 扩展到50 COCO。前6个为筛选样本，另外44个独立于这次策略选择，分别报告。以下CI是2000次prompt级配对bootstrap的95%区间，不把token或time当独立样本。LPIPS仍为paired变化，CLIP delta相对相同prompt的Full。

| screen_group | variant | n | lpips_mean | lpips_ci_low | lpips_ci_high | clip_delta_mean | clip_delta_ci_low | clip_delta_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all50 | full_k1_all | 50 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| all50 | late_cutoff_k1_all | 50 | 0.0490 | 0.0446 | 0.0534 | -0.0011 | -0.0024 | 0.0003 |
| holdout | full_k1_all | 44 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| holdout | late_cutoff_k1_all | 44 | 0.0495 | 0.0449 | 0.0541 | -0.0012 | -0.0025 | 0.0002 |
| screen | full_k1_all | 6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| screen | late_cutoff_k1_all | 6 | 0.0453 | 0.0338 | 0.0557 | -0.0006 | -0.0040 | 0.0023 |

留出分布尾部（均值改善不能保证每个prompt稳定）：

| variant | lpips_median | lpips_p90 | lpips_max | lpips_fraction_over_0p1 |
| --- | --- | --- | --- | --- |
| late_cutoff_k1_all | 0.0492 | 0.0692 | 0.0930 | 0.0000 |

![44 heldout COCO](/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/figures/expanded_temporal_holdout.png)

## 图像评价与适用范围

LPIPS复用本地VGG，RGB Lanczos256；SSIM用11×11 Gaussian sigma1.5 valid窗口。
独立stage2-eval环境复用本地Recap-CLIP ViT-L/16，revision445500e4，224px、FP32、BERT128 token、原始归一化余弦。
这不是论文scaled CLIPScore，也不是计数/OCR专家；分数接近不能证明几何、精细纹理或文字一致。没有在生成同时运行多个大型评价模型。
定性源：COCO图为2014 validation caption，保留image/caption ID和seed；diagnostic为人工提示词，没有伪造配套真实图。每张panel另有JSON写明完整prompt与来源。
计数、文字及小目标的逐图视觉观察另存qualitative_observations.csv；这是单次非盲agent检查，不是人工评审实验或OCR专家打分。baseline自身不一定满足prompt，不能将paired相似度当作绝对正确性。
机制12样本、闭环6 COCO规模不支持FID或生产级质量保证；本轮没有虚构FID、未做完整第三方方法复现，也未把负面线性probe泛化成不可恢复定理。

## 可复现产物和未扩展方向

- 源码与命令：`experiments/spatial_cfg/stage2/README.md`。
- 小型汇总：`results/spatial_cfg/stage2_20261212_v1/`；独立审计passed。
- 原始数据、投影、真实生成、逐步结果、资源日志、PNG+PDF：`/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1`。
- 审计覆盖 6720 条逐层行、66份紧凑特征、388张图和40个配置/提示词性能组合。
- 可选差分流、大训练网络、低分辨率大规模闭环未扩展，原因分别是delta假设不足、线性/真实观测收益有限、E4准确性不足；负面数据全部保留。
- 中途紧凑特征目录缺失导致一次collect及依赖fit失败，已补目录后成功重跑，失败启动日志保留。没有改动baseline或覆盖Stage1数据。
- 本轮没有自动commit/push；代码、文档和小表留在当前独立仓库供检查。

## 参考与复现边界

[DiTFastAttn](https://arxiv.org/html/2406.08552v2) 的ASC共享self-attention输出，本项目固定计划不等于其联合压缩搜索。
[FasterCache](https://arxiv.org/html/2410.19355v2) 在视频模型上缓存并调整CFG频率差，本项目图像G缓存/残差属于相关机制对照。
[Adaptive Guidance](https://arxiv.org/html/2312.12487v1) 以C/U对齐阈值切换CFG，另有历史仿射近似；固定late cutoff和简单G extrapolation不是其完整算法。
[ElasticDiffusion](https://arxiv.org/html/2311.18822v2) 的全局/局部内容分离用于任意尺寸生成；其机制不自动证明本PixArt设置下G可低分辨率无损恢复。
