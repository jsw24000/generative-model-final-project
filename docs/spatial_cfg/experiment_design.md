# Spatial CFG 实验设计与实现审计

## 原始实现

模型与依赖沿用已部署的 PixArt-Sigma-XL-2-1024-MS，revision
`e102b3591cc82e97071b8b4cb90d834d0c487207`，Diffusers 0.33.1、PyTorch 2.8.0+cu128。
FP16、1024×1024、20 步、CFG 4.5、空 negative prompt、关闭 resolution binning，batch=1。

已直接检查本机源码。batch 0 是无条件，batch 1 是条件。
Transformer 输出 8 通道，原始 Pipeline 对 8 通道先进行 CFG，再丢弃后 4 通道；
Scheduler 实际接收前 4 通道噪声预测。后 4 通道不进入本轮 G 分析。
原生实现的浮点顺序是 `epsilon_u + 4.5 * (epsilon_c - epsilon_u)`。
研究干预使用 FP32 的 `epsilon_c + 3.5 * G_hat` 后转回 FP16。
两者代数等价但 FP16 舍入顺序不同，所以同时记录纯压缩误差和包含舍入的预测差异。
100% identity 对照保留原始 Scheduler 输入，以验证无干预数值等价。

## Patch 与位置身份

latent 为 4×128×128。2×2 patch 后是 64×64=4096 token，每个有效噪声 token 为 16 维。
有效 token 的内部顺序为 channel、patch row、patch column。
原始输出投影顺序却是 patch row、patch column、output channel；适配器明确转换，不能直接截取投影的前半维。

网格采用 `round(linspace(0,63,n))` 的笛卡尔积，n=64/48/32/16，对应100/56.25/25/6.25%。
坐标包含两端，整数舍入会造成局部间距不同，恢复器使用实际坐标进行分段双线性插值。
这仍然是可分离的笛卡尔网格，不把任意无序 anchor 误当规则图像。
额外不规则采样研究使用真实坐标的 IDW（8 邻居，距离平方倒数）。

## E1

离线同时测试 token-level（16×64×64）和 latent-level（4×128×128）两种表示。
area downsampling + bilinear 是低频表示实验；直接采样原始网格值再恢复是 anchor 采样实验。
二者分别统计，不把 area 平均当作稀疏模型可以直接获得的值。

relative L2=`||G-G_hat||/max(||G||,1e-8)`；NMSE=`sum(error²)/(sum(G²)+1e-12)`；
RMSE 是所有有效通道和空间位置的绝对均方根；cosine 逐样本、逐步计算。
参考与恢复范数都低于1e-8时 cosine 定义为1，同时保留 near-zero 标记。
统计运算均为 FP32。频谱使用完整二维 FFT 的平方幅值，包含 DC，按 cycles/token 或 cycles/latent
分别划分低频 <0.125、中频[0.125,0.25)、高频≥0.25，不跨两种表示混淆物理频率。

闭环测试三档密度的全程干预，以及25%密度的早期0–6、中期7–13、后期14–19步干预，
另有 conditional-only。每一步都根据当前受干预 x_t 重新计算两分支。
这些实验计算完整两分支，是 Oracle Intervention，不能视作真实加速。

## E2

固定25% anchor 与坐标感知双线性恢复，目标是每个16维 token 的误差范数。
同时分析按 token guidance magnitude 归一化的误差。
当前条件预测梯度/局部残差、条件 clean-latent 结构、选定层条件特征统计和稀疏样本插值分歧为当前因果信号。
当前完整 G magnitude 是 Oracle，不进入轻量预测器。
历史误差与 magnitude 使用严格过去的1/2/3/5步；历史时间差分只用两个过去步骤。
周期刷新2/3/5/10步时，不把当前刷新步骤的真实误差作为免费预测成绩计入。

validation study 使用额外205个非 anchor 观测，以高斯邻域加权传播其真实观测误差。
为了避免“观测位置直接命中”抬高结果，所有排序指标均在同时排除初始 anchor 和 validation 点的相同域上计算。
Top-K 为该域的10%，同时报告相关、Top-K recall、AP和额外同预算 anchor 的真实误差能量覆盖率。
稀疏 validation 与额外采样均由完整 teacher 模拟，不能忽略 E3 中实际稀疏上下文引起的预测变化。

补充采样比较全部采用1434个观测和相同 IDW 恢复，包括准均匀网格裁剪、随机补充、validation 引导补充、
当前真实误差 Oracle 补充。Oracle 补充只是参考策略，不声称是全局最优上界。

轻量 Ridge 探查在按原始 COCO image/prompt ID 分离的35个提示词训练，其余15个 COCO和所有诊断提示词测试。
同一诊断提示词的不同种子不会跨训练测试。输入/目标使用 log1p；只对训练提示词拟合标准化和回归。
该模型不修改 PixArt 权重，也不等于实际完成了低成本动态 Selection 算法。

## E3

本地适配沿用原始 PatchEmbed、绝对位置编码、AdaLN、caption projection、28个 attention/FFN blocks 和输出投影。
仅在位置编码后 gather 空间 token，输出保留原坐标再恢复。
本 checkpoint 的 blocks 没有二维卷积或额外空间 KV compression；发现不支持的空间卷积时会显式拒绝运行。
没有静默关闭原模块。

同状态比较读取相同 baseline x_t：Full、Oracle、Asym1、Asym2、Matched。
记录 b_c、b_u、两者 cosine、差分范数、差分相对于 b_u 的比值，以及恢复偏差与采样误差分解残差。
最终噪声误差单独用3.5倍 guidance 误差除以真实 scheduler prediction 范数报告。

真实闭环 Asym 计算完整 C 和稀疏 U；Matched 计算完整 C 加 batch=2 的稀疏 U/C。
原始 Pipeline 的 full batch=2 Transformer 调用在项目封装内被真实分支调度替代，不额外计算完整 U。
所有方法仍采用完整 Conditional Prediction 加恢复 Guidance 的最终更新。
记录 batch=1 与 batch=2 完整预测的调度数值差异，避免把 FP16 调度差异误解释为压缩效果。

主比较使用相同密度；额外Asym2边长40/24作为实际延迟邻近候选。
不同方法只在测得延迟接近时讨论近似同预算；不以相同 anchor 比例冒充同成本。
性能在完全去除采集 hooks 的独立阶段执行：每配置2次 warmup、5次完整 pipeline调用；
分支及恢复组件各3次warmup、12次同步重复。计时包含真实分支调度和恢复，不包含PNG写盘、绘图或感知指标。
GPU没有预约或锁定频率；记录有无其他计算进程，只作为探索性实测，不冒充严格受控的部署基准。

## 样本与指标边界

正式轨迹66条：50 COCO、10 diagnostic、6额外种子；三个组分别汇总。
E3闭环使用同一组6 COCO+6 diagnostics；性能使用其中1 COCO+1 diagnostic。
原始结果、逐步 CSV、采集源码、完整配置和图表均写入 `/data/generative-model-final-project/outputs/spatial_cfg/`。
聚合先在提示词内平均，再跨提示词统计，不把相邻 token 和时间步当作独立样本扩大样本量。
SSIM和LPIPS均对RGB图像用PIL Lanczos缩放至256×256计算，具体协议另存。
LPIPS复用现有VGG权重，不下载专家模型。没有已准备好的CLIP评估器，因此不编造CLIP或绝对文本一致性数值。
paired similarity反映相对于原始生成的变化，不等价于绝对质量。
