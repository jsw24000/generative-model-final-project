# Stage 2 设计与预先约定

日期：2026-12-12。运行名：`stage2_20261212_v1`。复用 `exploratory_20261210_v1` 的66条轨迹；不重新进行 E1–E3。

目标是判别四个方向：中间差分传播、跨分支上下文、条件引导恢复、时空差分恢复。有效的负面结论也是阶段成果；不以获得加速为预设。

## 资源与不可变边界

单主要实验进程，进程锁；所有数值库导入前设置线程变量为2，Torch intra/inter-op=2/1。
仅限制本进程 nice=10、CPU affinity 至4个可用CPU，不修改全局配置。每5秒记录 `/proc` CPU、RSS、线程数、available RAM、Swap I/O；每个最小实验单元检查 GPU 竞争。
连续3次主机CPU>92%、RAM available<20%或Swap进出>100页/秒，保存当前单元后停止。线程数包括CUDA后台线程，不等同于活跃计算核数。
模型、已有数据、baseline脚本、Stage 1 core、安装的Diffusers源码在阶段开始/结束做SHA256校验。所有大产物写入挂载 `/data`。不自动commit/push。

## 样本与顺序

机制样本为既有6 COCO + 前6诊断提示词，共12个，保留原seed；诊断覆盖背景、计数、关系、小目标、纹理、文字。
E4仅2 COCO+1诊断，步骤0/9/19，25%与6.25% token。
E5对12样本全部20步、28层流式运算；只保存16维固定随机投影的C特征及输出端稀疏预测，绝不保存全部高维激活。
局部上下文研究选层0/6/13/20/27、步骤0/9/19；昂贵后缀干预只选2提示词、层6/13/20。
E8离线用全部66轨迹；按35 COCO训练/15 COCO测试，诊断与种子敏感性组单独统计。
先低成本结果，再依证据筛选真实上下文与闭环配置。跨prompt拟合必须记录ID与互斥检查；诊断不参与训练。

## 数值与语义

中间差分 `D=H_u-H_c`；输出Guidance `G=epsilon_c-epsilon_u`，符号相反。
U/C批顺序保持原生。输出8通道按 patch-row/patch-col/channel 转为 channel/patch-row/patch-col，再取前4噪声通道。
FP32误差与频谱；64×64 token坐标与16有效输出维。记录绝对RMS、范数与near-zero；Prompt均值后跨prompt汇总，不把token视作独立样本。
原生FP16 CFG=`u+4.5*(c-u)`；研究恢复通常 `c+3.5*G_hat`，单列代数舍入控制。
频率使用cycles/token：低<.125，中[.125,.25)，高>=.25。频率干预的低/高分界为.25，报告时明确此定义。

## E4

P0原位置gather；P1先取完整2×2 patch再用同一Conv投影与位置；P2同一patch改为compact网格native sincos。
记录实际base_size/interpolation_scale与位置差。P3是真实更小完整latent，原始area与Teacher final-clean分解后的noise-variance校正分开。
后者依赖不可用clean信息，标为Oracle；重建到128×128 latent后统一比较，绝不当作相同anchor预测。
区分两种Oracle：对真实反向轨迹的teacher residual做重标定仅是诊断，不能保证iid；另以teacher clean和独立已知Gaussian噪声构造完整/低分辨率输入，低分辨率噪声为factor×area(noise)，显式检查校正前后方差。其预测目标仍属于不同分辨率，只按统一latent尺度对比。
E4单次块计时仅作诊断，不作为部署基准。

## E5 / E6

完整UC、连续稀疏UC和当前单层真实输入的稀疏UC逐层同步推进，计算偏差分解、D与delta-D恢复、频谱与局部/累计误差。
子模块只在线提取标量。后缀实验将恢复U送入剩余完整块，属于Oracle机制分析。
单层上下文固定真实U anchor Q，比较稀疏KV、非anchor C共享、累计asym/matched差分、Oracle差分、Oracle完整KV。
区分raw hidden→LN→KV与normalized projected KV差分恢复，记录不等价量。
若单层有效，测试间隔7/4/1层及E5选定层。同步架构中两个稀疏分支都用完整C参考与同一支撑/操作；恢复出的非anchor实际进入KV。
比较新增上下文后的bias相关，不能沿用E3的相关性。
简单ASC-inspired仅将C的self-attention输出用于U，实际跳过U attention；不更改文本cross-attention。

## E7 / E8

Oracle G anchor先隔离恢复误差：bilinear、局部IDW、不同层C特征joint bilateral、scheduler一致clean latent引导。
轻量probe比较x_t、epsilon_c、C投影特征+t、加稀疏G；分prompt划分，不训练PixArt。不将Oracle anchor结果算作加速。
再替换真实稀疏anchor，评价误差污染。只有有潜力配置进入闭环。
E8比较lag1/2/3/5差分、无scale/独立prompt校准/causal anchor拟合/current-full Oracle scale。
缓存闭环严格使用当前实际轨迹已算出的过去G，不读取Teacher历史。比较cached、extrapolation、late cutoff、conditional-only与Full CFG，间隔2/3/5。
Scheduler反事实逐步重放原生历史，每种候选从step前深复制状态，避免DPM multistep污染。

## 相关工作与复现边界

- [DiTFastAttn](https://arxiv.org/html/2406.08552v2)：ASC共享C self-attention输出给U，原论文还联合WA-RS/AST及逐层逐步搜索。本项目固定调度仅称ASC-inspired；本实验20步，不冒称其50步论文复现。
- [FasterCache](https://arxiv.org/html/2410.19355v2)：视频模型CFG-Cache缓存C/U频率差并按阶段放大。本项目PixArt图像上的G缓存/残差属于相关机制对照，不是完整FasterCache。
- [Adaptive Guidance](https://arxiv.org/abs/2312.12487)：通过CFG策略省略部分条件外网络计算，另有历史仿射估计。固定late cutoff/linear extrapolation不称其搜索策略复现。
- [ElasticDiffusion](https://elasticdiffusion.github.io/)：全局class-direction与局部unconditional分离用于任意尺寸生成。不能据此预设PixArt高频G无关紧要，低分辨率及噪声统计须实测。

## 性能和质量

先生成后单独加载评价器，复用本地VGG与CLIP。SSIM/LPIPS衡量paired差异；CLIP余弦另报模型与尺度，不与论文CLIPScore混同。小样本不报告FID。
计时关闭分析/采集hooks，含分支调度、gather/scatter、恢复和缓存；CUDA同步、warmup、重复，分别报denoiser与完整pipeline。无GPU预约/锁频的探索性限制保留。

## 实际筛选决定

E5发现delta-D没有普遍优于D的空间恢复，因此不展开可选condition-difference stream。
E6每层Matched恢复在两个提示词上的denoiser中位数均值约78ms，超过Full约62ms，因此仅保留两个失败生成例子，不对该配置扩展12个提示词。
闭环主表保留成本较低的C-share、每4层Matched、固定5层ASC-inspired，以及简单时间基线。
`matched_key`是固定代表层0/6/13/20/27，不冒称E5优化结果。另用6个COCO的累计Matched相对D误差沿深度的正增量，选出4/23/24/25/26层，单独运行`matched_sensitive`。该层选择在COCO属于样本内机制研究，诊断prompt未参与选择；不是调优完成的可部署计划。
E7线性无Anchor probe的留出误差接近1；没有扩大为复杂训练网络。补做Oracle clean-guided与真实C-share clean-guided闭环，检验恢复收益能否跨越观测误差。
低成本negative arm不进行50/66图扩展。后续更大评估只有在12样本闭环和实测延迟同时显示价值时才启动。
在获得图像指标之前规定扩展门槛：仅在cache/extrapolation k2/3/5中，6个COCO平均paired LPIPS<=0.15、相同两个性能提示词上的native pipeline加速>=1.15、COCO平均CLIP相对Full下降不超过0.02时，最多选LPIPS最低的两个配置扩展50 COCO。该门槛只是工程筛选，不是保真标准；新增44个prompt独立于6个筛选prompt，须另列留出结果。
补充更便宜的Full C + 单稀疏U C-share/Asym对照，避免把本不需要的稀疏C成本强加给简单共享方法。Matched仍保留额外稀疏C。单U方案做100%支撑与单分支native对照，并独立计时和生成。Full pipeline参考另外核验为完全原生调用，连在线CFG wrapper也不保留；旧wrapper参考计时保存在原始记录中。
首轮评价后，cache/extrapolation未通过预设扩展门槛，该记录原样保留。固定late cutoff（14步后关闭CFG）在6 COCO上LPIPS约0.045、速度约1.12×，因此另外追加50 COCO确认。此为观察pilot后的自适应基线验证，不冒称预先注册；cutoff14没有调优，新44个提示词未用于选择该策略，单列留出结果。
