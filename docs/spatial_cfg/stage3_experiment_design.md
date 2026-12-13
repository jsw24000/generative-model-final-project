# Stage 3 实验设计与预先约定

执行日期：2026-12-13。运行 `stage3_20261213_v1`。保留 E1–E8 源码、报告和产物；不自动提交或推送。

核心问题是冻结 PixArt 后，低空间频率的 G 是否比完整 G 更适合轻量蒸馏。所有结果以实际数据为准。

## 资源与复现

使用原 PixArt 环境及 Stage2 独立评价环境，不下载权重或图像。所有主进程串行，数值库线程2、Torch interop1、4 CPU affinity、nice10、DataLoader workers0。沿用 Stage2 全局实验锁、GPU guard 和5秒资源监控。内存低于20%、CPU高于92%或swap流量持续3窗口异常时停止新单元。
大盘挂载检查通过：`/data` 是 `/dev/nvme0n1` ext4，剩余约6.3TB且可写。只写当前运行目录。

## E9

复用66条 Teacher 轨迹。Guidance 为4×128×128，按2×2 patch整理为16×64×64，仅在64×64空间维做FFT。q=32/16/8分别使用径向严格小于q/128的频率，删除目标Nyquist边界；q=64单独identity，保留二维频谱角落。
低通后在原坐标j×64/q周期采样。Fourier恢复使用归一化频谱补零；bilinear使用相同原点和周期边界，避免半像素偏移。分别报告理想低通误差、实际恢复误差和额外离散化误差。FP32统计；scheduler反事实复制DPM完整历史。
闭环pilot固定6 COCO+6诊断，窗口为0–5、7–12、14–19；另有前14连续、后6Full/C-only和分阶段配置。所有Oracle配置仍执行完整C/U，重新计算当前状态G，不能报告真实加速。
离线phase分组0–5、6–13、14–19用于训练需求统计；和闭环等长窗口明确区分。

## E10

初始30训练/10验证COCO按image_id分组；10旧COCO保留审计，所有旧样本均曾用于Stage1/2研究，不冒称新的最终测试。另固定60个新image_id最终测试，400新训练及45新验证预留扩展。不同caption/seed不得跨组。
只采集6/13/27号零起始Block输出，在GPU池化至32×32，13号另存64×64用于S0公平对照。输入特征与epsilon_c用batch-one Conditional单独前向采集，与部署内核形状一致；标签保持原生batch-two Teacher C−U，并记录二者FP16差异底噪。原始高维特征按prompt存FP16分片，不保存全部28层；按分片串行读入。
64通道、3个残差CNN block、timestep调制。投影前空间池化。对照Full64、LF32、LF16、线性LF32、层6/13/27、x、x+c、hidden、全部输入、Zero Guidance。
先2prompt过拟合，再独立验证。损失为MSE除以训练集每step目标方差；输入通道RMS与目标scale仅用训练集。保存optimizer、scaler、RNG和epoch边界checkpoint。
扩展门槛：验证relative-L2<0.85且cosine>0.5，同时闭环优于C-only；未通过则检查目标/特征/条件/归一化并记录负结果，不盲目扩展。

## E11

E4仅保存全频标量，不能反推低频误差。少量重算6 COCO+2诊断、0/4/9/13步、q32/16：B0删除、B1低分辨率latent、B2 patch projection平均聚合+原位置编码平均/紧凑位置编码。B2分别先聚合projection再加位置，或平均已经加位置的初始h；不重复添加位置。不假定Transformer后可减去位置。
使用与E9相同频率与恢复协议。B2的LF误差<0.5且cosine>0.8才开展B3，否则停止复杂聚合。

## E12

包括Full20、C-only、cutoff14、cache/extrapolate、正确scheduler的Full18/16/12、Full/LF学生及固定阶段学生。先验证集选择模型与调度，再冻结选择到新最终测试。真实推理只执行C和Expert；另做分支计数核查。
LPIPS-VGG/SSIM沿用256px协议，Recap-CLIP使用本地FP32模型。按prompt group bootstrap；CLIP不是计数、OCR或关系判据。人工图像观察单列，不伪造属性满足自动分数。
速度测量计入完整C、必要特征取出与池化、Expert、恢复、scheduler、文本编码与VAE，CUDA同步、warmup、重复与交错Full基线；分析hook/保存关闭。功能必要的feature tap必须保留并计费。

## 相关工作与创新边界

- [Plug-and-Play Diffusion Distillation](https://arxiv.org/abs/2406.01954)：冻结原模型、附加轻量引导模型已存在，不将该框架本身称为创新。
- [FasterCache](https://arxiv.org/abs/2410.19355)：CFG差异及频率/时间复用属于已有研究背景，本项目不完整复现视频方法。
- [ElasticDiffusion](https://elasticdiffusion.github.io/)：低分辨率class direction用于全局结构，不能声称首次发现低分辨率引导。
- [Adaptive Guidance](https://arxiv.org/abs/2312.12487)：按时间省略CFG与历史仿射预测已有先例，cutoff仅竞争基线。
- [DiTFastAttn](https://arxiv.org/abs/2406.08552)：跨分支共享属于Stage2背景，不在本轮扩展复杂稀疏恢复。

本项目可检验的区别是token空间频率敏感性、最低实际表达分辨率、冻结DiT条件特征的可学习性以及真实速度—保真权衡；只有实验支持后才能提出有效方法。

补充检索发现 [Frequency-Decoupled Guidance, arXiv:2506.19713](https://arxiv.org/abs/2506.19713) 也明确研究低频与高频引导的不同作用。该工作改变频段引导强度；本项目考察是否能只预测所需频段并删除U计算。因此不将“低频控制结构、高频控制细节”的概念当作本项目原创发现。

## 观察初始验证后的训练预算补充

初始1200-update结果显示Block27早期cosine约0.55、中期约0.22，且2prompt过拟合明显好于独立验证。为避免把有限训练预算造成的不足误当作不可学习，追加Full64/Block13、LF32/Block13和LF32/Block27各3600总updates的同结构、同数据续训对照。复制至独立`*_long`目录，保留初始checkpoint和图像；恢复原优化器与RNG。该补充是看到开发集结果后的预算验证，不冒称预注册实验。新增验证图用不同variant名，最终60prompt仍未用于任何选择。
