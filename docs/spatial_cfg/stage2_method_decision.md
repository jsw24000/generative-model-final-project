# Stage 2 方法决策

日期：2026-12-12。依据 `stage2_20261212_v1` 的 E4–E8 实测，不预设空间稀疏必须成功。

当前最适合作为课程项目可运行主线的是**时间维度的 CFG 计算分配**。已经验证的保守实现是前14步Full CFG、后6步conditional-only。空间差分传播和上下文恢复暂作为机制研究与负面结果，不作为已解决保真问题的最终算法。

## 四个方向比较

| 方向 | 科学依据与本轮结果 | 真实成本和失败因素 | 与已有工作的关系 | 决定 |
| --- | --- | --- | --- | --- |
| A. Matched Differential Feature Propagation | 浅层D较平滑；第0/27层Matched差分误差约0.108/2.791，Local显著好于Cumulative。共有偏差相关不等于D正确，ΔD没有普遍更易恢复 | Full C + 两个稀疏分支；早期偏差会累积，重建残差仍大于真实差分；本轮不支持差分流持续累加 | 分支差分共享与CFG冗余研究相关，不能仅以matched命名主张创新 | **停止作为当前主方案**；保留浅层/完整后缀敏感性证据 |
| B. Cross-Branch Context Sharing | 单层C-share attention相对误差约0.14，优于纯稀疏约0.46；Oracle完整KV正确性通过 | 多层仍有明显失真。补测不带额外稀疏C的Full C+单U，pipeline约1.346s，6 COCO LPIPS约0.497；每层Matched约78ms比Full约62ms更慢 | 与DiTFastAttn ASC相关，但本轮C-share复用上下文，ASC-inspired复用attention输出；非完整论文复现 | **作为下一阶段机制备选**，优先研究真实可复用KV，而非立即加动态选点 |
| C. Conditional-Guided G Recovery | Oracle Anchor上局部IDW、C特征及clean引导有小幅G误差改善；无Anchor线性probe误差接近1 | 真实Anchor偏差没有消除；同6 COCO中R0/R3闭环LPIPS约0.107/0.140，G重建改善反而未改善图像。R5只在Oracle Anchor训练，分布偏移明确 | 条件特征引导与joint bilateral/轻量蒸馏相关；16维投影线性失败不代表所有C信息不可利用 | **保留廉价ablation**，当前不继续扩大训练网络或增加专家模型 |
| D. Spatiotemporal Residual G / Temporal CFG | Teacher lag1 scaled残差的空间恢复比当前G插值准确，显示历史信息有效；但真实稀疏残差没有兑现该潜力。简单时间策略明显更实用 | 真实Matched残差pipeline约1.352s，6 COCO LPIPS约0.404；k2外推约1.165s、LPIPS0.160。固定late cutoff约1.304s、低失真并得到44额外prompt确认 | 与FasterCache CFG-Cache、Adaptive Guidance及历史仿射近似重叠明显；不能将本轮固定策略当原创SOTA | **主线选择D中的时间分配**；当前不保留高成本、低保真的真实空间残差分支 |

表中pipeline为相同2个提示词的均值；LPIPS为相同6 COCO的均值，两种样本规模明确分开。严格同2提示词的速度—质量配对表见 `results/spatial_cfg/stage2_20261212_v1/speed_quality.csv`。

## 可采用的当前基线

Full CFG原生pipeline约1.4629s；固定late cutoff约1.3040s，即 **1.1219×，约减少10.9%端到端时间**。这是2个提示词、2 warmup+5次重复的探索性测量，GPU未预约/锁频。
不是“减少12.2%用时”：1.1219×是吞吐加速比，耗时减少约10.9%。Transformer分支评估由40降至34（减少15%），pipeline收益包含VAE与文本编码等固定成本。

追加的50 COCO确认中，前6个是pilot，另外44个没有参与策略选择。固定cutoff14事先存在，未搜索cutoff点；选择扩大这个基线发生在观察pilot之后，属于自适应确认，不冒称预先注册发现。

| 评价集 | N | Paired LPIPS | 95% prompt bootstrap CI | Recap-CLIP余弦差，近似值 |
| --- | --- | --- | --- | --- |
| 全部COCO | 50 | 0.04902 | [0.04461, 0.05336] | −0.00109 |
| 新增留出COCO | 44 | 0.04952 | [0.04494, 0.05412] | −0.00116，CI [−0.00254, 0.00018] |

44个留出样本的LPIPS最大值0.09297、90分位0.06922。上述结果只支持此模型/20步/CFG4.5/1024px/空negative prompt设置下的有限变化，不等于像素一致、所有属性正确或普遍质量等价。
没有运行FID；CLIP不是计数/OCR指标。语义对齐均值接近也不能替代逐图检查。

## 下一阶段应做什么

1. **先固定对照与预算。** 保留Full、conditional-only、固定late cutoff、cache/extrapolation k2/3/5以及最便宜的C-share。当前复杂空间方法没有胜过简单时间策略的速度—保真折中。
2. **若课程项目需要一个稳定实现，交付固定late cutoff与可配置时间策略。** 当前代码已经可运行。报告的贡献应是可靠复现、分层机制诊断和真实成本比较，而不是把已有CFG截止思想改名。
3. **若需要原创方法，优先验证更新敏感性驱动的时间预算。** 在本轮每prompt的12个频率/窗口干预中，scheduler更新误差/原更新范数与LPIPS的平均Spearman约0.624（6 COCO），G相对误差约0.598，epsilon相对误差约0.062。差距不构成普遍定律，也尚未产生经过验证的新调度算法。
4. **空间方向先解决可信观测。** Oracle历史残差可恢复不等于真实稀疏Anchor可靠。只有上下文/KV恢复在同一实际延迟下显著优于时间基线，才值得继续Selection或轻量残差训练。

后续方法若利用当前完整G、完整U、Teacher clean latent、Teacher历史或最优系数，必须继续标Oracle；不能据此报加速。

## 本轮形成的新机制认识

- Matched共有误差抵消在浅层成立，累计传播使它在深层相对真实D失效；Local与Cumulative的差距比单独bias cosine更有解释力。
- 对局部attention补齐上下文有效，但并不自动让多层传播或最终G准确；完整C提供便宜信息仍需要正确的传播架构。
- ΔD没有显示普遍更强空间可压缩性；不支持未经验证的差分增量累加。
- 降低G的重建误差可以同时增大最终图像变化，R0/R3闭环是具体反例；频率能量、更新敏感性和闭环行为必须分开。
- 时间历史有价值，但当前真实稀疏残差的偏差与额外分支成本压过收益。保守时间截止是本轮更可靠的工程结果。

这些是本仓库设置下的实验发现，不是首次发现CFG冗余、注意力共享或历史差分缓存的声明。

## 产物

完整依据见 [综合报告](stage2_experiment_report.md)、[实验设计](stage2_experiment_design.md)、[复现命令](../../experiments/spatial_cfg/stage2/README.md)。
原始结果与图表位于 `/data/generative-model-final-project/outputs/spatial_cfg/stage2_20261212_v1/`；小型表格及审计位于仓库 `results/spatial_cfg/stage2_20261212_v1/`。
