# PixArt-Σ Spatial CFG：E1–E3 综合实验报告

实验日期：2026-12-10。正式运行：`exploratory_20261210_v1`；正确性运行：`smoke_20261210_v1`。

## 主要发现

本轮完成了实际采集、Oracle 闭环干预、误差预测、真实 token 稀疏 forward、闭环生成及独立性能测量。
**Guidance 存在可利用的信息和部分空间冗余，但“直接丢弃进入全部 Transformer blocks 的大部分空间 token”未形成保真的加速方法。**

关键区别是：空间采样误差、稀疏网络上下文偏差、以及最终图像变化并不等价。
匹配支撑确实抵消了两个分支的大量共有偏差，却仍可能留下比真实 G 更大的残差。
因此后续优先级应是保持稀疏预测的上下文保真，再研究 Selection；不能只凭偏差 cosine 或较少 token 就判断成功。

## 设置、实现与样本

沿用官方 `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`，revision `e102b3591cc82e97071b8b4cb90d834d0c487207`。
Python 3.10.20、PyTorch 2.8.0+cu128、Diffusers 0.33.1，RTX PRO 6000 Blackwell。
FP16、1024×1024、20步 DPM-Solver++、CFG=4.5、空 negative prompt、batch=1、关闭 resolution binning。
没有量化、CPU offload、编译、PixArt 训练或环境版本修改。

正式样本为50个确定性抽样的 COCO 2014 validation 提示词、10个人工诊断提示词和6条额外种子轨迹，合计66条轨迹、60个不同提示词。
COCO 保留原始 image ID、caption ID 和 seed；选择随机种子为20261210。
额外种子针对背景、计数和文字三个诊断提示词。三个组分别汇总，不把重复种子算作独立提示词。
E1/E2/E3同状态比较共用全部66条 baseline 轨迹。
真实E3闭环使用6 COCO+6诊断提示词，性能测量使用其中1 COCO+1诊断提示词。

审计确认 batch 顺序为 U、C；原始 Transformer 输出8通道，但 Scheduler只使用前4通道。
latent为4×128×128，2×2 patch组织为64×64=4096 token，每 token有效16维。
完整源码审计、公式、索引与误差定义见[实现与设计说明](experiment_design.md)。

## 正确性与数值边界

5项单元测试覆盖patch往返、真实坐标恢复、100%恢复、输出投影通道顺序、零范数与FP32指标。
3个smoke样本中，采集模块与原始管线的最终latent最大差异均为0；100% anchor identity闭环差异也均为0。
真实稀疏适配在100%支撑下与原始Transformer的全部8通道输出完全一致；正式输入的第0/9/19步也复核为0。
全部28层实际收到2304、1024、256 token；不是输出端mask。

原始FP16计算顺序为 `u+4.5*(c-u)`，干预使用FP32 `c+3.5*G_hat`再转FP16。
同一数学表达式的不同浮点计算顺序存在数值底噪：不压缩、只改变表达式的控制，在6个COCO上的平均LPIPS为0.0145。
完整分支batch=1与batch=2的8通道原始输出，在检查输入上最大绝对差0.00390625、相对L2为0.000744。
真实Matched调度但保留100% token的控制，在性能用的COCO/诊断样本上LPIPS分别为0.00545/0.00219。
这些底噪不能忽略，但明显小于下述真实稀疏方案的大幅变化。

独立审计逐条验证66条轨迹：`G=c.float()-u.float()`及原生Scheduler CFG输入均最大误差0；
验证698张1024×1024 PNG、所有E3有效数值和预测器训练测试ID互斥。
原始 `scripts/infer.py`、`scripts/project_paths.py`、`requirements.txt` SHA256保持不变；
安装的Pipeline、Transformer与PatchEmbed源码与采集前副本一致。

## E1：空间可压缩性

以下为50个COCO提示词、20步的token-level均值。A为area下采样后双线性恢复；B为真实网格点取值后坐标感知双线性恢复。

| 保留比例 | A：相对L2 | B：相对L2 | B：cosine | B引起的有效噪声相对误差 |
| --- | ---: | ---: | ---: | ---: |
| 100% | 0 | 0 | 1 | 0 |
| 56.25% | 0.597 | 0.554 | 0.815 | 2.92% |
| 25% | 0.656 | 0.727 | 0.653 | 3.83% |
| 6.25% | 0.772 | 0.885 | 0.463 | 4.61% |

G并不接近可无损低频场：token二维频谱平均约39.6%能量位于低频(<0.125 cycles/token，包含DC)、16.4%位于中频、44.0%位于高频(≥0.25)，DC约6.0%。
latent-level分析也已保存，不能把其采样位置直接当作DiT patch anchor。
A和B不是同一操作；例如56.25%时，A并没有比B得到更低误差，不能把某种下采样操作视作恢复最优上界。

### 时间与实际图像变化并非同一个排序

25%采样的早/中/晚期G相对误差分别为0.516/0.712/0.989；对应有效噪声相对误差为0.71%/3.75%/7.57%。
但真实闭环的paired结果如下。SSIM越高、LPIPS越低表示越接近原始生成，不表示绝对质量越好。
指标均在RGB图像经Lanczos缩至256×256后计算；LPIPS使用已有本地VGG权重。

| Oracle闭环干预 | COCO n | 平均SSIM | 平均LPIPS |
| --- | ---: | ---: | ---: |
| 56.25%，全程 | 50 | 0.925 | 0.083 |
| 25%，全程 | 50 | 0.871 | 0.134 |
| 6.25%，全程 | 50 | 0.785 | 0.223 |
| 25%，早期0–6 | 50 | 0.936 | 0.063 |
| 25%，中期7–13 | 50 | 0.910 | 0.095 |
| 25%，后期14–19 | 50 | 0.973 | 0.033 |
| conditional-only | 50 | 0.447 | 0.540 |

原窗口为7/7/6步，因此补做相同12个代表样本的6/6/6步控制。6个COCO上的早/中/晚LPIPS为0.0551/0.0615/0.0309；6个诊断样本为0.0298/0.0573/0.0196。
晚期平均变化较小的现象仍在，但它逐样本只在3/6 COCO、2/6诊断样本上胜过早期；对中期均为6/6。
因此不能普遍宣布晚期最适合压缩。
Scheduler的更新权重、结构形成阶段和后续纠错机会可能参与这一现象；本轮没有单独验证这些解释的因果贡献。

同一variant内部跨50个COCO提示词，25%全程的G相对误差与LPIPS的Spearman仅0.250，有效噪声误差与LPIPS为0.549。
后期variant对应值为−0.068与0.505。**直接用G相对误差预测图像变化不充分；有效预测尺度更有用，但仍不能替代闭环验证。**

额外种子也显示异质性：25%全程在背景提示词的3个seed上LPIPS范围0.054–0.075，计数提示词0.044–0.105，文字提示词0.083–0.243。
不能把少量背景例子的稳定性推广到文字或所有场景。

## E2：哪些位置难恢复、如何预测

G magnitude与绝对恢复误差的COCO平均Spearman为0.644，但与按magnitude归一化误差的相关为−0.356。
在排除已观测anchor后，约6.1%的高magnitude位置同时属于低绝对误差四分位。
二者相关但不相同；这不证明这些位置属于语义背景，也不支持“前景都重要、背景都冗余”的固定假设。

下表在相同的15个留出COCO提示词上比较。排序域统一排除初始1024个anchor和205个validation位置，Top-K为剩余位置的10%。

| 当前信号 | Spearman | Top-10% recall | 可获得信息与额外预算 |
| --- | ---: | ---: | --- |
| Conditional epsilon梯度 | 0.077 | 0.127 | 只需完整C，预测能力弱 |
| Conditional clean-latent局部方差 | 0.540 | 0.333 | 完整C与当前x_t |
| 稀疏插值方法分歧 | 0.560 | 0.438 | 初始anchor真实观测；本轮Teacher模拟 |
| Validation error邻域传播 | 0.477 | 0.349 | 额外205个真实G观测；本轮Teacher模拟 |
| 轻量Ridge留出预测 | 0.649 | 0.487 | 含条件特征、插值分歧及额外validation观测 |

Ridge只在35个COCO提示词上拟合log1p特征标准化与回归，其余15个COCO和全部诊断提示词测试，没有相邻token随机切分，也没有PixArt权重训练。
Ridge与validation信号使用额外观测预算，不能当作无成本条件特征预测器。
简单插值分歧已有较强排序信息，下一步没有证据表明必须先引入SAM/DINO等大型专家。

### 历史有效期与刷新

在相同的第5–19步域上，历史误差图的lag=1/2/3/5平均Spearman为0.774/0.660/0.577/0.446，Top-10% recall为0.608/0.473/0.398/0.301。
短期历史明显有效，5步之后仍有信息但退化显著；该结论目前只在完整Teacher轨迹上成立。
周期刷新只在非刷新步评价预测，未把当前刷新步骤的已知真值计为免费预测。

25%稀疏密度下，精确计入20步边界，刷新间隔2/3/5/10的Asymmetric理论token单位成本相对完整双分支为0.8125/0.75625/0.7000/0.6625；
Matched为0.8750/0.8375/0.8000/0.7750。这是线性token单位模型，不是FLOPs或实测加速比。
`e2_complete.json`中的1/k表达式为渐近摊销值；精确20步值另存 `refresh_cost_exact20.csv`。

### 稀疏验证与补充采样

这部分在2个COCO和10个诊断提示词、各4个时间步上进行，不能推广为50个COCO的正式图像结论。
所有策略同为1434个观测，使用相同的真实坐标IDW恢复。

| 策略 | 2 COCO平均相对L2 | 10诊断平均相对L2 |
| --- | ---: | ---: |
| 准均匀、精确预算 | 0.649 | 0.633 |
| 随机补充 | 0.653 | 0.637 |
| Validation引导补充 | 0.544 | 0.573 |
| 当前真误差Oracle补充 | 0.486 | 0.494 |

这是有价值的Selection潜力证据，但真实稀疏网络改变anchor集合后会改变预测，不能把此Teacher取样结果当作已实现的自适应稀疏算法。

## E3：Matched-Support 与真实稀疏计算

适配器保留原始PatchEmbed、绝对位置编码与全部28个原始blocks，在进入blocks前gather，并正确处理输出投影的patch/channel顺序。
本checkpoint的blocks没有额外二维卷积或空间KV压缩模块，不存在静默关闭模块的问题。

以下为全部50个COCO、20步同状态比较。

| 保留比例 | Oracle G相对L2 | Asym1 | Asym2 | Matched | Matched G cosine | bias cosine | `||b_c-b_u||/||b_u||` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 56.25% | 0.554 | 111.862 | 6.442 | 2.048 | 0.213 | 0.821 | 0.493 |
| 25% | 0.727 | 142.803 | 14.326 | 3.026 | 0.007 | 0.969 | 0.240 |
| 6.25% | 0.885 | 157.565 | 24.993 | 2.285 | 0.002 | 0.996 | 0.088 |

Asym1直接混合完整C的高频内容与恢复U，误差非常大；应至少与Asym2比较，不能只选择较弱对照。
Matched在每个COCO提示词的时间均值上均优于同密度Asym2。
25%时两者相对L2差为−11.30，按提示词配对bootstrap的95%区间为[−12.02,−10.64]。
这支持共有偏差的抵消，但相对于很小的真实G，剩余偏差仍然过大，平均方向几乎正交。
恢复后的采样误差与计算偏差分解残差仅约1e−8，未把二者混为同一来源。
另外，真实稀疏误差并不随token数严格单调，说明上下文改变不能简单视作更低分辨率采样。

### 闭环保真与真实成本

真实闭环不计算完整U。Asym使用完整C+稀疏U，Matched使用完整C+batch执行的稀疏U/C。
COCO图像列为相同6个COCO提示词；性能列为固定2个提示词，各配置2次warmup、5次完整调用的中位数再取均值。

| 方法 | token比例 | Pipeline秒 | 实测加速比 | COCO paired LPIPS |
| --- | ---: | ---: | ---: | ---: |
| Full CFG | 100% | 1.478 | 1.000× | 0（定义上的自身对照） |
| Asym2 | 56.25% | 1.232 | 1.200× | 0.708 |
| Asym2 | 25% | 1.221 | 1.210× | 0.755 |
| Asym2 | 6.25% | 1.219 | 1.212× | 0.864 |
| Matched | 56.25% | 1.480 | 0.999× | 0.496 |
| Matched | 25% | 1.218 | 1.213× | 0.647 |
| Matched | 6.25% | 1.210 | 1.221× | 0.660 |

Matched25%的denoiser约50.39ms，Full约63.87ms；单独分支与恢复开销在performance.json逐配置保存。
所有配置pipeline峰值已分配显存约14.46GiB，没有获得明显的整管线显存下降。
56.25% Matched几乎没有速度收益，额外稀疏条件分支及调度成本抵消收益。
低密度虽然实测快约20%，但图像显著改变，不能称作保真加速成功。

实际近延迟比较也有数据：在**相同两个性能提示词**上，Matched25%为1.218s、LPIPS=0.605；Asym2 6.25%为1.219s、LPIPS=0.923。
Matched改善了同成本下的相对保真，但距离Full仍很大。这与“相同token比例就公平”不同。
额外Asym2边长40/24的延迟候选也已测量，完整速度—保真图使用相同两个提示词作横纵轴统计。

注意力均采用相同AttnProcessor2_0与PyTorch自动SDPA策略，未为某个方法单独启用额外后端。
实际kernel可随形状调度。计时阶段没有分析hooks、tensor保存、绘图或LPIPS计算；PNG编码不计入pipeline时间。
监测时未发现其他计算进程，但没有GPU预约或锁频，样本仅2个，因此这些是探索性实测，不是严格部署基准。

## 成功、失败与解释边界

背景诊断`diagnostic_00`的Oracle25%例子保留了橙色天空、青色海面和帆船主体，细节发生变化；真实Matched25%出现明显色彩和结构异常。
几何诊断`diagnostic_02`的baseline大体保留左侧蓝色块体、右侧红球及白色背景，Matched25%却破坏了形状和背景。
计数诊断`diagnostic_01`的baseline本身就没有满足“3苹果2梨”；不能因为某个稀疏图生成了更多水果，就用paired相似度判断其绝对计数质量。
COCO 2014 val `image_id=415872`、seed=21499、提示词为充气相扑服男子与单板，Oracle25%全程也有LPIPS=0.306、SSIM=0.614的明显变化，是“25%总能保持原样”的反例。

本轮没有可用的已安装CLIP评估器，因此没有CLIP分数，也没有绝对文本一致性或FID结论。
没有下载新的语义专家；LPIPS复用现有VGG。256指标对精细文字可能不敏感，必须结合原始1024图像。
E2与补充采样依赖Teacher轨迹/观测，尚未在真实稀疏闭环上实现动态Selection或多轮anchor增补。
E3真实闭环只有12个提示词，多种子扩展主要覆盖E1图像和E3同状态统计，不能据此断言E3闭环跨seed普遍稳定。

## 研究决策与下一步

1. **不建议把“进入所有层前丢弃大部分token+双线性恢复”直接作为最终方法。** 当前限制主要来自上下文偏差，而非单纯空间恢复。
2. **优先检验保留全局上下文的真实稀疏机制。** 可研究完整/刷新K-V上下文下的稀疏query、部分层稀疏或条件特征辅助的无条件残差近似；这些尚需独立验证，不能假定有效。
3. **Selection优先使用短历史误差和当前插值分歧。** clean-latent结构可作为补充；先测特征提取、刷新与选点总开销，再决定是否值得轻量预测器。当前证据不要求先加入大型分割专家。
4. **时间分配应由闭环结果与Scheduler敏感性共同决定。** 晚期虽然G更难恢复，图像均值变化却更小；均衡6步结果仍有逐样本异质性。不能只按G相对误差分配计算。
5. **Recovery可尝试条件特征引导，但必须先让anchor预测可信。** Teacher上的validation补采有收益，不足以保证上下文已经改变的稀疏模型也有相同收益。

各问题后续验证入口保留在[research_questions.md](research_questions.md)。

## 复现、图表与产物索引

运行命令见[实验README](../../experiments/spatial_cfg/README.md)。原始运行配置和全部prompt/seed在
`/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/config.json`。

主要文件位于该目录：

- `samples/<id>/trajectory.pt`：66条真实轨迹；各PNG为原始生成与干预图像。
- `e1_offline.csv`、`frequency.csv`、`magnitude_reconstructability.csv`：空间与频谱统计。
- `e2_scores.csv`、`e2_adaptive.csv`、`e2_predictor.json`：排序、同预算研究及按prompt分离的预测器。
- `e3_same_state.json`、`performance.json`：真实稀疏偏差及独立延迟原始记录。
- `paired_metrics.csv`、`phase_control_metrics.csv`、`offline_paired_correlations.csv`：图像变化和关联。
- `paired_prompt_effects.json`、`independent_audit.json`、各阶段完成标记及`logs/`：不确定性、独立审计与日志。
- `figures/`：PNG与PDF；`e3_speed_similarity_v2`使用全域与放大图改善标签重叠，原图保留。

小型汇总在仓库 `results/spatial_cfg/exploratory_20261210_v1/`。

可直接查看：[E1误差热力图](/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/figures/e1_error_heatmap.png)、
[E2预测与历史](/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/figures/e2_predictors_and_history.png)、
[E3误差与偏差相关性](/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/figures/e3_errors_and_bias_correlation.png)、
[速度与paired保真](/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/figures/e3_speed_similarity_v2.png)、
[均衡时间窗](/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/figures/equal_six_step_windows.png)、
[真实稀疏几何失败案例](/data/generative-model-final-project/outputs/spatial_cfg/exploratory_20261210_v1/figures/e3_generation_diagnostic_02.png)。

本轮没有自动commit或push。原始实验数据及负面结果均保留。
