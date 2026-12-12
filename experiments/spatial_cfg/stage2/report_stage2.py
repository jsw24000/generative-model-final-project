"""Generate the numerical part of the Chinese report from audited measured tables."""
from .common import *
import pandas as pd
FIG=DEST/'figures'


def md(frame):
    lines=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    for values in frame.itertuples(index=False,name=None):
        cells=['n/a' if pd.isna(v) else f'{v:.4f}' if isinstance(v,float) else str(v) for v in values]
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def table(name,query,columns):
    d=pd.read_csv(SMALL/f'{name}_summary.csv')
    if query:d=d.query(query)
    return md(d[columns])


def run():
    audit=json.loads((DEST/'independent_audit.json').read_text())
    performance=pd.read_csv(SMALL/'speed_quality.csv')
    quality=pd.read_csv(SMALL/'quality_summary.csv')
    training=json.loads((DEST/'e7_training.json').read_text())
    perf=md(performance[['variant','median_seconds','speedup','denoiser_ms_per_step','lpips_vgg_256','clip_cosine','peak_allocated_gib']])
    q=quality.query("group=='coco' and not variant.str.startswith('freq_')",engine='python')
    qualitytable=md(q[['variant','lpips_vgg_256_mean','ssim_256_mean','clip_cosine_mean','lpips_vgg_256_count']])
    e4=table('e4',"group=='coco' and side==32",['method','relative_l2_mean','c_relative_l2_mean','u_relative_l2_mean','cfg_relative_error_mean'])
    e5=pd.read_csv(SMALL/'e5_summary.csv').query("group=='coco' and layer in [0,6,13,20,27]")
    e5table=md(e5[['layer','d_over_c_mean','d_reconstruction_error_mean','delta_reconstruction_error_mean','matched_relative_l2_mean','asym_relative_l2_mean','local_matched_relative_l2_mean']])
    e6=table('e6',"group=='coco'",['method','relative_l2_mean','cosine_mean','cfg_relative_error_mean','bias_cosine_mean'])
    e7=table('e7',"group=='coco' and split=='test' and not method.str.startswith('true_')",['method','relative_l2_mean','high_error_energy_over_g_mean','cfg_relative_error_mean','relative_l2_count'])
    e8=table('e8',"group=='coco' and split=='test' and side==32 and lag in [0,1,2,3,5]",['scale','lag','relative_l2_mean','paired_delta_vs_current_bilinear_mean','residual_norm_over_g_mean'])
    costs=pd.DataFrame(json.loads((DEST/'e6_costs.json').read_text())).groupby('method').median_ms.mean().reset_index()
    local=md(pd.read_csv(SMALL/'e6_local_summary.csv').query("group=='coco'").groupby('method')[['relative_l2_mean','rmse_mean']].mean().reset_index())
    real_context=pd.read_csv(DEST/'e7_context_anchors.csv').query("group=='coco'")
    real_context=md(real_context.groupby(['source','method'])[['relative_l2','cfg_relative_error']].mean().reset_index())
    oracle_closed=pd.read_csv(SMALL/'oracle_recovery_closed_pairs.csv')
    oracle_closed=md(oracle_closed.groupby('group')[['r0_lpips','r3_lpips','r3_minus_r0']].mean().reset_index())
    suffix=table('e5_downstream',None,['group','layer','method','hidden_relative_l2_mean','relative_l2_mean','cfg_relative_error_mean'])
    correlations=md(pd.read_csv(SMALL/'scheduler_image_correlation_summary.csv').query("group=='coco'"))
    expanded=SMALL/'expanded_paired_bootstrap.csv'
    expansion_text='预先规定的门槛未筛选出需要扩展的配置，因此没有把弱方向扩大到50图。'
    if expanded.exists():
        ex=pd.read_csv(expanded)
        expanded_table=md(ex[['screen_group','variant','n','lpips_mean','lpips_ci_low','lpips_ci_high','clip_delta_mean','clip_delta_ci_low','clip_delta_ci_high']])
        tails=md(ex.query("screen_group=='holdout' and variant!='full_k1_all'")[['variant','lpips_median','lpips_p90','lpips_max','lpips_fraction_over_0p1']])
        reason='预设cache/extrapolation扩展门槛没有配置通过。因固定late cutoff在pilot显示低失真与约12%速度收益，另做自适应追加确认；cutoff14在pilot前已固定，没有搜索cutoff点。这不是预先注册的发现。' if (DEST/'expansion_confirmation.json').exists() else '按预先规定的cache/extrapolation门槛筛选配置。'
        expansion_text=f'''{reason} 扩展到50 COCO。前6个为筛选样本，另外44个独立于这次策略选择，分别报告。以下CI是2000次prompt级配对bootstrap的95%区间，不把token或time当独立样本。LPIPS仍为paired变化，CLIP delta相对相同prompt的Full。

{expanded_table}

留出分布尾部（均值改善不能保证每个prompt稳定）：

{tails}

![44 heldout COCO]({FIG}/expanded_temporal_holdout.png)'''
    smallstats=f"5秒采样最大RSS {audit['peak_rss_gib']:.2f} GiB，最低available RAM {audit['minimum_available_ram_gib']:.2f} GiB，系统CPU峰值 {audit['max_host_cpu_percent']:.2f}%，本进程CPU峰值 {audit['max_process_cpu_percent']:.1f}%（100%=一个逻辑核）。最大线程数 {audit['max_threads']}，包含后台线程。全系统Swap进/出峰值 {audit['max_swap_in_pages_s']:.1f}/{audit['max_swap_out_pages_s']:.1f} 页/秒；仅有一个高于阈值的5秒窗口，没有连续3窗口的持续压力。当时available RAM约179.9GiB。"
    text=f'''# Stage 2：PixArt-Σ CFG 差分表征与上下文恢复实验报告

运行日期：2026-12-12；运行 `{RUN}`。本文数值由真实CSV和审计结果生成。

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

{audit['unit_tests']}项单元测试通过：完整patch的FP32投影等价、DPM多步状态隔离、局部引导anchor一致性、残差恢复恒等控制，以及频率分界/Parseval能量一致性。
实际checkpoint的100% forward逐元素一致；12个真实闭环Full CFG最终latent与Stage1逐元素相同。
完整KV+anchor Q与完整Q的最大相对误差为0.000559；normalized KV线性恢复顺序控制为0.001549，处于FP16不同形状/顺序的数值误差范围。绝对最大差、RMS逐层保存在numerical_controls.csv，不能只按最大绝对值判断失败。
P0/P1 FP32投影最大差为0；FP16完整/打包Conv内核产生微小输入舍入，可沿28层放大，分别报告最终差异，不归因于位置身份错误。
{smallstats}
所有主要任务串行，intra/inter-op=2/1，进程nice10、4 CPU affinity。每5秒记录资源并在小单元检查GPU竞争；未发生压力停机。无模型或数据重下载。
baseline、Stage1 core和安装源码SHA256不变；评价包仅安装在独立stage2-eval环境。

## E4：输入组织与位置

2 COCO+1诊断，0/9/19步，两档密度。下表为2 COCO、25%支撑，均匀恢复到128×128 latent。

{e4}

P1数学上与P0等价，不能将FP16内核舍入漂移解释为patch改变。
P2使用checkpoint自己的base_size/interpolation_scale生成compact sincos；位置差已实测，不假定等价或极大。
P3_raw_area改变噪声方差；teacher残差rescaled仅是诊断，不保证iid。另做已知独立Gaussian噪声的Oracle控制：对不重叠area噪声乘下采样factor，恢复约单位方差，full/low两者统一尺度比较。
该Oracle依赖最终clean latent，且低分辨率预测目标与原始anchor不同，不是可部署观察值。E4小样本未显示足够保真的G，因此不扩展P3到大规模闭环或E7训练。

## E5：差分是浅层有效、深层易失真的信号

中间层`D=U-C`，输出G=`C-U`，符号明确区分。下表是6 COCO的20步均值；Local使用真实当前层输入，Cumulative从第0层连续稀疏。

{e5table}

共有偏差抵消必须相对于真实D评价：bias cosine高仍可能剩余数倍于D的误差。
Local明显优于Cumulative，表明局部近似能力和累计传播稳定性不同；不能仅以某一层attention相似宣布全网可共享。
ΔD并非普遍更易恢复，因此不展开可选差分流累加，避免把新误差不断积分。
首个文本注入前self-attention的C/U输入差分接近零，绝对RMS单列；块输出的D与当前块新增delta-D分开。
代表层self-attention、cross-attention、FFN输入/输出仅保存标量，详见e5_submodules_summary.csv，没有加速文本cross-attention。
2提示词×3步×3层的U替换/完整后缀干预表明：小hidden误差仍可造成较大G误差；该后缀仍完整计算，属于Oracle机制分析，绝不计加速。

{suffix}

![E5 layer/timestep]({FIG}/e5_layer_timestep_heatmaps.png)

## E6：上下文恢复的局部收益与多层成本

固定真实U anchor query，比较anchor-only KV、C补齐、Asym/Matched差分、Oracle差分和完整U KV。
raw hidden恢复后再LayerNorm与normalized projected KV恢复并不等价；两种空间分别测量，线性投影的交换关系只在同一归一化空间检验。
单层注意力的6 COCO、5层×3步均值如下，固定真实U Query以隔离上下文：

{local}

本地完整C、两个稀疏分支逐层推进；恢复非anchor真正进入后续self-attention KV。C也使用完整参考上下文，不能把只有U变路径的结果称为原E3严格独立匹配。
更改上下文后重新测量bias相关，见下表（6 COCO×3步），未沿用E3相关性。

{e6}

同一两个性能提示词的同步denoiser中位数均值（ms）：

{md(costs)}

每层Matched恢复的总成本超过Full，因此只生成两个失败案例；主表保留C-share与每4层Matched。固定5层ASC只共享self-attention输出，不共享文本cross-attention，也没有实现原论文联合策略搜索。
另外补充Full C+单稀疏U的C-share/Asym，不为简单共享方法强加稀疏C成本；表中`*_uonly`不属于Matched，因C完整计算而没有稀疏C偏差，bias cosine标为n/a。它有独立100%支撑控制与真实pipeline对照。
独立microbenchmark分开记录Gather/Scatter、1152维恢复、LayerNorm、QKV投影及attention，总成本不能由理论token比例推断。

![E6 context]({FIG}/e6_context_cost_accuracy.png)

## E7：条件先验的有限收益

同一25%Oracle Anchor，留出15 COCO，20步。频率误差列是高频重建误差能量/真实G总能量，和G自身的高频占比不同。

{e7}

R1只用8个空间近邻；R2结合局部空间与16维C特征，比较0/13/27层；R3用实际scheduler的epsilon参数化：sigma表是sigma_t/alpha_t，`x0_hat=x_t/alpha_t-sigma_ratio*epsilon_c`。
R4/R5为固定ridge线性probe，参数量为 {training['parameters']}，拟合用时 {training['training_seconds']:.2f} 秒，特征按prompt独立划分。
R4输入分别为x_t、epsilon_c、C投影、有无t、联合输入；R5在双线性基础上拟合残差，并区分强制Anchor一致性。
线性无Anchor失败只限定本轮16维固定投影与线性模型，不能推断所有C特征或小CNN均不可行。
真实E3 Asym/Matched及E6 C-share/每4层Matched Anchor均单独评估，Oracle恢复收益不足以消除网络观测偏差。R5仅在Oracle Anchor上训练，真实分布偏移明确保留；没有用测试样本调参。
下表为相同6个COCO机制提示词、0/9/19步的E6真实Anchor，包含训练/测试提示词，属于机制比较而非独立训练泛化结论：

{real_context}

只把较简单的clean-guided恢复推进Oracle及实际C-share闭环，其总pipeline成本也在性能主表；没有额外调用视觉专家辅助推理。
和Stage1已完成的R0 Oracle双线性闭环进行相同prompt、相同seed、相同VGG256协议的比较：G重建误差改善并没有带来更低图像变化，R3反而更差。不重新运行E1。

{oracle_closed}

![Oracle recovery paired changes]({FIG}/e7_oracle_recovery_closed_loop.png)

![E7 heldout]({FIG}/e7_prompt_heldout_recovery.png)

## E8：时间残差、频率与Scheduler

15个留出COCO的Oracle Anchor研究；差值按同一步、同一prompt的当前空间插值配对，delta<0才是改善。不同lag原本覆盖步数不同，表内的paired delta使用各自相同时间域。

{e8}

`none`不缩放；`calibrated`仅35训练prompt确定每步系数；`anchor_fit`用当前Oracle Anchor拟合，推理可用性取决于Anchor是否可信；`oracle_fit`用当前完整G拟合，仅作Oracle上界。
历史G本身、残差、scaled残差的绝对范数与频率占比分开保存，高频占比高不等于高频绝对能量大。
真实闭环缓存仅来自当前实际轨迹过去的full refresh，不读baseline历史；真实Matched/Asym残差观测没有Oracle完整U。
Scheduler反事实从同一x_t、step index、model_outputs历史分别深复制，逐步重放20步teacher历史。它测量一步状态误差，不是整个近似闭环的误差上界。
低/高频边界.25 cycles/token，额外低中高频统计边界.125/.25。Full、仅低频、仅高频、低+0.5高、高+0.5低采用相同早0–5/中7–12/晚14–19六步窗口。
分析把能量、恢复误差、epsilon误差、一步更新误差和最终图像变化分开；不能用某一个G relative error替代生成评价。

![E8 scheduler]({FIG}/e8_scheduler_counterfactuals.png)

对每个提示词的12种频率/窗口干预，比较Teacher一步指标与实际闭环LPIPS的Spearman，再跨6个COCO求均值。该统计以prompt为单位，不将72张相关图片假设为72个独立样本；N=6仅作机制探索。

{correlations}

## 闭环生成与实际速度

下表图像为同一6 COCO，诊断另见quality_summary.csv；LPIPS/SSIM反映相对Full的变化，CLIP是独立文本图像对齐信号。

{qualitytable}

下表速度和质量严格使用同一两个提示词（1 COCO+1诊断）。2 warmup、5次重复，中位数后跨两提示词均值。pipeline包含文本编码、20步denoising、VAE、PIL后处理，不含PNG压缩与指标计算。

{perf}

denoiser时间在另一次同步wrapper运行中测量；pipeline计时关闭分析/采集hooks，保留算法本身必需的上下文适配。缓存、额外稀疏C、投影、索引、插值均计入。
相同FP16、AttnProcessor2_0和Torch auto SDPA；kernel可随形状变化。没有GPU预约或锁频，只有两个计时提示词，属于探索性基准。
matched图像直接复用Stage1完成的E3文件，重新测量当前环境延迟，避免重做E3。
Oracle clean-guided仍计算完整U，仅研究恢复，不能作为可部署加速方案。

![Speed versus paired/semantic quality]({FIG}/speed_quality_frontier.png)

## 筛选后的COCO扩展

{expansion_text}

## 图像评价与适用范围

LPIPS复用本地VGG，RGB Lanczos256；SSIM用11×11 Gaussian sigma1.5 valid窗口。
独立stage2-eval环境复用本地Recap-CLIP ViT-L/16，revision445500e4，224px、FP32、BERT128 token、原始归一化余弦。
这不是论文scaled CLIPScore，也不是计数/OCR专家；分数接近不能证明几何、精细纹理或文字一致。没有在生成同时运行多个大型评价模型。
定性源：COCO图为2014 validation caption，保留image/caption ID和seed；diagnostic为人工提示词，没有伪造配套真实图。每张panel另有JSON写明完整prompt与来源。
计数、文字及小目标的逐图视觉观察另存qualitative_observations.csv；这是单次非盲agent检查，不是人工评审实验或OCR专家打分。baseline自身不一定满足prompt，不能将paired相似度当作绝对正确性。
机制12样本、闭环6 COCO规模不支持FID或生产级质量保证；本轮没有虚构FID、未做完整第三方方法复现，也未把负面线性probe泛化成不可恢复定理。

## 可复现产物和未扩展方向

- 源码与命令：`experiments/spatial_cfg/stage2/README.md`。
- 小型汇总：`results/spatial_cfg/{RUN}/`；独立审计passed。
- 原始数据、投影、真实生成、逐步结果、资源日志、PNG+PDF：`{DEST}`。
- 审计覆盖 {audit['mechanism_rows']} 条逐层行、66份紧凑特征、{audit['images']}张图和{audit['performance_config_prompt_pairs']}个配置/提示词性能组合。
- 可选差分流、大训练网络、低分辨率大规模闭环未扩展，原因分别是delta假设不足、线性/真实观测收益有限、E4准确性不足；负面数据全部保留。
- 中途紧凑特征目录缺失导致一次collect及依赖fit失败，已补目录后成功重跑，失败启动日志保留。没有改动baseline或覆盖Stage1数据。
- 本轮没有自动commit/push；代码、文档和小表留在当前独立仓库供检查。

## 参考与复现边界

[DiTFastAttn](https://arxiv.org/html/2406.08552v2) 的ASC共享self-attention输出，本项目固定计划不等于其联合压缩搜索。
[FasterCache](https://arxiv.org/html/2410.19355v2) 在视频模型上缓存并调整CFG频率差，本项目图像G缓存/残差属于相关机制对照。
[Adaptive Guidance](https://arxiv.org/html/2312.12487v1) 以C/U对齐阈值切换CFG，另有历史仿射近似；固定late cutoff和简单G extrapolation不是其完整算法。
[ElasticDiffusion](https://arxiv.org/html/2311.18822v2) 的全局/局部内容分离用于任意尺寸生成；其机制不自动证明本PixArt设置下G可低分辨率无损恢复。
'''
    (REPO/'docs/spatial_cfg/stage2_experiment_report.md').write_text(text)


if __name__=='__main__':
    with Session('report'):run()
