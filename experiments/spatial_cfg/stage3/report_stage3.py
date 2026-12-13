"""Generate a Chinese report from actual tables; never fill missing metrics."""
from .common import *
import pandas as pd


def md(df,cols=None):
    if cols:df=df[cols]
    headers=list(df.columns);lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    for _,r in df.iterrows():
        lines.append('| '+' | '.join(f'{v:.5f}' if isinstance(v,float) else str(v) for v in r)+' |')
    return '\n'.join(lines)


def run(session):
    quality=pd.read_csv(SMALL/'quality_summary.csv');students=pd.read_csv(SMALL/'student_summary.csv');perf=pd.read_csv(SMALL/'performance_summary.csv');e11=pd.read_csv(SMALL/'e11_summary.csv');e9=pd.read_csv(SMALL/'e9_offline_summary.csv')
    pilot=quality[(quality.cohort=='pilot')&(quality.group=='coco')];test=quality[(quality.cohort=='test')&(quality.group=='coco')];validation=quality[(quality.cohort=='validation')&(quality.group=='coco')]
    selection=json.loads((DEST/'selection.json').read_text());audit=json.loads((DEST/'audit.json').read_text());components=json.loads((DEST/'component_costs.json').read_text())
    scientific=json.loads((DEST/'scientific_decision.json').read_text()) if (DEST/'scientific_decision.json').exists() else {}
    resources=pd.read_csv(SMALL/'resource_summary.csv')
    collection=json.loads((DEST/'collect_initial_status.json').read_text())
    train_status=[json.loads((DEST/name).read_text()) for name in ['training_suite_status.json','refined_training_status.json']]
    resource_text=f"初始特征分片{sum(p.stat().st_size for p in (DEST/'teacher').glob('*.pt'))/1024**3:.3f} GiB，成功采集phase耗时{collection['elapsed_s']:.1f}s（首次缺目录的失败尝试另有日志）；训练及续训主进程wall time合计{sum(r['elapsed_s'] for r in train_status):.1f}s，训练GPU峰值allocated={max(r['cuda_peak_allocated_gib'] for r in train_status):.3f}GiB。全phase采样峰值RSS={resources.max_rss_gib.max():.3f}GiB，最低available RAM={resources.min_available_gib.min():.3f}GiB，host CPU峰值={resources.max_host_cpu_percent.max():.2f}%，进程CPU峰值={resources.max_process_cpu_percent.max():.1f}%（100%=1逻辑核）。CPU/RSS是5秒采样峰值，不是假定的瞬时上限。"
    paragraphs=[f'''# Stage 3：Frequency-Aware Spatial Guidance Distillation 实验报告

日期：2026-12-13；运行 `{RUN}`。本报告由实际CSV/JSON生成；不预设方案成功，不把Oracle压缩当真实加速。

## 实验结论

{scientific.get('summary','请结合下方实际表格、方法决策与实验边界阅读。')}

## E1–E8动机与方法

E1发现空间冗余但双线性Anchor恢复误差较高；E3/E5显示共有偏差抵消仍受累计上下文误差限制；E6的完整C信息有用但逐层恢复成本过高；E7的16维固定线性投影失败不代表完整C特征不可学习。E8显示频谱随时间改变，短窗口低频Oracle具有潜力，且cutoff14获得已有独立确认。
本轮把目标从完整G恢复改成必要空间引导的预测，冻结全部PixArt参数，学生仅替代U分支。已有工作和边界见实验设计。

## 配置、数据独立性与资源

官方PixArt-Sigma-XL-2-1024-MS、revision `{CONFIG['model_revision']}`，原本地Torch2.8+cu128、Diffusers0.33.1，FP16、1024px、20步DPM-Solver++、CFG4.5、空negative prompt、关闭resolution binning。少步Full基线各自重新设置正确scheduler timesteps。
66条Stage1轨迹用于E9；6 COCO+6人工诊断为E9闭环pilot。初始学生训练30个COCO image groups，验证10个，另10旧COCO留作审计；这些旧样本不是新的最终测试。60个全新COCO image groups在模型/调度冻结后用于最终测试。全部划分在 `split_manifest.json`，相同image的caption或seed不跨组。
只采集前14步，初始共560个样本。每样本保存x、epsilon_c、t、sigma/log-SNR、G及候选层特征。6/13/27为零起始Block输出，在GPU池化32×32；Block13另存64×64用于Full学生公平对照。训练输入单独用batch-one C提取，与部署一致；标签为原生batch-two Teacher C−U。采集时FP32标签与旧轨迹逐元素一致；分片FP16量化误差在audit.json另列，不能把存储量化后的标签称为逐元素相同。FP16 batch形状差异单列保存在各shard meta。
原始特征FP16分片，mmap逐prompt读取，不一次加载全量CPU内存。数值库线程2、Torch interop1、4 CPU affinity、nice10、workers0，单主进程串行、GPU guard、5秒资源日志；完整汇总见 `resource_summary.csv`。没有模型、COCO或评价权重重新下载。
{resource_text}

## E9：频率与实际空间表达

16通道是2×2 latent patch的4×4值，仅在64×64 token空间FFT。q32/16/8采用径向严格小于0.25/0.125/0.0625 cycles/token；q64独立identity保留二维频谱角落。目标边界频率全部删除以避免Nyquist歧义和aliasing。
低通后原点对齐周期采样，Fourier补零恢复；bilinear使用相同坐标和周期边界。低通标签是径向圆盘支撑，而Fourier插值器的可表达支撑是逐轴Nyquist矩形；有效Teacher标签的角落能量为零，学生预测误差可含矩形角落能量，本轮没有另加径向输出投影，误差计入频带诊断。理想滤波误差与额外离散化误差分开。所有统计FP32。离线phase为0–5/6–13/14–19，闭环等长窗口为0–5/7–12/14–19。

''',md(e9[(e9.group=='coco')&(e9.recovery.isin(['fourier','bilinear']))],['q','recovery','phase','relative_l2_mean','retained_energy_mean','extra_discretization_relative_l2_mean','scheduler_update_relative_error_mean']),'''
Scheduler反事实复制DPM完整历史，每次从同一状态和历史比较更新。q64的有效预测误差还含原生FP16代数重排底噪，不把它解释成频率损失。

E9闭环仍每步计算完整C/U，再以当前状态G干预。以下均为Oracle，不计入真实速度成果：
''',md(pilot,['variant','n','lpips','lpips_ci_low','lpips_ci_high','ssim','clip_delta']),f'''
{scientific.get('e9','')}

## E10：轻量学生与学习结果

每个学生默认64通道、3个残差CNN block（GroupNorm、SiLU、3×3卷积）、1×1通道投影和16维正余弦timestep MLP。高维通道投影在空间池化后执行；主干参数量跨分辨率一致。Full64使用完整空间目标；LF32/LF16使用抗混叠低频采样目标。Full Guidance Student中的Full指空间64×64，并非20步都执行学生：本轮所有静态学生只用于前14步、后6步C-only，以保持时间策略一致。
训练先做2prompt过拟合，再做独立prompt验证；AdamW lr1e-3、weight_decay1e-4、batch4、FP16 autocast/GradScaler，FP32损失。目标按训练集每step RMS归一化，输入按训练集各通道RMS归一化；推理反归一化不访问真实G范数。3个验证prompt另做当前学生状态的Teacher诊断，误差曲线使用Block27 long学生前14步Expert的候选轨迹，并非最终混合调度；额外Teacher只用于该诊断，不进入部署图像或速度测试。空间线性基线保留timestep偏移但去除非线性空间残差块。各模型具体updates、优化器、RNG与配置均在checkpoint。看到初始开发集结果后另做同数据、同结构的3600总updates续训，独立`*_long`目录保留初始实验；这是预算补充而非预注册配置。long行的seconds_this_process仅为续训耗时，实际总耗时应加相应初始行，updates为累计训练步数。

''',md(students,['model','q','layer','inputs','parameters','training_prompts','validation_prompts','updates','seconds_this_process','relative_l2','cosine','amplitude_ratio','normalized_mse','zero_mse']),'''
overfit_lf32行在同2个训练prompt上评估，用于拟合正确性；它不是泛化结果。其余正式行使用10个独立验证prompt。Zero Guidance相对L2=1，cosine在非零目标上为0。表中的relative-L2针对各自目标，不能仅因低频目标绝对MSE更小就声称更容易学习；需同时看归一化误差、方向、幅值和闭环。不同q也改变了输入hidden的池化程度和有效感受野，所以这是部署任务的对照，不能把所有变化仅归因于标签频谱。

验证集闭环（用于选择，非最终测试）：
''',md(validation,['variant','n','lpips','ssim','clip_delta']),f'''
{scientific.get('e10','')}

## E11：小规模聚合机制

E4旧数据只存全频标量，无法反推低频误差，因此对6 COCO+2诊断、4代表step做少量重算。B0是原Anchor删除；B1是低分辨率latent；B2比较初始patch projection/位置编码平均与紧凑网格位置。C/U相同支撑和算子，额外完整C成本不能省略。低频指标使用E9同一定义和恢复协议。

''',md(e11[e11.group=='coco'],['q','method','lf_relative_l2_mean','lf_cosine_mean','lf_amplitude_ratio_mean','branch_bias_cosine_mean','effective_cfg_relative_error_mean']),f'''
{scientific.get('e11','')}

## E12：独立测试、真实速度与竞争基线

模型选择只用旧开发集离线验证与validation闭环，最终新60prompt不参与选择。选择记录：`{selection['selected_student_variant']}`，部署配置 `{selection['test_plans']['selected_student']}`。

''',md(test,['variant','n','lpips','lpips_ci_low','lpips_ci_high','ssim','clip_delta','clip_delta_ci_low','clip_delta_ci_high']),'''
LPIPS/SSIM沿用256px图像协议。LPIPS是和Full20的配对保真，不等于绝对生成质量；Recap-CLIP为FP32原始余弦，不能可靠评价数量、OCR和关系。本轮没有把小样本FID当主要指标，没有伪造属性分数。95%区间使用2000次prompt/image-group bootstrap，随机种子20261213。

速度是同两条validation prompt上的真实pipeline实测，2warmup+5次重复，交错/轮换顺序、CUDA同步、同FP16和GPU，无分析性保存或Teacher诊断。保留学生功能所需feature tap及池化并计费。文本编码、denoiser、scheduler、VAE和PIL全部计时；模型常驻，功能context安装/移除也计入pipeline。未预约GPU或锁频，GPU guard每trial检查竞争。

''',md(perf,['variant','median_seconds','speedup','denoiser_seconds_profiled','peak_allocated_gib']),'''
速度样本2、质量样本60，不能伪装为同60样本时间。另保存 `speed_quality_same_prompts.csv`，在同两个timing prompts上配对速度与质量。参数、模型文件和GPU常驻开销也适用于所有baseline，峰值显存是Torch allocated，非整卡保留。

独立同步组件microbenchmark（不将中位数机械相加）：
''',md(pd.DataFrame([{k:v for k,v in r.items() if k!='repeats_ms'} for r in components['records']])),f'''
{scientific.get('e12','')}

## 诊断提示词闭环

10个人工挑战prompt额外生成Full20、C-only、cutoff14、Full16、Full/LF学生、所选混合调度及Oracle32。它们来自固定手写diagnostics，不是COCO最终独立测试。数值在quality_summary.csv的diagnostic cohort，图像在images/diagnostic/，属性观察单列。

## 正确性与可恢复性

- 频率测试覆盖Full频谱角落、strict Nyquist、带限roundtrip、bilinear坐标、aliasing、Parseval及16通道patch重排。
- Hidden采集和部署采用相同数学area算子；LF16训练复用32网格再池化，部署直接64→16，FP16分步/内核舍入不同。真实feature与Expert预测的差异上限单列pooling_numerical_controls.json，不宣称bitwise feature一致。
- Expert零输出、梯度和timestep反归一化测试通过；实际checkpoint native hook、Stage1最终latent及Teacher标签identity控制通过。
- Zero Expert与C-only最终latent相同，20步均无U调用。学生部署图像逐步审计expert阶段batch=1、无Teacher隐藏调用。
- prompt/image_id所有组互斥；模型选择记录先于最终测试；训练optimizer/scaler/CPU与CUDA RNG状态完整。
- 原baseline/core及安装源码各phase SHA不变，Stage1/2文件未修改。审计核查 {audit['images_verified']} 个1024px输出（含复用链接），其中相同checkpoint/相同调度复用 {audit['reused_identical_checkpoint_outputs']} 个输出。
- 进度按prompt/image原子写入，训练按完整epoch保存；重跑原命令恢复。正式测试中曾主动暂停本进程以降低无损PNG压缩级别、复用SHA相同的checkpoint输出，已完成样本与锁定selection保留，旧资源日志存档在attempts/；该IO优化不改变图像像素或推理协议。

## 图像观察与科学边界

{scientific.get('qualitative','代表图路径见 case_index.csv；需要逐图区分相对保真和属性满足，不凭LPIPS代替人工判断。')}

所有图表来自CSV或真实生成图，海盐珊瑚配色，高质量PNG/PDF与绘图脚本保留。`case_index.csv`标记test来源、image_id及LPIPS；prompt文本与seed可回查manifest。诊断提示词为人工编写，不是COCO。成功与失败案例不能泛化为全数据结论。
训练规模、固定timestep/CFG/分辨率、少量种子、空negative prompt限制了外推；没有证明其它模型、CFG尺度、negative prompt或scheduler同样成立。没有自动部署、commit或push。

## 文件与产物

代码：`experiments/spatial_cfg/stage3/`；轻量汇总：`results/spatial_cfg/{RUN}/`。
全部特征、checkpoint、生成图片、日志和图表：`{DEST}/`。
Checkpoint索引：`checkpoints/*/best.pt` 与 `last.pt`，附optimizer、配置、RNG、split IDs。具体路径及updates见 `audit.json`。
阶段性未做项目及原因：{scientific.get('not_done','见方法决策；条件触发项不默认执行。')}

相关工作：[Plug-and-Play Diffusion Distillation](https://arxiv.org/abs/2406.01954)、[FasterCache](https://arxiv.org/abs/2410.19355)、[ElasticDiffusion](https://elasticdiffusion.github.io/)、[Adaptive Guidance](https://arxiv.org/abs/2312.12487)、[DiTFastAttn](https://arxiv.org/abs/2406.08552)、[FDG](https://arxiv.org/abs/2506.19713)。不把小模型蒸馏、低分辨率class direction、频段差异或时间截止本身宣称原创。
''']
    report='\n\n'.join(paragraphs)
    visuals={'## E10：': ['e9_closed_loop_quality','e9_window_sensitivity'],
        '## E11：':['e10_learning_curves','e10_budget_refinement','e10_targets_layers_inputs'],
        '## E12：':['e11_low_frequency_bias'],
        '## 正确性与可恢复性':['speed_quality_pareto','selected_cfg_schedule','teacher_student_state_shift']}
    for marker,names in visuals.items():
        report=report.replace(marker,'\n\n'.join(f'![{name}]({DEST}/figures/{name}.png)' for name in names)+'\n\n'+marker)
    if (SMALL/'paired_method_comparisons.csv').exists():
        comparisons=pd.read_csv(SMALL/'paired_method_comparisons.csv');comparisons=comparisons[comparisons.metric=='lpips_vgg_256']
        block='60新prompt的配对LPIPS差值（candidate−reference，负值表示更接近Full；CI按同一image group差值bootstrap）：\n\n'+md(comparisons)
        report=report.replace('## 诊断提示词闭环',block+'\n\n## 诊断提示词闭环')
    if (SMALL/'e11_alignment_summary.csv').exists():
        alignment=pd.read_csv(SMALL/'e11_alignment_summary.csv')
        block='补充坐标控制：B2区域单元中心相对原点偏移(64/q−1)/2个原始token；下表为2 COCO+1诊断、0/4/9步的小规模平移控制，和6 COCO主表分开。DC对平移不变。\n\n'+md(alignment)
        report=report.replace('## E12：',block+'\n\n## E12：')
    if (SMALL/'case_index.csv').exists():
        cases=pd.read_csv(SMALL/'case_index.csv')
        panels='\n\n'.join(f'![test {r.id}]({r.path})' for r in cases.itertuples())
        report=report.replace('## 文件与产物',panels+'\n\n## 文件与产物')
    (REPO/'docs/spatial_cfg/stage3_experiment_report.md').write_text(report)


if __name__=='__main__':
    with Session('report') as s:run(s)
