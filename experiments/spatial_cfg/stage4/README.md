# PixArt-Σ Stage 4

在项目根目录运行。沿用已验证的 /data 挂载、模型与 PixArt 和 stage2-eval 环境、旧66轨迹和本机 Recap-CLIP/BERT 快照。首次评价从固定 PyPI wheel 和 Hugging Face 下载约1.79 GB，校验后仅在本轮目录解包推理模块。环境路径见 run.sh、evaluate.py 和 ../stage2/evaluate_images.py。

```bash
set -e
S=experiments/spatial_cfg/stage4
export S4=stage4_20261214_v1
nvidia-smi
nvidia-smi -q -d PERFORMANCE,TEMPERATURE
findmnt -T /data
df -h /data
free -h
vmstat 1 2
bash "$S/run.sh" probe
bash "$S/run.sh" test
bash "$S/run.sh" e13
bash "$S/run.sh" check_online
bash "$S/run.sh" causal
bash "$S/run.sh" evaluate causal control
bash "$S/run.sh" schedule
bash "$S/run.sh" online screen
bash "$S/run.sh" evaluate screen
bash "$S/run.sh" selection development
bash "$S/run.sh" features
bash "$S/run.sh" downstream
bash "$S/run.sh" downstream yes
bash "$S/run.sh" online development
bash "$S/run.sh" evaluate development
bash "$S/final_runs.sh"
bash "$S/run.sh" plots
bash "$S/run.sh" review
bash "$S/run.sh" audit
```

同名运行跳过已保存实验单元，汇总、控制和图表会重建。全新复现实验请替换 S4 为全新目录名。硬件告警时先停止实验并检查资源，禁止自动重试。计时按 benchmark.py 当前更严格的冷却条件运行，首次历史运行有一次温度保护中止。单独重复分析可运行 bash "$S/run.sh" summary 和 plots、review、audit。final_runs.sh 依次执行 pilot、evaluate internal、selection freeze、online diagnostic、evaluate diagnostic、online fresh、evaluate fresh、benchmark、summary。冻结后的确认集禁止反向用于选参。

结果目录为 results/spatial_cfg/$S4。完整输出目录为 /data/generative-model-final-project/outputs/spatial_cfg/$S4。e13_fp64 为有效 Gram，e13 为弃用的低精度初版。完整评价和逐步轨迹分别在各组 CSV 与 images/causal 下的 JSON。样本配对表按方法减基线，negative 是负差比例。层号、时间步从零计，频带0/1/2/3分别表示低、中、高、全频。诊断预览和中心裁剪见 figures，band1.png 和 band2.png 依次为原始、第2/9/17步删高频。所有模块只通过 run.sh 启动。
