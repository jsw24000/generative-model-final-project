# Spatial CFG E1–E3

项目内模块通过临时包装已加载的 Transformer 和 Scheduler 实例完成采集和干预。
不修改 `scripts/infer.py`、依赖版本或 site-packages，不自动提交或推送 Git。

```bash
PYTHON=/data/generative-model-final-project/envs/pixart/bin/python
"$PYTHON" -m unittest experiments.spatial_cfg.tests.test_geometry -v
"$PYTHON" -m experiments.spatial_cfg.e1_compressibility --run smoke_20261210_v1 --smoke
"$PYTHON" -m experiments.spatial_cfg.e3_matched_support --run smoke_20261210_v1 --smoke
"$PYTHON" -m experiments.spatial_cfg.e3_matched_support --run smoke_20261210_v1 --smoke --closed
"$PYTHON" -m experiments.spatial_cfg.run_suite --run exploratory_20261210_v1 --smoke-run smoke_20261210_v1
"$PYTHON" -m experiments.spatial_cfg.phase_controls --run exploratory_20261210_v1
"$PYTHON" -m experiments.spatial_cfg.refine_figures --run exploratory_20261210_v1
"$PYTHON" -m experiments.spatial_cfg.audit_run --run exploratory_20261210_v1
```

必须从仓库根目录执行。上述命令需要主机 GPU 和 `/data` 写入权限。
已完成样本会跳过；同一 run 名称的配置必须完全相同。使用新 run 名称启动独立实验，
不要改写已有 run 的配置或结果。原始配置实际存放在每个 run 的 `config.json`，
包括完整提示词、原始 COCO ID、seed 和输入提示词清单 SHA256。
`configs/` 中的 JSON 是本轮运行参数的可读快照，执行器会根据固定规则生成并核对实际配置。

正式 suite 顺序为：采集全部轨迹 → E1 闭环干预 → E3 同步误差 → E3 闭环 → 独立性能测量 → 图像指标与绘图。
E2 是 CPU 离线分析，可与 E1 GPU 干预重叠。出现其他 GPU 计算进程时，GPU guard 会停止该阶段，
保留已完成样本，待资源恢复后重新执行命令。程序不会终止其他进程。

单独重跑分析：

```bash
"$PYTHON" -m experiments.spatial_cfg.e2_error_prediction --run exploratory_20261210_v1
"$PYTHON" -m experiments.spatial_cfg.analyze --run exploratory_20261210_v1 --metrics
```

大型产物：`/data/generative-model-final-project/outputs/spatial_cfg/<run>/`。
`samples/<id>/trajectory.pt` 包含 20 步的 x_t、有效 epsilon_c/u、FP32 G、实际 scheduler epsilon_cfg、
timestep、sigma、log-SNR、最终 latent 及三层条件特征的低维空间统计；不保存所有隐藏激活。
生成图、逐样本结果、原始 CSV、日志和 PNG/PDF 图表也在该目录。
仓库 `results/spatial_cfg/<run>/` 只保留小型汇总表。
`phase_controls` 是发现时间窗口现象后补做的相同6步窗口控制，与主实验分开保存。
`requirements-analysis.txt` 记录本轮已有分析依赖；本轮没有执行安装或更改版本。

实验定义和限制见 [实验设计](../../docs/spatial_cfg/experiment_design.md)，
结果见 [综合报告](../../docs/spatial_cfg/experiment_report.md)。
