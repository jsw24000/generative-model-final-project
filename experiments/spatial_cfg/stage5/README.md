# Stage 5 复现

从 generative-model-final-project 根目录执行。沿用本机 /data 的 pixart 和 stage2-eval、Stage 1 配置、Stage 3 划分、Stage 4 冻结权重及评价缓存。无需安装包。当前结果为 stage5_20261217_v1。新实验请指定独立 S5。所有 Python 模块通过 run.sh 启动，单卡、单进程、无 DataLoader。请先核实独立可写磁盘、GPU 无计算任务与告警，检查可用内存和换页。

```bash
set -eu
S=experiments/spatial_cfg/stage5
export S5=stage5_20261217_replication
R=results/spatial_cfg/$S5
O=/data/generative-model-final-project/outputs/spatial_cfg/$S5
findmnt -T /data
df -h /data
free -h
vmstat 1 2
nvidia-smi
nvidia-smi -q -d PERFORMANCE,TEMPERATURE
bash "$S/run.sh" setup
bash "$S/run.sh" smoke
bash "$S/run.sh" mechanism 12 10
bash "$S/stages.sh" base 12 10
bash "$S/run.sh" select gate
if grep -q '"enabled": true' "$R/grid14.json"; then
  bash "$S/run.sh" mechanism 14
  bash "$S/stages.sh" 14
fi
bash "$S/run.sh" select choose
if grep -q 'Equal' "$R/extra.json"; then bash "$S/stages.sh" extra; fi
bash "$S/confirm.sh"
bash "$S/run.sh" figures
bash "$S/run.sh" verify
bash "$S/run.sh" steps
```

confirm.sh 依次冻结、测试生成与评价、决赛计时、诊断生成与评价、统计和审计。普通软件中断仅重跑中断模块，已完成图像、教师 Gram 和正式计时从文件恢复，计时补跑会重新预热。HALT.json 表示保护锁，禁止自动续跑。先由维护人员排查并确认资源与设备健康，保留原状态，以全新 S5 运行。禁止覆盖旧清单或重新选取测试样本。

只复算原始结果时使用以下命令。原始图像和逐步调用记录在大盘，raw_* 和 timing_* 在仓库，逐图差值以方法减基线计。原运行的冻结文件只覆盖出图前已有的脚本，figures.py、verify.py 为冻结后补充的展示和复核工具。

```bash
export S5=stage5_20261217_v1
S=experiments/spatial_cfg/stage5
for task in analyze audit figures verify; do bash "$S/run.sh" "$task" || break; done
```

结果入口为 verification.json、test_summary.csv、test_pairs.csv、freeze.json 和 cases.csv。大盘 figures 中 *_preview.png 是预览，*_crop.png 为固定中心384像素裁剪。对照图按 A–E 随机打乱，解码表见 cases.csv。主评分、模型哈希与版本见 eval.json、solver.json。程序不修改已安装组件，复用 Stage 4 ImageReward 加载适配。
