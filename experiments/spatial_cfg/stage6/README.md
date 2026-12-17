# Stage 6 复现

从课程项目根目录运行。依赖本机 /data/generative-model-final-project 下的 pixart、stage2-eval 环境、COCO 2014 val 的 30000 条提示、模型清单及缓存、Stage 4 系数和 Stage 5 的 split、solver、gram10、gram12、奖励模型和本地 wheel。版本与权重摘要见结果目录 protocol.json、eval.json 和 freeze.json。仓库不含模型及原图。

## 运行前

检查 findmnt -T /data、df -h /data、free -h、nvidia-smi、已有任务及相应输出目录的 HALT.json。仅在原单卡主机、独立可写数据盘、无其他计算任务、无硬件告警时运行。遇安全停止禁止自动重试。run.sh 和 main.py 设置 nice 10、4 核、数学库 2 线程、共享锁、监控和冷却。没有 DataLoader 子进程。每个模块在前一个正常退出后启动。

## 新实验

以下命令用于新目录复现。Stage 6 原结果目录 stage6_20261217_v1 已冻结，勿在该目录重跑 setup、intervene、screen 或 decision。复现采用最终筛选流程，早期实验曾根据开发结果调整筛选，详见 progress.md。原先 risk 的参考组仅 20/12/10，后来为近邻比较补入 Full11。
    
```bash
set -e
export S6=stage6_reproduction_01
S=experiments/spatial_cfg/stage6
test ! -e "results/spatial_cfg/$S6"
test ! -e "/data/generative-model-final-project/outputs/spatial_cfg/$S6"
bash "$S/run.sh" setup
bash "$S/run.sh" mechanism
bash "$S/run.sh" check
bash "$S/run.sh" intervene
bash "$S/phase.sh" pilot
bash "$S/screen.sh"
bash "$S/confirm.sh"
bash "$S/run.sh" figures
bash "$S/run.sh" audit
```

confirm.sh 检测 freeze.json，存在时不再选参。只在主实验人工暂停、重新预检通过后使用同一 S6 重启 confirm.sh。它复用完整 PNG 和元数据对及各评分缓存。正式计时以单条 JSON 为检查点。每次执行前确认无上次进程残留。不要混用不同代码或权重的结果。

## 查阅结果

小表位于 results/spatial_cfg/$S6。原图、逐图配置和分支记录、诊断映射、监控、计时、图表分别保存在 /data/generative-model-final-project/outputs/spatial_cfg/$S6 下的 images、根目录 JSONL、timing 和 figures。读取 test_summary.csv 看总体和门槛，test_pairs.csv 按 name、base 看配对区间，test_differences.csv 查逐图差，raw_test_test.csv 查原分数。detail_test.csv 是与最近延迟纯少步的直接距离，detail_diag.csv 的 crop=1 是 1024 原图中心 256 像素裁剪。profiles.csv 的 proxy 归一到 Full20，predict 和 overhead 为毫秒，speed.csv 的时间为秒、内存为 GiB。development_quality.csv 中 screen、development、valid 分别有 6、30、40 组，screen 属于 development 子集。

在 figures 和 audit 之后用同一 S6 执行 `bash experiments/spatial_cfg/stage6/run.sh supplement` 生成直接距离区间、层步汇总并交叉核对配对统计。
