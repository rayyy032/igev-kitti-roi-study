# 实验电脑真实 GT 运行结果 · 2026-12-01

## 本轮任务已执行

基于远端任务提交 `ed16ae0`，使用其原样提供的 `verify_demo.py` 和 `evaluate_ground_truth.py`，没有替换成先前本地尚未上传的另一套评价器。

- 最新代码的 10 项测试全部通过。
- 5 对与 20 对 PNG/NPY 的 SHA-256、原始尺寸、有限值核验通过。
- 20 个 ROI 的 60 行 A/B/C 分布统计复算一致。
- 已完成真实 KITTI `disp_occ_0` 真值评价：20 帧、20 个 ROI、1,878,754 个全图有效 GT 像素。
- 只进行 CPU 数值读取与统计，没有新模型推理，没有使用 GPU，没有上传原图、GT 或权重。

本机真值保存在既有工作目录 `../igev-kitti-roi-study/data/samples20/`。本轮新工作目录没有复制该目录，因此演示收据中的 `local_raw_samples_available=false` 仅指新工作目录内的默认路径，不能理解为真实评价缺少真值。评价器通过显式 `--samples` 路径读取数据并核对其哈希。

## 全图结果及 EPE 的 null

Bad-3：**4.920495%**；本地 D1：**4.778486%**。Bad-3 为绝对误差 >3px；本地 D1 需同时满足绝对误差 >3px、相对误差 >5%。不叫官方榜单复现。

发现 **2 个非正预测**。新评价器将非有限/非正预测作为 Bad-3/D1 失败，并规定只要存在无效输出，全图 EPE 就为 `null`；本轮如实保留 `null`，没有把旧脚本的 1.095538 px 填入。它不是没有执行或程序崩溃，而是新评价器的既定策略。旧脚本还采用先逐图平均的 EPE，口径不同，历史结果不改写。

两份全图统计均保留：所有有效 GT，以及旧版的 GT<192 限制。本子集中两种支持像素集合恰好一致。

## 区域误差与覆盖率

| 支持区域 | 有效 GT 像素 | 原框 GT 覆盖率 % | EPE（px） | Bad-3 % | 本地 D1 % |
|---|---:|---:|---:|---:|---:|
| A | 240,582 | 100.00 | 1.758923 | 11.289290 | 11.261857 |
| B | 184,593 | 76.73 | 1.592500 | 10.511233 | 10.478729 |
| C | 157,799 | 65.59 | 0.977936 | 4.015235 | 3.977212 |
| common_ABC | 157,799 | 65.59 | 0.977936 | 4.015235 | 3.977212 |
| C_rejected_from_B | 26,794 | 11.14 | 5.211878 | 48.768381 | 48.768381 |


A/B/C 各自保留区域的误差随支持像素改变，不能只比较 EPE 而忽略覆盖率。共同区域的预测没有变化，误差自然相同；已逐区域检查 C 与 common_ABC 的误差计数完全一致。

C 相对 B 排除的像素中，26,794 个有真值；其中 13,067 个被 D1 判异常，另有 13,727 个未被 D1 判异常。该筛选富集了一部分大误差像素，也排除了不少未判异常的像素，不能直接称为目标测距精度改善。

## 复算命令与产物

```powershell
D:\Python\python.exe -m unittest discover -s tests -v
D:\Python\python.exe verify_demo.py --output artifacts/demo_recheck_experiment/summary.json
D:\Python\python.exe evaluate_ground_truth.py --samples ../igev-kitti-roi-study/data/samples20 --predictions artifacts/stage_b_predictions --rois rois.json --output artifacts/stage_c_gt
D:\Python\python.exe summarize_gt_run.py --run artifacts/stage_c_gt
```

输出目录须为空；重跑请另选新目录。主要文件：`summary.json`、`per_frame.csv`（40 行）、`per_region.csv`（120 行）、`region_summary.json`、`run_manifest.json`。GT 与预测哈希已写入评价汇总，本轮输入 manifest 哈希也在其中。

## 范围

完成学期演示验收与真实像素真值诊断，不增加第二模型或论文选题任务。没有目标前景掩码、独立目标距离真值或可验证的目标深度误差，不能对这些未做项目写“完成”。
