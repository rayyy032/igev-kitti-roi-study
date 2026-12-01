# IGEV-Stereo：KITTI 区域视差聚合流程验证

阶段 A/B 固定 **IGEV-Stereo（CVPR 2023）+ SceneFlow 权重 + 32 次迭代**，不训练、不改结构，只比较人工车辆区域内 A/B/C 三种视差聚合规则。这是训练集子集上的探索性分析，不是论文数值复现或新方法精度结论。

**本仓库保留学期基线与区域分析的历史复现证据。当前工作是完成演示验收和必要的真值诊断；新论文选题独立调研，不由本仓库决定。**

[当前状态与后续路线](#当前状态与后续路线) · [实验电脑下一步执行顺序](#实验电脑下一步执行顺序) · [两台电脑通过 GitHub 协作](#两台电脑通过-github-协作)

## 已完成

- 阶段 A：前 5 对原始尺寸推理，PNG + NPY + 日志 + manifest，全部通过尺寸与有限值校验。
- 阶段 B：前 20 对推理、20 个人工车辆框、60 行 A/B/C 统计和 5 个差异/风险案例。
- A/B/C 中位数极差的中位数 **0.843 px**，最大 **7.453 px**；各规则空区域数均为 0。
- 所有规则复用同一份 NPY，固定模型、权重和输入；本机使用 **CPU / float32**，未做 GPU 性能测试。

**阶段 A 汇报口径：完成基线推理流程搭建，未与论文数值做对比。**

**阶段 B 汇报口径：固定模型与权重，仅在人工目标区域内比较三种聚合规则对异常视差的鲁棒性。**

[实验报告](REPORT.md) · [冻结实验协议](EXPERIMENT_PROTOCOL.md) · [全区域对照表](artifacts/aggregation/comparison.csv) · [60 行详细统计](artifacts/aggregation/regions.csv) · [校验记录](artifacts/validation.json)

[下载 6 页汇报 PPT](IGEV_ROI_汇报.pptx)。重新生成 PPT：安装 `requirements-report.txt` 后运行 `python build_slides.py`。

![区域聚合概览](artifacts/aggregation/overview.png)

## 三种规则

| 规则 | 操作 |
|---|---|
| A | 原框内有限且正视差的中位数 |
| B | 中心 80% 宽高区域内有限且正视差的中位数 |
| C | B 中保留 `|d−median(B)|≤2.5×MAD(B)`，再取中位数；MAD=0 回退 B |

MAD 使用原始中位绝对偏差，不乘 1.4826。中心尺寸按 `floor(0.8w),floor(0.8h)` 计算，每轴至少 1 像素，取整规则见协议。主保留率分母为**原框全部像素数**；表中也提供以原框有效像素为分母的版本。

人工框坐标在 [rois.json](rois.json)，不是自动检测或目标分割结果。视差分布收窄或中位数改变不等于距离更准确。本阶段不换算距离、不计算目标距离误差。

## 不重新推理，直接复算区域实验

仓库保存了本次 NPY 预测、PNG、清单和统计，可直接复算；无需权重、GPU或原始 KITTI 图像：

```bash
python -m pip install numpy Pillow matplotlib
python aggregate_regions.py --predictions artifacts/stage_b_predictions --rois rois.json --output artifacts/aggregation_recomputed
python -m unittest discover -s tests -v
```

`summary.json`、CSV 与现有统计应一致；绘图文件的字节哈希可能随绘图库版本变化。重复神经网络推理未强制确定性，前 5 对两次运行的差异另存校验记录；A/B/C 比较不重新运行模型。

## 从原图重跑阶段 A / B

### 1. 环境和固定官方代码

```bash
python -m pip install -r requirements.txt
git clone https://github.com/gangweiX/IGEV.git third_party/IGEV
git -C third_party/IGEV checkout 4a3d937aab788b3ff3ed49b7b5c81340ab46a5eb
```

本次环境的精确依赖版本在 [requirements-observed.txt](requirements-observed.txt)。作者原始依赖是 PyTorch 1.12.1 / CUDA 11.3；本机运行环境与作者不同，不能声称环境完全一致。若需要 CUDA 运行，请按 PyTorch 官方说明安装与驱动相容的构建；runner 不会自动切换设备、缩图或改变迭代数。

`run_baseline.py` 调用**未修改的官方 `demo_imgs.py`**。外部适配仅包括显式设备、`map_location`、Windows 路径规范化，以及跳过将被完整 checkpoint 覆盖的 ImageNet 初始化下载。上游 `load_state_dict` 严格加载完整 SceneFlow 权重，不忽略缺失键，不改结构。所有适配项记在 manifest 中。

### 2. 数据和唯一权重

从 [KITTI 官方 Stereo 2015 页面](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) 获取 training 中的 `image_2/image_3/disp_occ_0`，置于 `data/training/`。

SceneFlow 权重来自[作者公开目录](https://drive.google.com/drive/folders/1yqQ55j8ZRodF1MZAI6DAXjjre3--OYOX)，文件 ID：`16e9NR_RfzFdYT5mPaGwpjccplCi82C2e`。下载后置于 `checkpoints/sceneflow.pth`，本次 SHA-256：

```text
ce482e600c5c08f647b2728553bec73e212ed965be43f7ec41ac6cfd2b11916d
```

原始图像、真值、权重和本地输入预览不随本仓库分发。数据与权重使用条件遵循其原作者说明；本仓库 PNG/NPY 是实验生成的视差输出。

### 3. 阶段 A（5 对）

```bash
python prepare_samples.py --source data/training --output data/samples5 --limit 5
python run_baseline.py --repo third_party/IGEV --samples data/samples5 --checkpoint checkpoints/sceneflow.pth --output artifacts/stage_a_rerun --device cpu --save_numpy --valid_iters 32
```

CUDA 环境可显式改为 `--device cuda`，设备将如实记入 manifest；当前已上传的结果均为 CPU。输出目录必须为空，避免旧文件混入。

### 4. 阶段 B（20 对）

```bash
python prepare_samples.py --source data/training --output data/samples20 --limit 20
python run_baseline.py --repo third_party/IGEV --samples data/samples20 --checkpoint checkpoints/sceneflow.pth --output artifacts/stage_b_rerun --device cpu --save_numpy --valid_iters 32
python aggregate_regions.py --predictions artifacts/stage_b_rerun --rois rois.json --output artifacts/aggregation_rerun
```

### 5. 可选的像素指标流程检查

```bash
python evaluate_predictions.py --samples data/samples20 --predictions artifacts/stage_b_predictions --output artifacts/script_metrics.json
```

指标名必须写 **“脚本口径 Bad-3”**：绝对视差误差 >3 px，真值范围 `0<d_gt<192`，**不含 5% 相对误差条件**，不是官方 D1-all，不可与榜单直接比较。它也不是车辆距离误差。EPE 先逐图平均再跨图平均；Bad-3 按有效真值像素汇总。这里不以该流程检查宣称论文性能。

## 运行记录和理论边界

- [阶段 A manifest](artifacts/stage_a/manifest.json)：代码提交、权重 SHA-256、环境、5 个输出的尺寸与哈希。
- [阶段 B manifest](artifacts/stage_b_predictions/manifest.json)：相同基线的 20 个输出记录。
- [数值探针](artifacts/stage_a/numeric_probes.json)：中心像素及 3×3 NPY 数值。
- [理论敏感性](artifacts/sensitivity.json)：当视差低估 0.5px，距离相对高估为 `0.5/(d−0.5)`；d=4px 为 14.29%，d=32px 为 1.59%。这是理论有限扰动示例，不是实测距离误差。

## 当前状态与后续路线

2026-12-01 核对：[演示完成清单与周报口径](DEMO_STATUS.md)。阶段 A/B 原始结果保持不变。

- 本轮实际运行：`verify_demo.py` 核对 5 对 + 20 对已有预测的 SHA、尺寸、有限值，并复算 20 个 ROI 的 60 行统计，结果通过。[本轮验收收据](artifacts/demo_recheck_20261201/summary.json)。这次没有重新运行神经网络。
- `evaluate_ground_truth.py` 已在实验电脑完成 **20 帧真实 KITTI 真值诊断**：全图、原框、A/B/C、共同区域、C 剔除区域的像素误差与覆盖率均已保存；保留旧 GT<192 口径。[真实运行报告](artifacts/stage_c_gt/RESULTS.md) · [运行清单](artifacts/stage_c_gt/run_manifest.json)。没有新模型推理，10 项测试通过。
- 本轮全图 Bad-3 **4.920495%**、本地 D1 **4.778486%**；存在 2 个非正预测，依新评价器策略，全图 EPE 为 `null`。不能用历史 EPE 替换。A/B/C 各自支持上的区域 EPE 为 **1.759 / 1.592 / 0.978 px**，同时 GT 覆盖率为 **100 / 76.73 / 65.59%**，不等同于目标深度精度改善。
- 历史 `artifacts/script_metrics.json` 是旧脚本指标，不能当作新评价器的运行结果。完整论文指标、目标深度精度和第二模型对比尚未完成；不为演示验收额外安排这些研究任务。
- 当前实验电脑可用 CPU 或单张 L40，实际驱动、显存与 PyTorch 环境需现场检查。历史 manifest 的 CPU 结果和历史硬件记录照原样保留。

## 实验电脑下一步执行顺序

先保存实验电脑未提交工作，使用普通拉取；不要 reset 或强制覆盖。本轮只需旧预测和 KITTI 真值，不需要 GPU 或新推理。

```bash
git status --short
git pull --ff-only
python -m pip install numpy Pillow
python -m unittest discover -s tests -v
python verify_demo.py --output artifacts/demo_recheck_experiment/summary.json
```

若已有 `data/samples20/manifest.json` 和对应真值，可直接运行下一条；若只有完整的 `data/training/`，先运行 `prepare_samples.py --source data/training --output data/samples20 --limit 20`。不要覆盖已有样本目录；输入哈希必须与冻结 manifest 对应。

```bash
python evaluate_ground_truth.py --samples data/samples20 --predictions artifacts/stage_b_predictions --rois rois.json --output artifacts/stage_c_gt
```

验收文件为 `summary.json`、`per_frame.csv`、`per_region.csv`。输出目录必须为空，后续重跑使用新目录。Bad-3 是绝对误差 >3px；本地 D1 诊断要求绝对误差 >3px **且**相对误差 >5%。这不是 KITTI 官方榜单复现。各规则保留的像素不同，必须同时看覆盖率；同一预测在共同像素上的误差相同，不能解释成规则改善了模型精度。

实验电脑本轮实际通过 `--samples ../igev-kitti-roi-study/data/samples20` 复用另一工作目录的数据，详情见运行清单；无需复制或上传原始数据。汇总说明可用 `python summarize_gt_run.py --run artifacts/stage_c_gt` 生成。

## 两台电脑通过 GitHub 协作

结果写入新目录后只添加明确文件：

```bash
git add artifacts/stage_c_gt/summary.json artifacts/stage_c_gt/per_frame.csv artifacts/stage_c_gt/per_region.csv
git commit -m "Record pixel ground-truth diagnosis of frozen predictions"
git push origin main
```

没有数据或运行失败时保留真实失败信息，不提交假完成结果。原图、真值、权重、私人研究规划、同门材料和凭据不上传本公开仓库。网络失败则保留本地提交和增量 bundle，恢复后普通推送。
