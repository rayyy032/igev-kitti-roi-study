# IGEV-Stereo：KITTI 区域视差聚合流程验证

阶段 A/B 固定 **IGEV-Stereo（CVPR 2023）+ SceneFlow 权重 + 32 次迭代**，不训练、不改结构，只比较人工车辆区域内 A/B/C 三种视差聚合规则。这是训练集子集上的探索性分析，不是论文数值复现或新方法精度结论。

**长期目标：围绕双目目标测距形成有真值验证、可复算的研究结果，为论文与铁路领车课题提供依据。当前最优先的下一步是补齐真值评价，不是重新跑一遍已有的 20 对推理。**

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
python -m pip install numpy matplotlib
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

规划核对日期：**2026-12-01**；以初始证据提交 `a69678e` 为基准。本节是后续工作安排，不改变 [阶段 A/B 冻结协议](EXPERIMENT_PROTOCOL.md)，未完成项不记作已有成果。

### 已经有的证据

| 内容 | 仓库证据 | 当前结论 |
|---|---|---|
| 5 对推理 | `artifacts/stage_a/manifest.json` | 原始尺寸、32 次迭代、CPU/float32，流程完成 |
| 20 对推理 | `artifacts/stage_b_predictions/manifest.json` | 可以直接复用数值 NPY，无需再次推理 |
| 20 个车辆框、A/B/C 共 60 行统计 | `rois.json`、`artifacts/aggregation/` | 规则改变输出，但尚不知哪种更准确 |
| 像素真值流程检查 | `artifacts/script_metrics.json` | 20 对 EPE（图均值的均值）为 **1.095538 px**；脚本 Bad-3（像素汇总）为 **4.920495%** |
| 复算测试与汇报 | `tests/`、`REPORT.md`、PPT | 可复算区域统计，已有阶段汇报材料 |

上述 EPE/Bad-3 使用 `0<d_gt<192`，不含官方 D1 的相对误差条件；这是已有 JSON 中的结果，不是本次重新计算的真值指标。

**当前尚缺：**目标前景掩码与固定的目标真值定义、配套标定解析、目标深度误差、独立验证样例、方法新颖性核查。现有五个差异案例不能直接当成已证实的失败案例。

记录中的实际推理设备是 CPU。`artifacts/hardware.json` 记录的物理 GPU 是 RTX 500 Ada Laptop、约 4GB，不能把聊天里讨论的 RTX 4050 当作已经完成的设备实验。后续以实验电脑实际检查结果为准。

### 论文要回答的问题

候选问题：**在目标边界、背景混入和小视差条件下，怎样得到误差更小、可信程度可评价的目标深度？**

先检验两项假设：H1，A/B/C 的输出差异是否对应真实误差差异；H2，改善是否依赖距离、目标大小、前景占比和被筛除像素比例。假设不成立同样记录，不预设 C 最好。

A/B/C 是简单对照组，不预先认定为论文创新。后续方法要在已有置信度、区域聚合、遮挡处理研究中核对区别，再决定是设计轻量模块还是继续使用后处理。1 月 27 日的阶段汇报与论文投稿成熟度分别判断。

### 按依赖推进的实验路线

| 优先级 | 工作 | 输入与实施 | 验收产物 | 是否需要重新推理 |
|---|---|---|---|---|
| P0 | 补充像素真值诊断 | 现有 20 对 NPY、原始视差真值、A/B/C 掩码 | 全图与 ROI 的 EPE、Bad-3、D1 定义、共同区域/各自保留区域误差、覆盖率、逐图明细 | 不需要 |
| P1 | 固定目标参考并评价 | 原图、人工前景掩码、有效视差真值；随后加入每帧标定 | 目标视差误差；有标定后给目标轴向深度误差、改善/退化/失败数 | 不需要 |
| P2 | 扩展并冻结验证集 | 开发用前 20 对；新样例按固定种子抽样、与开发图像分离 | 样本清单、标注协议、冻结参数、独立验证结果 | 只推理新增图像 |
| P3 | 检验候选改进 | 在开发集设计规则，保持验证集不参与调参 | 简单基线、已有相关方法、候选方法、消融和失败分析 | 优先复用已有 NPY |
| P4 | 验证模型与场景适用性 | 第二个立体匹配模型；铁路数据可用时另设场景验证 | 跨模型结果、训练数据说明、运行开销、铁路适用范围 | 第二模型或新增场景需要 |

P0/P1 完成前不优先扩跑 200 对，不先增加第二模型或从头训练。关键问题是补齐评价依据，而不是增加视差图数量。

### P0 真值诊断的具体要求（待实现）

1. 保留原有 `evaluate_predictions.py` 及已有结果，新增独立评价入口，例如 `evaluate_ground_truth.py`；此文件目前尚未实现。统一计算全图有效 GT 指标，同时保留旧脚本口径以便追溯。
2. 将 EPE、Bad-3 与 D1 分开命名；D1 以官方 devkit 的异常判定为准。记录是否限制 GT 视差小于 192、是否使用遮挡区域，以及图平均/像素汇总方式。统一口径结果不直接等同于官方测试榜单。
3. 在原框内对 A/B/C 各自保留、且有有效 GT 的像素计算误差；另报告共同支持区域误差及保留率。三种规则没有改变像素预测，共同像素上的 EPE 应一致；它用于检查实现与样本选择，不是聚合方法提升的证据。
4. 利用 GT 判断 C 排除的像素是否误差较大，同时检查是否排除了原本正确的像素。以像素误差诊断筛选行为，暂不将其解释为目标距离改善。
5. 无真值像素、空区域、非有限预测与无效输出单独统计，不静默删除。测试覆盖真值 PNG 的 1/256 解码、掩码、阈值、汇总与失败处理。
6. 输出 `artifacts/stage_c_gt/` 下的 `summary.json`、`per_frame.csv`、`per_region.csv`、配置与运行清单；计划目录目前不存在。

### P1 目标真值与距离定义（待实现）

- 对现有 20 个框补充原始尺寸前景掩码，区分目标可见表面与背景。掩码根据原图标注，不能根据哪个方法预测更准来调整。
- 所有规则使用**同一目标、同一前景掩码、同一份有效 GT**得到的参考值，不能 A/B/C 每裁一次框就重新定义一次目标真值。GT 支持数量与覆盖率一并记录，支持不足的目标另列。
- 第一项指标是代表视差相对于目标前景 GT 视差中位数的误差，不依赖标定。它描述目标区域视差估计，不冒充独立测距仪真值。
- 加入配套标定后，定义目标参考为“可见表面轴向深度的中位数”。从每个有效 GT 像素按标定重投影得到深度后再求参考；不要混用目标中心、最近表面、欧氏距离和控制所需停车距离。
- 三种策略分别将预测代表视差按相同标定转换为轴向深度。解析对应帧左右投影矩阵/重投影关系，核对单位、主点偏移与视差符号；图像缩放时同步处理视差尺度和内参。不要用一个估计焦距与基线套所有图像。
- 记录深度 MAE、相对误差、中位数和 P90、距离高估的误差、有效输出率，以及每个目标相对 A 改善或退化的情况。比较相同目标集合，并单列拒绝/失败结果，避免仅靠删掉困难目标提高指标。
- 计划产物为 `artifacts/stage_d_depth/` 的目标明细、汇总、分组图及标注/标定来源与校验值；该目录及评价程序目前尚未实现。

### P2 以后怎样形成论文证据

- 现有前 20 对已经看过，用作开发与问题分析；不再包装成独立测试。新增验证按图像/场景划分，记录种子（拟用 20261201）、编号及选取规则。先做约 50 个合格目标，具体图像数量由 GT 支持和标注情况确定，不凭预测好坏选样。
- 前景标注规则、GT 最低支持要求、裁剪比例、MAD 阈值和拒绝规则在开发集确定，然后冻结。验证集不再调参；若改变规则，注明验证集已参与开发并使用新的保留集复验。
- 根据 GT 距离、目标面积、前景占比做分组；小样本组报告数量。按图像聚合或重采样估计差异的不确定性，不能把同一物体的大量像素当作大量独立目标。
- 样本扩展到 200 对前，需扩展当前 `prepare_samples.py`：**现有 `--limit` 只接受 1–20，且只选前 N 对，不支持随机划分、断点续跑或 `--limit 200`。**这些能力待编码和验证，不能直接套用不存在的参数。
- 候选方法需要与简单裁剪、中位数、MAD及与问题相关的已有方法比较，并做模块消融、耗时和覆盖率分析。差异不稳定时先检查误差定义与标注，不通过反复挑阈值制造改善。
- 第二模型 RT-MonSter++ 后做。记录预训练数据，KITTI 微调权重或训练数据不清晰的权重不能与 SceneFlow 权重结果直接解释为纯结构优劣或零样本泛化。新增模型另设环境与协议，不改写 A/B 的冻结条件。
- KITTI 支持道路场景的方法验证；铁路应用结论需要另有铁路双目数据及可信真值。先核对数据可用性和标定条件，再安排铁路实验。

### 阶段时间窗与完成判据

时间窗用于安排工作，状态只根据实际产物更新。

| 时间窗 | 重点与完成判据 |
|---|---|
| 12 月 1–7 日 | 先完成 P0，取得真值支持的误差诊断，查清已有差异案例谁更接近真值 |
| 12 月 8–20 日 | 完成 P1 和新增样本选择；获得第一张目标视差/深度对照表 |
| 12 月 21 日–1 月 10 日 | 冻结验证协议，检验候选方法、相关基线与消融；根据结果决定是否继续该方向 |
| 1 月 11–17 日 | 条件具备时做跨模型、铁路或补充样例验证；优先解决结果中的薄弱点 |
| 1 月 18–26 日 | 汇总图表、复现说明和 PPT，准备 1 月 27 日阶段汇报 |

**方向继续的依据：**明确、重复出现的问题；在未用于调参的目标上，相比简单方法改善仍成立；改善不只是减少输出覆盖率；能说明与已有工作的区别。未满足时保留基线与诊断成果，调整假设，不预先承诺投稿日期。

## 实验电脑下一步执行顺序

先同步本 README，再复用现有结果。以下命令均在项目根目录执行，适用于 PowerShell 或普通终端，不包含尚未实现的评价命令。

```bash
git status --short
git pull --ff-only
python -m pip install numpy matplotlib
python -m unittest discover -s tests -v
python aggregate_regions.py --predictions artifacts/stage_b_predictions --rois rois.json --output artifacts/aggregation_recomputed
```

- `git status` 如显示未提交修改，先提交自己明确要同步的文件，再拉取；不要覆盖本地实验。
- 最后一步只复算 A/B/C 分布，不计算目标误差；原始阶段 B 结果保留。
- 确认实验电脑仍有 `data/training/disp_occ_0/`，以及 `data/samples20/manifest.json`；P0 使用现有真值和预测，不要求 GPU。若样本目录缺失而原始数据完整，可执行：

```bash
python prepare_samples.py --source data/training --output data/samples20 --limit 20
```

- 后续代码实现顺序为：真值评价与测试 → 前景标注/标定解析与目标评价 → 扩展样本清单 → 候选方法。**本次只更新规划与交接说明，没有实现新的评价脚本或运行新的模型实验。**
- 若以后需要新增推理，先检查实际设备：

```bash
nvidia-smi
python -c "import torch; print('torch=', torch.__version__); print('cuda_build=', torch.version.cuda); print('available=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

当前上传环境为 CPU 版 PyTorch。`--device cuda` 不能把 CPU 版 PyTorch 自动变成 CUDA 版；后续确需 GPU 时另配环境，先单对原尺寸、32 次迭代验证显存，不在旧协议下悄悄缩图或改变精度。无需为了本轮 P0/P1 先重配 GPU。

## 两台电脑通过 GitHub 协作

**GitHub 同时传递任务说明、代码和小型结果；原始数据与权重留在实验电脑。**工作电脑负责代码/分析/文档，实验电脑负责数据相关运行和必要推理。每轮使用固定版本，避免读到中途改动的结果。

### 每轮交接

1. 工作电脑把实现、测试与可执行命令提交到 GitHub；注明所需数据、运行命令、验收文件。任务按上面的 P0→P1→P2 推进，不根据聊天记忆跳步。
2. 实验电脑开始前 `git pull --ff-only`，记录 `git rev-parse HEAD`，按该提交运行；运行中不要再拉取代码。
3. 结果写入新的阶段/运行目录，保留 `summary.json`、CSV、日志、参数、设备、输入/预测哈希与代码提交。长任务失败也提交状态与错误日志，状态写 `failed`，不写成完成。
4. 实验电脑提交结果清单与小文件，工作电脑拉取后再分析、更新报告和下一轮指令。

命令示例（仅提交实际存在且检查过的文件）：

```bash
# 实验电脑：P0 真值评价程序实现且运行完成后，才有这个计划目录
git status --short
git add artifacts/stage_c_gt/
git diff --cached --stat
git commit -m "Record stage C ground-truth diagnostics"
git push origin main
```

上面 `stage_c_gt` 只是未来产物示例，不能现在执行后声称已完成。工作电脑更新规划/代码时同样只 `git add` 明确文件，不无差别添加整个工作目录。

### 同步什么、保留什么

| 内容 | 同步方式 |
|---|---|
| README、协议、脚本、测试、小型标注、配置 | 普通 Git 提交 |
| 每轮 JSON/CSV、脱敏运行日志、少量汇总图 | 普通 Git 提交，包含运行清单 |
| 已上传的 20 对 NPY/PNG | 作为冻结证据保留，不重复覆盖或复制进每轮结果 |
| 大规模新增预测、运行包 | 需要跨机时使用 GitHub Release 附件，并提交附件地址、SHA-256、样本清单及对应代码提交；上传成功后才记入清单 |
| KITTI 原图/真值、模型权重、原图输入预览 | 留在实验电脑，沿用现有忽略规则；不因跨机需求直接加入仓库 |

先传小型诊断表即可，工作电脑通常不必拿到全部新增 NPY。不能从本地确认的数据依赖，在 README/运行记录中明确说明。

### 避免两台电脑冲突

同一时段只由一台电脑向 `main` 提交；两台电脑不要同时编辑同一份 README 或结果文件。开始前拉取、结束后推送。推送若被拒绝，保留本地提交并处理远端新增提交，不使用强制推送。配置或阈值变更使用新运行目录和新协议版本，不覆盖已有 A/B 证据。

## 来源

- 模型与上游代码：[gangweiX/IGEV](https://github.com/gangweiX/IGEV/tree/4a3d937aab788b3ff3ed49b7b5c81340ab46a5eb)，上游采用 MIT 许可证。
- 论文：[Iterative Geometry Encoding Volume for Stereo Matching, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Xu_Iterative_Geometry_Encoding_Volume_for_Stereo_Matching_CVPR_2023_paper.pdf)。
- 数据：[Object Scene Flow for Autonomous Vehicles, CVPR 2015 / KITTI Stereo 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)。
