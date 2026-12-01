# 研一一作选题与实验机交接

2026 年 12 月 1 日 · 探索计划

## 当前决定

**先验证低空无人机城市场景分割的标注复核。** 问题是，在只能复查 5% 图像面积时，如何多找出值得修订的区域，以及有限修订能否提高实际分割精度。优先验证它，是因为同一批图有原版和人工修订后的同类标注，可以先用 CPU 核查研究信号，再决定是否投入单张 L40。以三天为数据阶段的时间预算。数据拿不到、同类标注难以可靠配对，或修订集中在单一序列和轻微边缘变化时，转入双目备选。

另一个窗口已在本地分支 `research/uav-label-review` 做好提交 `bfade3c`，包括实验计划、双标签比较脚本、依赖和文献检索脚本。本机已用合成标签验证统计、零差异序列、网格边缘和异常颜色处理。真数据、模型训练和论文假设仍待验证。原来的 IGEV 项目有 20 帧 CPU/float32 预测和 20 个车辆框，三种聚合规则视差极差中位数为 0.843 px，最大值为 7.453 px。复跑四项单元测试通过。旧资产可以支持 1 月组会和备选，但这批车框目前缺少目标级距离真值。

给导师的表述可以直接用这段。

> 我想先做移动平台视觉感知中的训练数据质量，用低空无人机的公开数据验证一个具体问题：限定复查面积时，能不能优先找出会影响分割结果的标注区域。我先用同图两版标注做 CPU 验证，结果成立再用单卡跑一个轻量模型。双目结果作为原课题阶段汇报保留。后续若领车要用语义分割，可复用标注复核协议。这个研一子题能否在组里走，能否与专业实践关联，请您帮我定一下。

这条线与组内无人机共享图像感知对象，交付是复核排序和分割验证，和同门的意图识别、路径规划、空中操作策略各有独立问题。对领车可迁移的是数据验收流程，暂时没有铁路验证。实习中的编码器实验经验可用于小模型对照，实验只使用公开数据和权重。若导师要求首篇直接支撑领车测距，采用双目备选。

## 三个候选的证据和取舍

### 1. 低空无人机语义分割中的标注复核优先级

**研究问题。** 区分轻微边界变化、类别改判和成片漏标后，在相同复查面积下，跨视野一致的预测与旧标签分歧，能否比边界密度和单尺度置信度更有效地定位可靠修订？只替换命中的区域后，独立修订版上的 mIoU 有没有增益？

**数据和方法。** UAVid 原版和 UAVid+ 是相同 RGB 的两个八类版本，官方按序列划分训练、验证、测试，分别为 200、70、150 帧。UAVid++ 扩展为十一类，容易混入类别变化，首轮用八类版本。原版从 UAVid 官网取，修订版入口需 Hugging Face 登录并接受 CC BY-NC-SA 4.0，数据卡给出目录和色表。本机已核对色表及目录说明，尚未下载真数据。首轮只取标签档和用于目检的 RGB，避免下载包含大模型权重的全部内容。SegFormer-B0 可从 NVIDIA 的公开 MiT-B0 权重起步，配八类头、同一预处理和训练步数。作者的修订版训练权重只可用于论文复现，复核排序必须使用未见修订标签的模型。 [数据卡](https://huggingface.co/datasets/vivianchiciudean/uavidplusplus) · [UAVid 官网](https://uavid.nl/) · [基线权重](https://huggingface.co/nvidia/mit-b0) · [模型文档](https://huggingface.co/docs/transformers/en/model_doc/segformer)

**已有工作与可争取的贡献。** UAVid++ 已发表于 IEEE TGRS 2026，作者比较了全量修订前后的模型表现。其数据卡的不同版本成绩用各自版本训练及测试。我们应固定同一修订版评估，比较在不同复查策略下训练的模型，避免训练标签和评分标签同时改变。WACV 2023 已验证用网络不确定度发现分割错误，ICML 2024 研究了主动选区纠标，AAAI 2026 A²LC 已结合主动选择和自动纠标。本题需要证明同图两套真实标注下的等预算收益，单独加入多尺度或模型置信度不足以形成贡献。 [UAVid++ 项目与正式论文](https://github.com/vivichiciudean/uavidplusplus) · [WACV](https://openaccess.thecvf.com/content/WACV2023/html/Rottmann_Automated_Detection_of_Label_Errors_in_Semantic_Segmentation_Datasets_via_WACV_2023_paper.html) · [ICML](https://proceedings.mlr.press/v235/kim24g.html) · [AAAI](https://arxiv.org/abs/2506.11599)

**投入和去留。** 先做 CPU E0。只有 5% 面积下理想排序比旧标注边界密度多找回至少约 5 个百分点，且样本显示可辨认的实质修订，才开训练。后续以单张 L40 做整序列交叉预测，SegFormer-B0、512 原生裁剪、AMP、batch 4 起跑，记录前 100 步显存与耗时。固定同一预算，比较随机、边界密度、单尺度熵、旧类概率及同算力翻转对照。跨视野方法在开发集应比最强简单对照多找回约 3 个百分点，且多数可评序列同向，才投入局部替换验证。门槛为时间投入约定，结果以逐序列数据和配对区间为准。固定区域面积只能说明复查覆盖量。若要声称节省人工时间，需实际计时。投稿范围可核对 IEEE JSTARS 的应用航拍遥感方向或 Machine Vision and Applications 的机器视觉应用方向。根据效果、费用与校内要求再定稿件去处。 [JSTARS](https://www.grss-ieee.org/publications/jstars-information-for-authors/) · [MVA](https://link.springer.com/journal/138/aims-and-scope)

### 2. 双目车辆测距的目标级错误识别

**研究问题。** 给定同一车辆框和冻结视差，挑出误差最大的车辆是否能比框大小、中位视差和 MAD 等简单排序更可靠？在保留 80% 车辆的条件下，比较米制绝对误差 P90，并报告整个风险与覆盖率曲线。先控制检测框误差，再以同一个轻量检测器的预测框检查实际接口。这是领车距离链路最直接的备选，和同门的意图识别、策略学习没有数据或任务重叠。

KITTI Stereo 2015 有 200 个训练场景、200 个测试场景。对应实例标签、逐图标定和视差可在公开训练部分对齐。官网提供约 314 MB 的语义及实例包，下载按官方账号条件办理，数据许可 CC BY-NC-SA 3.0。先用现有 20 帧核标定、配对和稀疏有效率，再开发并冻结其余场景的划分。参考量固定为车辆可见实例掩码内、有效真值像素的纵向深度中位数，报告每车有效率、距离段和被排除比例。评估沿用已有 IGEV 权重，在 L40 原尺寸 batch 1 跑冻结推理。第二匹配器采用 ICCV 2025 S²M² 的公开实现与权重，比较框内置信度，目标级评测脚本待补。 [KITTI 场景流](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php) · [实例标签](https://www.cvlibs.net/datasets/kitti/eval_instance_seg.php?benchmark=instanceSeg2015) · [S²M² 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Min_S2M2_Scalable_Stereo_Matching_Model_for_Reliable_Depth_Estimation_ICCV_2025_paper.html) · [S²M² 代码](https://github.com/junhong-3dv/s2m2)

Sensors 2026 已有中心缩框和中位数测距，S²M² 已提供像素置信度。应检验在相同距离分层和覆盖率下，目标级置信度能否提供额外信息，排除排序只会拒绝远车的解释。继续标准为独立场景中优于简单排序，且两种匹配器方向一致。若参考深度稀疏到只能保留近处大车，或跨匹配器收益消失，停止把它当论文。不把道路结论外推为铁路实测。跨模型实验证据充分后，MVA 的主题与实验要求相符。 [Sensors](https://www.mdpi.com/1424-8220/26/6/1988) · [MVA](https://link.springer.com/journal/138/aims-and-scope)

### 3. 铁路前视小行人检测的钢轨几何选块

**研究问题。** 同一检测器跑全图后只准额外看一块，钢轨几何能不能在相同区域面积和同等误检下，比中心裁剪、位置热图或候选密度找到更多小行人？与领车的关系是前视感知可直接向测距交付目标框，输入来自双目的一侧相机。

RAIL-BENCH Object 和 Rail 共享 2,500 张图，官方 1,500/500/500，测试真值隐藏，第二版钢轨线提供两轨配对的 `track_id`。它不定义实际所走进路。官方许可为学术非商业研究，禁止重新分发。已核对开放入口，尚未解包核数。可从 COCO 权重 YOLO11s 微调起步，用官评工具和 SAHI 作对照。先只数标注，按人框面积小于 30² 像素做探索子集，统计来源、拥挤忽略项和遮挡。若约 100 个可用小行人都难以凑齐，先停止训练。 [目标标注](https://www.mrt.kit.edu/railbench/object_detection) · [钢轨标注](https://www.mrt.kit.edu/railbench/track_detection) · [基准与条款](https://www.mrt.kit.edu/railbench/index) · [轻量基线](https://docs.ultralytics.com/models/yolo11/)

WACV 2024 已有补看重要小块，IEEE TIP 2025 的 ESOD 已有特征级选块，铁路事故预防已有钢轨感兴趣区。这里需要用强简单对照隔离钢轨信息的边际作用。用训练内按来源分组的探索集，在 L40、640、AMP、batch 4 微调起步，batch 1 测 P50/P95。先用标注轨线诊断理想收益，再换实际图像估计轨线，比较固定 FP/图时的召回、AP、净找回数及端到端耗时。若理想轨线也赢不了最强简单对照，停止。排在第三是因为还要实证小行人规模、轨线预测和固定构图基线，启动成本比另外两条高。真实铁路和速度对照若成立，可核对 IET Intelligent Transport Systems 的应用范围。 [WACV](https://openaccess.thecvf.com/content/WACV2024/html/Zhang_Patch-Based_Selection_and_Refinement_for_Early_Object_Detection_WACV_2024_paper.html) · [IEEE TIP](https://doi.org/10.1109/TIP.2024.3501853) · [铁路先例](https://bear-wangsx.github.io/files/publications/2023/%5BWang%202023%20TITS%5D%20Railway%20Accident%20Prevention%20System%20-%20Pilot.pdf) · [IET ITS](https://ietresearch.onlinelibrary.wiley.com/hub/journal/17519578/homepage/productinformation.html)

## 实验电脑先执行 E0

1. 准备 UAVid 和 UAVid+ 的八类标注。记录数据来源、压缩包名或版本、训练序列数和帧数。抽一条训练序列确认同名 RGB 与两版 mask 对应。分开解压到 `data/original` 和 `data/corrected`。把下面命令交给实验电脑的助手即可。
2. 每个版本的训练目录应包含 `seq*/Labels/*.png`。先试跑一条序列，再跑完整训练部分。查看两张 mask 叠加是否对齐。按序列汇总 1%、5%、10% 下的随机期望、边界基线和已知答案上限。5% 报总体与序列等权两种结果，零修订序列单列。
3. 从多个序列抽检至少 20 个差异区，记录可辨认的轮廓修正、类间改判、成片修订、位移和含糊案例。敏感性检查包括换网格对齐方式，及把旧边界附近约 2 像素的差异单独汇总。车辆动态/静态互换单列，对单帧难判断者抽查相邻帧。不能凭新版 mask 自证旧版错误。先公开汇总表和文字判断，修订像素明细仅进入评估端。
4. 回传 `audit.json`、差异分类计数、数据版号、运行耗时和所用命令。原图、标签和权重留在实验机。就此作一次去留判断，达到门槛再跑 L40。

```bash
python3 -m pip install -r requirements.txt
python3 audit.py --old data/original/uavid_train \
  --corrected data/corrected/uavid_train --out runs/e0-train
```

`audit.py` 当前输出全图与整块覆盖的修订像素数及逐序列预算统计。上面的第二网格、边界距离和抽检分类是后续诊断，不在当前命令中自动产出。两个版本的原目录和整序列划分应保留，避免相邻帧泄漏。源码包内 `PLAN.md` 有后续模型参数。

| 北京时间 | 计划与产物 |
| --- | --- |
| 12 月 1–3 日 | E0 和导师沟通。明确是否拿得到两套标注、是否值得用 GPU |
| 12 月 4–8 日 | E0 通过后做样本外旧标签预测。回传划分、首次显存和训练耗时、最强单尺度基线 |
| 12 月 9–14 日 | 只试跨视野一致性。按序列交付等面积对照、净找回修订像素、额外推理成本和失败样本 |
| 12 月下旬至 1 月 27 日 | 主线通过则验证替换 5% 标注后的 mIoU。组会保留 IGEV 证据，并给出无人机探索是否继续 |
| 2–4 月 | 固定方法和指标后补第二架构、多个种子、独立测试、强对照，争取 4 月形成一作稿 |
| 5–6 月 | 争取一作投稿，根据校企导师反馈核对署名、单位、成果关联和刊会条件 |

北航卓工学院细则要求创新成果与学位论文或实践成果紧密相关，且第一完成单位为北航或联培企业。关键领域可有补充要求。同门能调整题目的例子支持先沟通，具体认定由适用培养要求和导师判断。 [学院公开细则](https://ncee.buaa.edu.cn/info/1019/1402.htm)

## 双机同步

GitHub 上的探索分支暂不可用。本机实际推送遭遇 GitHub 域名解析失败，`gh` 的本地账号检查也显示凭据失效。压缩包中的增量 bundle 已在从现有 `main` 创建的检出中验证，可以在有权限和网络的环境中直接恢复原提交、再发布探索分支。已有 `main` 的 IGEV 文件均可照常继续用。E0 也可以直接从解压目录启动，无需等待远端。

```bash
# 在已检出现有 main 的 IGEV 仓库中执行。
git fetch /absolute/path/uav-label-review.bundle \
  refs/heads/research/uav-label-review:refs/heads/research/uav-label-review
git push origin refs/heads/research/uav-label-review:refs/heads/research/uav-label-review
```

Semantic Scholar API 域名本机无法解析，未完成授权 API 的引文扩展。正文依据官方数据页、作者仓库和正式论文。包内 `literature.py` 是可选检索程序，需要在可联网的环境配置本地环境变量。
