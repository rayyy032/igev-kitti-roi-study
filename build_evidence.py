"""Produce numerical evidence, local-only input previews, and the measured report."""
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    artifacts = ROOT / 'artifacts'
    a = json.loads((artifacts / 'stage_a/manifest.json').read_text(encoding='utf-8'))
    b = json.loads((artifacts / 'stage_b_predictions/manifest.json').read_text(encoding='utf-8'))
    agg = json.loads((artifacts / 'aggregation/summary.json').read_text(encoding='utf-8'))
    previews = artifacts / 'input_previews'
    previews.mkdir(exist_ok=True)
    probes, consistency = [], []
    for output in a['outputs']:
        sample_id = output['id']
        pred = np.load(artifacts / 'stage_a' / f'{sample_id}.npy', allow_pickle=False)
        repeated = np.load(artifacts / 'stage_b_predictions' / f'{sample_id}.npy', allow_pickle=False)
        if pred.shape != repeated.shape:
            raise ValueError('Repeated inference changed shape')
        difference = np.abs(pred-repeated)
        consistency.append({'sample': sample_id, 'max_absolute_difference_px': float(np.max(difference)),
                            'mean_absolute_difference_px': float(np.mean(difference)),
                            'p99_absolute_difference_px': float(np.percentile(difference, 99))})
        y, x = pred.shape[0]//2, pred.shape[1]//2
        probes.append({'sample': sample_id, 'probe_xy': [x, y], 'disparity_px': float(pred[y, x]),
                       'center_3x3_px': pred[y-1:y+2, x-1:x+2].tolist()})
        image = cv2.imread(str(ROOT / 'data/samples5' / sample_id / 'im0.png'))
        disparity = cv2.applyColorMap(np.uint8(np.clip(pred/192, 0, 1)*255), cv2.COLORMAP_TURBO)
        cv2.circle(image, (x, y), 6, (0, 255, 255), 2)
        cv2.circle(disparity, (x, y), 6, (0, 255, 255), 2)
        strip = np.full((40, image.shape[1]*2, 3), 30, dtype=np.uint8)
        text = f'{sample_id}: input / fixed-scale disparity | probe ({x}, {y}) = {pred[y,x]:.6f} px'
        cv2.putText(strip, text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 1)
        cv2.imwrite(str(previews / f'{sample_id}.png'), np.vstack([strip, np.hstack([image, disparity])]))
    (artifacts / 'stage_a/numeric_probes.json').write_text(json.dumps(probes, indent=2), encoding='utf-8')
    checks = {'stage_a': {'count': len(a['outputs']), 'all_finite': all(r['finite'] for r in a['outputs'])},
              'stage_b': {'count': len(b['outputs']), 'all_finite': all(r['finite'] for r in b['outputs'])},
              'same_upstream': a['upstream_commit'] == b['upstream_commit'],
              'same_checkpoint': a['checkpoint_sha256'] == b['checkpoint_sha256'],
              'same_precision': a['precision'] == b['precision'],
              'same_iterations': a['valid_iters'] == b['valid_iters'] == 32,
              'repeated_first5': consistency,
              'rois_sha256': hashlib.sha256((ROOT / 'rois.json').read_bytes()).hexdigest()}
    if not all(checks[key] for key in ['same_upstream', 'same_checkpoint', 'same_precision', 'same_iterations']):
        raise ValueError('Baseline changed between stages')
    (artifacts / 'validation.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    table = list(csv.DictReader((artifacts / 'aggregation/comparison.csv').open(encoding='utf-8-sig')))
    full_rows = list(csv.DictReader((artifacts / 'aggregation/regions.csv').open(encoding='utf-8-sig')))
    table_text = '| 区域 | A 中位数 px | B 中位数 px | C 中位数 px | C/B 保留率 % |\n|---|---:|---:|---:|---:|\n'
    for row in table:
        table_text += f'| {row["region_id"]} | {float(row["A_median_px"]):.3f} | {float(row["B_median_px"]):.3f} | {float(row["C_median_px"]):.3f} | {float(row["C_retained_B_percent"]):.2f} |\n'
    case_text = ''
    by_id = {r['region_id']: r for r in table}
    for case in agg['case_region_ids']:
        row = by_id[case]
        case_text += f'### {case}（{row["frame"]}）\n\n人工框备注：{row["note"]}。A/B/C 中位数极差 {float(row["median_range_px"]):.3f} px；C 相对 B 保留 {float(row["C_retained_B_percent"]):.2f}%。\n\n![差异案例 {case}](artifacts/aggregation/case_{case}.png)\n\n'
    retention = {rule: np.median([float(r['retention_original_area_percent']) for r in full_rows if r['rule'] == rule]) for rule in 'ABC'}
    sensitivity = [{'true_disparity_px': d, 'underestimated_disparity_px': d-.5,
                    'relative_depth_overestimate_percent': 100*.5/(d-.5)} for d in [4,8,16,32]]
    (artifacts / 'sensitivity.json').write_text(json.dumps(sensitivity, indent=2), encoding='utf-8')
    report = f'''# IGEV-Stereo 固定基线与区域视差聚合对照

## 阶段 A：流程证据

**完成基线推理流程搭建，未与论文数值做对比。**

官方提交 `{a['upstream_commit']}`，SceneFlow 权重 SHA-256 `{a['checkpoint_sha256']}`。固定 32 次迭代、float32、原始尺寸，不训练。前 5 对样本均保存 PNG 和 NPY，所有输出尺寸匹配输入且无 NaN/Inf，数值探针见 `artifacts/stage_a/numeric_probes.json`。输入—视差—数值对照图在本地 `artifacts/input_previews/`，为避免转发原数据，不上传该目录。

本机使用 CPU：Python {a['python']}、PyTorch {a['torch']}、timm {a['package_versions']['timm']}，{a['threads']} 个计算线程。CUDA 运行时为 null，未做 GPU 推理或 GPU 速度结论。推理通过外部 IO/设备适配器调用未修改的官方 demo，跳过随后会被完整 checkpoint 覆盖的 ImageNet 初始化。上游严格加载整个 SceneFlow state_dict，包括骨干。与作者 CUDA 环境不同，完整适配项见 manifest。

阶段 B 的前 5 对又独立推理一次，与阶段 A 的最大像素差为 {max(r['max_absolute_difference_px'] for r in consistency):.8f} px。重复运行并非逐像素完全一致；本次未强制启用确定性算子。逐图最大值、平均值和 P99 差异完整保存在 validation.json。A/B/C 始终复用同一份阶段 B NPY，因此本次规则对照不混入重复推理差异，也不保证跨硬件完全一致。

## 阶段 B：区域聚合对照

**固定模型与权重，仅在人工目标区域内比较三种聚合规则对异常视差的鲁棒性。**

20 对训练子集，每张人工框选一个车辆，共 20 个区域。A 取全框正有限视差中位数；B 取中心 80% 宽高区域中位数；C 在 B 中按 `2.5×原始MAD` 剔除后取中位数，MAD=0 则回退 B。中心像素尺寸向下取整、每轴至少为 1。保留率的主分母是原框全部像素（包括无效像素），另存有效值分母。完整算法和边界见 [冻结协议](EXPERIMENT_PROTOCOL.md)。

### 观察到的变化

- A/B/C 的空区域数分别为 {agg['empty_regions_by_rule']['A']} / {agg['empty_regions_by_rule']['B']} / {agg['empty_regions_by_rule']['C']}。
- 每个区域三组中位数的极差，其中位数为 **{agg['median_of_ABC_range_px']:.3f} px**，最大为 **{agg['max_ABC_range_px']:.3f} px**。
- 各规则相对原框总像素的保留率，其中位数为 A **{retention['A']:.2f}%**、B **{retention['B']:.2f}%**、C **{retention['C']:.2f}%**。
- C 相比 B 改变中位数的区域有 {agg['regions_C_median_changed_from_B']}/20 个；改变幅度与是否正确必须分开看。

这些观察仅说明区域选择和筛选规则会影响输出。真实目标可能包含多个深度、斜面、遮挡物；中位数偏移、分布收窄或剔除率增加不等于精度提升。本实验没有独立目标距离真值，也没有像素级目标掩码，不能验证被删的是异常值还是真实目标表面。

![总体对照](artifacts/aggregation/overview.png)

### 全部区域对照

{table_text}

每个规则的像素数、保留率、中位数、P05/P95、IQR、空区域和回退记录见 [regions.csv](artifacts/aggregation/regions.csv)。

## 五个差异/风险案例

选择规则为：A/B/C 中位数差异最大的前三个区域，加 C 剔除比例最高的前两个区域，去重后按标注顺序补足。图中灰色为仅 A 使用的边缘像素，橙色为 C 剔除的 B 像素，绿色为 C 保留的像素。右图使用共同直方图分箱，各规则单独归一化为概率密度。

这些是用于检查边缘、遮挡和筛选行为的案例，**没有真值证明它们是算法失败样本**。白色车身等区域只按外观备注，未计算纹理指标或建立“低纹理导致错误”的因果关系。

{case_text}
## 理论敏感性（不是实测距离误差）

`Z=fB/d`，`|∂Z/∂d|=fB/d²`。若视差低估 0.5px，则距离相对高估 `0.5/(d-0.5)`；d=4px 时 **14.29%**，d=32px 时 **1.59%**。这个精确有限扰动例子表明远距小视差区域更敏感，但不代表本实验存在 0.5px 误差或测得上述距离误差。本阶段没有距离换算。

## 可选的脚本口径检查

`artifacts/script_metrics.json` 只用于检查预测与 KITTI 像素真值的基本对应关系，指标名严格为**脚本口径 Bad-3**。绝对视差误差 `>3px`，真值掩码 `0<d_gt<192`，不含 5% 相对误差条件，不能写成官方 D1-all 或与榜单直接比较。也不是车辆目标距离误差。EPE 采用图均值的均值，Bad-3 按有效真值像素汇总；完整逐图记录保存在 JSON。

## 汇报边界

这是 20 对训练集子集上的流程验证和探索性分布分析，不是论文数值复现、独立测试、方法贡献或车辆控制结果。人工框不冒充自动检测；不报告没有真值支撑的距离误差或精度提升。

本目录可复算 A/B/C 聚合结果，无需重新推理或再次下载 KITTI，命令见 README。原始图像、真值和权重不上传 GitHub；上游源码不改动、不另行打包，仅引用固定提交。
'''
    (ROOT / 'REPORT.md').write_text(report, encoding='utf-8')
    print(json.dumps({'validation': checks, 'retention_median_original_area_percent': retention}, indent=2))


if __name__ == '__main__':
    main()
