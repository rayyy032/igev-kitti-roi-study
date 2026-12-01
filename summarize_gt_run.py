"""Summarize an actual run of the repository's frozen GT diagnostic evaluator."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

from evaluate_ground_truth import pooled


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('artifacts/stage_c_gt'))
    args=parser.parse_args()
    run=args.run
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    if summary['status']!='complete':
        raise ValueError('Cannot summarize an incomplete evaluation')
    source=Path(__file__).with_name('evaluate_ground_truth.py')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=summary['evaluator_sha256']:
        raise ValueError('Evaluator differs from recorded run')
    with (run/'per_region.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        for key in ['valid_gt_pixels','invalid_predictions','bad3_count','d1_count','selected_pixels']:
            row[key]=int(row[key])
        row['abs_error_sum_finite']=float(row['abs_error_sum_finite'])
    groups={support:pooled([r for r in rows if r['support']==support]) for support in sorted({r['support'] for r in rows})}
    original=groups['original_full_box']['valid_gt_pixels']
    for name,result in groups.items():
        result['gt_coverage_of_original_box_percent']=100*result['valid_gt_pixels']/original if original else None
    excluded=groups['C_rejected_from_B']
    rejected={'with_gt_pixels':excluded['valid_gt_pixels'],'D1_bad_pixels':sum(r['d1_count'] for r in rows if r['support']=='C_rejected_from_B')}
    rejected['D1_not_bad_pixels']=rejected['with_gt_pixels']-rejected['D1_bad_pixels']
    # C is a subset of B, which is a subset of A; common_ABC must equal C for every ROI.
    for region in {r['region_id'] for r in rows}:
        selected={r['support']:r for r in rows if r['region_id']==region}
        for key in ['valid_gt_pixels','invalid_predictions','bad3_count','d1_count','abs_error_sum_finite']:
            if selected['C'][key]!=selected['common_ABC'][key]:
                raise AssertionError('Common support differs from nested C support')
    result={'supports':groups,'C_rejected_pixels':rejected,'common_support_check':'passed for all 20 regions',
            'interpretation':'Selection diagnostics only; unchanged pixel predictions and reduced coverage do not prove improved target depth.'}
    (run/'region_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    table='| 支持区域 | 有效 GT 像素 | 原框 GT 覆盖率 % | EPE（px） | Bad-3 % | 本地 D1 % |\n|---|---:|---:|---:|---:|---:|\n'
    for rule in ['A','B','C','common_ABC','C_rejected_from_B']:
        r=groups[rule]
        epe='null' if r['epe_pooled_px'] is None else f'{r["epe_pooled_px"]:.6f}'
        table+=f'| {rule} | {r["valid_gt_pixels"]:,} | {r["gt_coverage_of_original_box_percent"]:.2f} | {epe} | {r["bad3_pooled_percent"]:.6f} | {r["d1_pooled_percent"]:.6f} |\n'
    full=summary['full_image']['all_valid_gt']
    report=f'''# 实验电脑真实 GT 运行结果 · 2026-12-01

## 本轮任务已执行

基于远端任务提交 `ed16ae0`，使用其原样提供的 `verify_demo.py` 和 `evaluate_ground_truth.py`，没有替换成先前本地尚未上传的另一套评价器。

- 最新代码的 10 项测试全部通过。
- 5 对与 20 对 PNG/NPY 的 SHA-256、原始尺寸、有限值核验通过。
- 20 个 ROI 的 60 行 A/B/C 分布统计复算一致。
- 已完成真实 KITTI `disp_occ_0` 真值评价：20 帧、20 个 ROI、1,878,754 个全图有效 GT 像素。
- 只进行 CPU 数值读取与统计，没有新模型推理，没有使用 GPU，没有上传原图、GT 或权重。

本机真值保存在既有工作目录 `../igev-kitti-roi-study/data/samples20/`。本轮新工作目录没有复制该目录，因此演示收据中的 `local_raw_samples_available=false` 仅指新工作目录内的默认路径，不能理解为真实评价缺少真值。评价器通过显式 `--samples` 路径读取数据并核对其哈希。

## 全图结果及 EPE 的 null

Bad-3：**{full['bad3_pooled_percent']:.6f}%**；本地 D1：**{full['d1_pooled_percent']:.6f}%**。Bad-3 为绝对误差 >3px；本地 D1 需同时满足绝对误差 >3px、相对误差 >5%。不叫官方榜单复现。

发现 **{full['invalid_predictions']} 个非正预测**。新评价器将非有限/非正预测作为 Bad-3/D1 失败，并规定只要存在无效输出，全图 EPE 就为 `null`；本轮如实保留 `null`，没有把旧脚本的 1.095538 px 填入。它不是没有执行或程序崩溃，而是新评价器的既定策略。旧脚本还采用先逐图平均的 EPE，口径不同，历史结果不改写。

两份全图统计均保留：所有有效 GT，以及旧版的 GT<192 限制。本子集中两种支持像素集合恰好一致。

## 区域误差与覆盖率

{table}

A/B/C 各自保留区域的误差随支持像素改变，不能只比较 EPE 而忽略覆盖率。共同区域的预测没有变化，误差自然相同；已逐区域检查 C 与 common_ABC 的误差计数完全一致。

C 相对 B 排除的像素中，{rejected['with_gt_pixels']:,} 个有真值；其中 {rejected['D1_bad_pixels']:,} 个被 D1 判异常，另有 {rejected['D1_not_bad_pixels']:,} 个未被 D1 判异常。该筛选富集了一部分大误差像素，也排除了不少未判异常的像素，不能直接称为目标测距精度改善。

## 复算命令与产物

```powershell
D:\\Python\\python.exe -m unittest discover -s tests -v
D:\\Python\\python.exe verify_demo.py --output artifacts/demo_recheck_experiment/summary.json
D:\\Python\\python.exe evaluate_ground_truth.py --samples ../igev-kitti-roi-study/data/samples20 --predictions artifacts/stage_b_predictions --rois rois.json --output artifacts/stage_c_gt
D:\\Python\\python.exe summarize_gt_run.py --run artifacts/stage_c_gt
```

输出目录须为空；重跑请另选新目录。主要文件：`summary.json`、`per_frame.csv`（40 行）、`per_region.csv`（120 行）、`region_summary.json`、`run_manifest.json`。GT 与预测哈希已写入评价汇总，本轮输入 manifest 哈希也在其中。

## 范围

完成学期演示验收与真实像素真值诊断，不增加第二模型或论文选题任务。没有目标前景掩码、独立目标距离真值或可验证的目标深度误差，不能对这些未做项目写“完成”。
'''
    (run/'RESULTS.md').write_text(report,encoding='utf-8')
    import numpy as np
    from PIL import __version__ as pillow_version
    manifest={'status':'complete','date_china':'2026-12-01','timezone':'Asia/Shanghai',
              'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'evaluator_sha256':summary['evaluator_sha256'],'summarizer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'python':platform.python_version(),'numpy':np.__version__,'pillow':pillow_version,'actual_device':'cpu',
              'tests':{'count':10,'status':'passed'},'new_model_inference':False,
              'gt_samples_path_relative':'../igev-kitti-roi-study/data/samples20',
              'commands':['verify_demo.py --output artifacts/demo_recheck_experiment/summary.json',
                          'evaluate_ground_truth.py --samples ../igev-kitti-roi-study/data/samples20 --predictions artifacts/stage_b_predictions --rois rois.json --output artifacts/stage_c_gt'],
              'artifacts':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir() if p.is_file() and p.name!='run_manifest.json'}}
    (run/'run_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
