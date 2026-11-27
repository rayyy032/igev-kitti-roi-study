"""Create six report slides from completed experiment artifacts (requires python-pptx)."""
import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent


def main():
    artifacts = ROOT / 'artifacts'
    summary = json.loads((artifacts / 'aggregation/summary.json').read_text(encoding='utf-8'))
    manifest = json.loads((artifacts / 'stage_a/manifest.json').read_text(encoding='utf-8'))
    rows = {r['region_id']: r for r in csv.DictReader((artifacts / 'aggregation/comparison.csv').open(encoding='utf-8-sig'))}
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)

    def text(slide, content, x, y, w, h, size=22):
        frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        frame.word_wrap = True
        for i, line in enumerate(content.split('\n')):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = line
            p.font.name = 'Microsoft YaHei'
            p.font.size = Pt(size)
            p.font.color.rgb = RGBColor(30, 50, 65)
            p.space_after = Pt(12)

    def page(title):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor(248, 250, 252)
        text(slide, title, .55, .35, 12.2, .7, 30)
        text(slide, 'IGEV-Stereo · SceneFlow 权重 · 32 次迭代 · 原始尺寸 · CPU / float32', .55, 1.05, 12.2, .4, 13)
        text(slide, f'{len(deck.slides):02d}  |  训练子集流程验证与探索性分布分析  |  非论文数值复现', .55, 7.08, 12.2, .25, 10)
        return slide

    slide = page('固定基线，只研究区域视差聚合')
    text(slide, '研究问题：人工目标区域边缘与异常视差会不会改变区域聚合输出？\n固定项：IGEV-Stereo、SceneFlow 权重、32 次迭代、图像尺寸。\n唯一对照变量：A 全框中位数 / B 中心 80% 中位数 / C 在 B 上按 2.5×MAD 剔除。\n不训练、不改结构、不加入第二个模型；人工框不是自动检测。', .75, 1.85, 11.8, 4.8, 25)

    slide = page('阶段 A：5 对样例推理链路已闭合')
    text(slide, '完成基线推理流程搭建，未与论文数值做对比。\n5 对输入 → PNG + NPY + manifest + 推理日志。\n全部通过样本数量、原始尺寸、NaN/Inf、校验值检查。\n本机 CPU 推理；设备与路径适配在外部 runner，上游源码未修改。\n跳过 ImageNet 初始化，严格加载包含骨干的完整 SceneFlow 权重。', .75, 1.75, 11.8, 4.3, 23)
    text(slide, f'官方代码：{manifest["upstream_commit"]}\n权重 SHA-256：{manifest["checkpoint_sha256"]}', .75, 6.1, 11.8, .8, 12)

    slide = page('阶段 B：20 个区域，三种固定规则')
    text(slide, 'A：原框内有限且正视差的中位数。\nB：取中心 80% 宽高，计算有效视差中位数。\nC：B 中保留 |d−median(B)|≤2.5×MAD，再取中位数；MAD=0 回退 B。\n记录：像素数、相对原框保留率、中位数、P05/P95、IQR、空区域数。\n全部规则复用同一份 NPY；本阶段不换算距离、不报告距离误差。', .75, 1.8, 11.8, 4.7, 23)

    slide = page('观察：聚合规则会影响输出，但不证明更准确')
    slide.shapes.add_picture(str(artifacts / 'aggregation/overview.png'), Inches(1.5), Inches(1.55), width=Inches(9.6))
    text(slide, f'20 个区域均非空；三组中位数极差的中位数 {summary["median_of_ABC_range_px"]:.3f} px，最大 {summary["max_ABC_range_px"]:.3f} px。', .75, 6.55, 11.9, .4, 16)

    slide = page('差异案例：中位数变化与剔除行为')
    for i, case in enumerate(['car_18', 'car_09']):
        path = artifacts / 'aggregation' / f'case_{case}.png'
        y = 1.55 + i*2.65
        slide.shapes.add_picture(str(path), Inches(.55), Inches(y), width=Inches(8.3))
        row = rows[case]
        text(slide, f'{case}\nA/B/C 极差 {float(row["median_range_px"]):.3f} px\nC/B 保留率 {float(row["C_retained_B_percent"]):.2f}%\n无目标掩码，不能证明被删像素是错误匹配。', 9.0, y+.15, 3.65, 2.3, 16)

    slide = page('理论解释与汇报边界')
    text(slide, '理论：Z=fB/d，|∂Z/∂d|=fB/d²。\n若视差低估 0.5px：d=4px 时距离高估 14.29%；d=32px 时为 1.59%。\n这是理论示例，不是本实验实测距离误差。\n脚本口径 Bad-3：绝对视差误差 >3px；不含 5% 相对条件，不是官方 D1-all。\n20 对训练子集只做流程验证；分布变化不等于精度提升或方法贡献。', .75, 1.75, 11.8, 4.8, 23)
    text(slide, '论文与代码：Xu et al., CVPR 2023 / gangweiX/IGEV。数据：KITTI Stereo 2015。\n全部统计、5 个差异/风险案例及限制详见 REPORT.md 和 EXPERIMENT_PROTOCOL.md。', .75, 6.3, 11.8, .6, 13)
    # Geometry check before writing; full text rendering still depends on the presentation viewer.
    for slide in deck.slides:
        for shape in slide.shapes:
            if shape.left < 0 or shape.top < 0 or shape.left+shape.width > deck.slide_width or shape.top+shape.height > deck.slide_height:
                raise ValueError(f'Slide shape outside page: {shape.name}')
    target = ROOT / 'IGEV_ROI_汇报.pptx'
    deck.save(target)
    print(target.name)


if __name__ == '__main__':
    main()
