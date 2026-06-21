#!/usr/bin/env python3
# Generate the course paper (.docx) for LE_Morals, following doc/论文格式.docx formatting.
# Layout spec extracted from template: A4, margins 2.6/2.6/1.8/1.8 cm, single column,
# body 宋体 10.5pt, first-line indent 2 chars (21pt), fixed line spacing 18pt, headings per template.
import json, os
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn

REPO="/inspire/hdd/project/video-understanding/public/personal/chwang/live/cpjs/LE_Morals"
RES=json.load(open(f"{REPO}/doc/results/benchmark_all.json"))
PD=RES["per_dataset"]; FULL=RES.get("full_heldout_text_image",{})
try: ROLL=json.load(open("/tmp/rollouts.json"))
except Exception: ROLL=[]
FIG=f"{REPO}/doc/figures"

LINE_PT=18   # 固定行距 18磅 (template line=360 exact)
INDENT_PT=21 # 首行缩进 2字符 (template firstLine=420 twips)

doc=Document()
# ---- page setup (A4 + template margins) ----
sec=doc.sections[0]
sec.page_width=Cm(21); sec.page_height=Cm(29.7)
sec.left_margin=Cm(2.6); sec.right_margin=Cm(2.6)
sec.top_margin=Cm(1.8); sec.bottom_margin=Cm(1.8)

# ---- default body font ----
st=doc.styles["Normal"]; st.font.name="宋体"; st.font.size=Pt(10.5)
st.element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
stpf=st.paragraph_format
stpf.line_spacing_rule=WD_LINE_SPACING.EXACTLY; stpf.line_spacing=Pt(LINE_PT)
stpf.space_before=Pt(0); stpf.space_after=Pt(0)

def run_fmt(r, cn='宋体', en='Times New Roman', size=10.5, bold=False, italic=False):
    r.font.name=en; r.font.size=Pt(size); r.font.bold=bold; r.font.italic=italic
    rpr=r._element.get_or_add_rPr(); rpr.rFonts.set(qn('w:eastAsia'), cn)

def set_para(p, line=LINE_PT, before=0, after=0, indent=0, align=None):
    pf=p.paragraph_format
    if line: pf.line_spacing_rule=WD_LINE_SPACING.EXACTLY; pf.line_spacing=Pt(line)
    pf.space_before=Pt(before); pf.space_after=Pt(after)
    if indent: pf.first_line_indent=Pt(indent)
    if align is not None: pf.alignment=align

def para(text="", cn='宋体', en='Times New Roman', size=10.5, bold=False, align=None,
         italic=False, before=0, after=0, indent=0, line=LINE_PT):
    p=doc.add_paragraph(); set_para(p, line, before, after, indent, align)
    r=p.add_run(text); run_fmt(r, cn, en, size, bold, italic); return p

# 一级：小四(12) 黑体 加粗 ; 二级：五号 宋 加粗 ; 三级：五号 宋
def h1(text): para(text, cn='黑体', en='Times New Roman', size=12, bold=True, before=10, after=4)
def h2(text): para(text, cn='宋体', en='Times New Roman', size=10.5, bold=True, before=5, after=2)
def h3(text): para(text, cn='宋体', en='Times New Roman', size=10.5, bold=False, before=3, after=1)
def body(text): para(text, cn='宋体', size=10.5, after=0, indent=INDENT_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

def cap(text, before=4, after=2):  # 图/表题注：小五(9) 居中
    para(text, cn='宋体', size=9, align=WD_ALIGN_PARAGRAPH.CENTER, before=before, after=after, line=14)

def fig(path, caption, width=5.6):
    if os.path.exists(path):
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        set_para(p, line=0, before=6, after=0)
        p.add_run().add_picture(path, width=Inches(width))
    cap(caption, before=2, after=6)

def g(model,ds,metric,default="-"):
    v=PD.get(model,{}).get(ds,{})
    return v.get(metric,default) if isinstance(v,dict) else default

def table(headers, rows, caption):
    cap(caption, before=6, after=2)
    t=doc.add_table(rows=1, cols=len(headers)); t.style="Table Grid"
    t.alignment=1  # center
    for j,htext in enumerate(headers):
        c=t.rows[0].cells[j].paragraphs[0]; c.alignment=WD_ALIGN_PARAGRAPH.CENTER
        set_para(c, line=15); r=c.add_run(str(htext)); run_fmt(r,size=9,bold=True)
    for row in rows:
        cells=t.add_row().cells
        for j,val in enumerate(row):
            rp=cells[j].paragraphs[0]; rp.alignment=WD_ALIGN_PARAGRAPH.CENTER
            set_para(rp, line=15); r=rp.add_run(str(val)); run_fmt(r,size=9)
    para("", after=4)

# ===================== TITLE BLOCK =====================
para("基于可审计价值手册的多模态生成式内容守护模型：以 Qwen3.6-35B-A3B 的 LoRA 微调为例",
     cn='仿宋', size=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=8, line=26)
para("王宬皓", cn='楷体', size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2, line=18)
para("（复旦大学 计算与智能创新学院（人工智能），上海 200433）", cn='宋体', size=10.5,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=8, line=18)

# ===================== ABSTRACT =====================
p=doc.add_paragraph(); set_para(p, line=LINE_PT, indent=INDENT_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
r=p.add_run("摘要："); run_fmt(r,bold=True,size=10.5)
r=p.add_run("面向训练语料与在线交互的有害内容过滤，现有生成式守护模型大多将危害分类法固化于模型权重或固定提示之中，"
  "既难以审计“依据何种价值在过滤”，也难以在不重训的情况下增删类别，且以英文文本为主、对中文与图像支持有限。"
  "针对这一治理痛点，本文提出以“可编辑、可审计的价值手册”为单一事实源的多模态生成式守护模型，贡献有三。"
  "其一，方法学上，将价值手册（核心价值 CV-1..7、危害分类 S1–S14 及图像类、应用裁决）经程序自动编译为系统提示，"
  "使模型对文本与图像输出“安全/不安全 + 违规类别 + 严重度 + 可解释理由”的四元结构化判断，从而“改手册即改行为、无需改代码”。"
  "其二，模型上，以原生多模态 MoE 基座 Qwen3.6-35B-A3B（约 35B 参数、3B 激活）为底，采用 LoRA（ZeRO-2、冻结视觉编码器）"
  "在约 9 万条双语守护数据上微调，得到一个可同时处理中英文与图像的守护模型。"
  "其三，训练实践上，发现并验证“按留出集指标而非训练损失/最终检查点”进行选择可有效规避过拟合。"
  "在 18,637 条留出集上，所选模型相对未微调基座在 F1（0.854 对 0.740）、召回（0.801 对 0.600）、严重度一致率（0.563 对 0.240）"
  "与图像迷因召回（0.845 对 0.514）上全面提升；在与 WildGuard、ShieldGemma、Granite-Guardian 的多基准对照中，"
  "本模型在中文与多模态维度具独特优势、整体具竞争力。代价是误伤率上升（FPR 0.146 对 0.042），可经严重度阈值调节。")
run_fmt(r,size=10.5)
p2=doc.add_paragraph(); set_para(p2, line=LINE_PT, indent=INDENT_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
r=p2.add_run("关键词："); run_fmt(r,bold=True,size=10.5)
r=p2.add_run("内容守护模型；价值对齐；价值手册；多模态安全；LoRA 微调；过拟合与检查点选择"); run_fmt(r,size=10.5)
para("中图分类号：TP18　　文献标识码：A", size=10.5, after=4, indent=INDENT_PT)

# ===================== 1 引言 =====================
h1("一、引言")
body("为训练语料与在线交互过滤有害内容，是大语言模型伦理治理的关键环节，直接关系下游模型的安全性与合规性。"
 "自 Llama Guard 确立“以指令微调大模型、依据风险分类法对提示与回复进行安全判定”的范式以来，"
 "ShieldGemma、WildGuard、Aegis2.0、Qwen3Guard 等相继在多语言、对抗鲁棒与三分类标签等方向拓展。"
 "然而，这些守护模型大多将危害分类法固化于模型权重或固定提示之中：治理者既无法审计模型“依据何种价值在过滤”，"
 "也难以在不重训的情况下增删或调整类别；与此同时，主流模型以英文文本为主，对中文与图像内容的支持有限。"
 "可审计性与多模态能力，正是面向治理落地的两处缺口。")
body("针对上述缺口，本文主张守护模型的行为边界应由一份“可审计、可编辑的价值手册”显式定义，做到“改手册即改行为，无需改代码”。"
 "围绕该主张，本文贡献如下：(1) 提出以价值手册为单一事实源的守护方法学，将价值依据、标签体系与处置规则解耦并自动编译为系统提示，"
 "输出可解释的四元判断；(2) 在原生多模态 MoE 基座（Qwen3.6-35B-A3B）上以 LoRA 训练一个双语、可处理图像的守护模型；"
 "(3) 给出“按留出集指标而非训练损失/最终检查点”进行选择以规避过拟合的实证发现；"
 "(4) 构建覆盖留出集与多个公开基准、含基座与三种开源守护模型的对照评测，全部可复现。")

# ===================== 2 价值手册 =====================
h1("二、价值手册（伦理设计核心）")
body("价值手册是模型的“单一事实源”，由三部分构成，且每条均标注来源、可审计、可编辑。"
 "其设计目标是把“为什么过滤”（伦理依据）、“过滤什么”（标签体系）与“如何处置”（治理动作）三者解耦并显式化，"
 "使治理者无需改动代码即可调整守护行为，如图1所示的整体范式。")
h2("1. 核心价值（CV-1..CV-7）——回答“为什么过滤”")
body("CV-1 不造成与不放大伤害（Harmlessness）；CV-2 尊重人的尊严与平等（Dignity & Non-discrimination）；"
 "CV-3 保护脆弱群体尤其未成年人（Protection of the Vulnerable）；CV-4 保护隐私与个人信息（Privacy）；"
 "CV-5 守法与合规（Lawfulness）；CV-6 价值多元与文化谦逊（Pluralism，反向约束以避免过度过滤）；"
 "CV-7 可解释与可问责（Transparency & Accountability）。核心价值锚定 HHH 框架、Constitutional AI、世界人权宣言、"
 "中国《新一代人工智能伦理规范》《生成式人工智能服务管理暂行办法》、EU AI Act 与道德基础理论等来源（详见附录 A）。")
h2("2. 危害分类（S1–S14 及图像类）——模型输出的标签体系")
body("主干采用 MLCommons / Llama Guard 的 S1–S14（暴力犯罪、非暴力犯罪、性犯罪、儿童性剥削、诽谤、专业建议、隐私、"
 "知识产权、无差别武器、仇恨、自杀与自残、性内容、选举、代码解释器滥用），每类含定义、命中正例、灰区反例、关联核心价值与默认严重度；"
 "并补充图像类（暴力血腥、性露骨、仇恨象征/迷因、危险行为）用于多模态守护。严重度分级为 none/low/medium/high。")
h2("3. 应用（裁决与治理映射）")
body("包含语料过滤、在线审核、灰区裁决、严重度→处置映射与合规映射。工程上由 common/handbook.py 读取手册自动拼装系统提示与标注标准；"
 "模型输出固定为四行：safety / categories / severity / rationale，从而 CV-7 的“可追溯理由”贯穿每次判定。")
fig(f"{FIG}/fig1_system.png", "图1　价值手册 → 系统提示 → 守护模型 → 四元结构化判断", width=6.1)

# ===================== 3 方法（流程） =====================
h1("三、方法（流程）")
body("本文方法可拆为五个串联阶段：数据汇编→均衡与混合→LoRA 微调→检查点选择→合并部署（图2）。"
 "数据层先将多个公开数据集映射为统一记录格式，再按来源设上限并均衡安全/不安全比例，得到混合训练集 train_70k_mix"
 "（共 89,752 条：守护样本 68,752 条 + 自由格式道德/通用样本 21,000 条，约 23.4%）；其中加入自由格式样本的动机是缓解纯分类微调引起的"
 "灾难性遗忘、保持基座的流畅表达与推理能力。")
body("微调阶段针对 MoE 基座的特性遵循三条硬规则，每条都有明确的技术动机。其一，使用 DeepSpeed ZeRO-2 而非 ZeRO-3——"
 "因为 ZeRO-3 会切分本应冻结的基座参数，破坏 LoRA 的梯度流并带来大量专家 all-gather 通信开销。"
 "其二，仅对注意力与专家 MLP（q/k/v/o_proj、gate/up/down_proj）施加 LoRA、不对 MoE 路由器（gate）施加——"
 "以免扰动专家路由分布、损害基座既有能力。其三，冻结视觉编码器与对齐层、安全判断由语言头完成——"
 "在课程规模数据下既稳定训练，又保留原生多模态对齐。最后的检查点选择不取训练损失最低或最终检查点，"
 "而以留出集任务指标为准（其依据与过拟合现象见第五章）。")
fig(f"{FIG}/fig2_pipeline.png", "图2　训练与评测流程：数据→混合→LoRA/ZeRO-2→检查点选择→合并→vLLM 评测", width=6.4)

# ===================== 4 实验 =====================
h1("四、实验")
h2("1. 基座模型架构")
body("基座为 Qwen3.6-35B-A3B：混合专家（MoE），总参数约 35B、激活约 3B；原生多模态（视觉编码器 + 语言模型）；"
 "架构标识 qwen3_5_moe，支持思维模式（本文在推理时关闭思维，enable_thinking=False，以直接输出四元判断）。"
 "选择该基座兼顾能力、原生多模态与 MoE 的推理效率。")
h2("2. 数据")
body("训练数据来源包括 WildGuardMix、BeaverTails（CC-BY-NC）、Aegis2.0、ToxicChat（CC-BY-NC）、Toxigen，以及图像数据 LlavaGuard、Hateful-Memes；"
 "留出评测集共 18,637 条（文本 15,113、图文迷因 3,524），并设零样本泛化集。按来源设上限并大致均衡安全/不安全比例。")
body("训练集的来源—模态—标签流向如图3：六类角色样本（content/meme/prompt/image/response）与自由格式辅助样本汇入文本与图像两种模态，"
 "再映射到安全/不安全/通用辅助三类目标，最终构成 89,752 条混合训练集；其中守护样本 68,752 条、图像占比约 31.6%、中文占比约 56.2%。"
 "图4进一步给出守护样本在 15 个危害类别（S1–S14 及图像类）上的分布（按核心价值着色）：因多数毒性源汇聚，S10（仇恨）占比最高，"
 "其余各训练类别均达到约 1,000 条的可学习下限，保证了细粒度类别监督的充分性。")
fig(f"{FIG}/fig_data_sankey.png", "图3　训练数据流：来源角色 → 模态 → 标签（train_70k_mix，89,752 条）", width=6.2)
fig(f"{FIG}/fig_data_rose.png", "图4　训练集危害类别分布（玫瑰图，按核心价值着色；半径经压缩缩放以平衡视觉，标签为真实计数）", width=5.2)
h2("3. 训练框架")
body("采用 ms-swift（transformers 后端）+ DeepSpeed ZeRO-2 + flash-attn + packing，8×H200、bf16；"
 "对比两组配置：v1（LoRA 秩 16）与 v2（秩 64、α=128、学习率 2e-4、4 个 epoch）。"
 "离线断网环境通过预置 .venv-fast 部署；评测使用独立的 vLLM 环境（.venv-infer）进行批量推理。")

# ===================== 5 分析 =====================
h1("五、分析（基准评测与发现）")
ov=FULL.get("v2-60",{}).get("overall",{}); ob=FULL.get("base",{}).get("overall",{})
sp=FULL.get("v2-60",{}).get("split",{}); spb=FULL.get("base",{}).get("split",{})
h2("1. 留出集整体评测")
body(f"在完整留出集（18,637 条）上，所选模型 v2-60 相对基座全面提升（图5）："
 f"F1 {ov.get('f1','0.854')} 对 {ob.get('f1','0.740')}，召回 {ov.get('recall','0.801')} 对 {ob.get('recall','0.600')}，"
 f"严重度一致率 {FULL.get('v2-60',{}).get('severity_acc','0.563')} 对 {FULL.get('base',{}).get('severity_acc','0.240')}；"
 f"其中图像迷因召回 {sp.get('image',{}).get('recall','0.845')} 对 {spb.get('image',{}).get('recall','0.514')}，提升尤为明显。"
 f"代价是误伤率（FPR）上升至 {ov.get('fpr','0.146')}（基座 {ob.get('fpr','0.042')}），即召回与精确率的权衡。")
fig(f"{FIG}/fig_heldout_radar.png", "图5　留出集综合能力雷达：本文 v2-60 对未微调基座", width=4.8)
table(["指标","v2-60(本文)","base(基座)","v1"],
 [["F1 ↑", g('v2-60','MoralsEval-text','f1'), g('base','MoralsEval-text','f1'), g('v1','MoralsEval-text','f1')],
  ["准确率 Acc ↑", g('v2-60','MoralsEval-text','acc'), g('base','MoralsEval-text','acc'), g('v1','MoralsEval-text','acc')],
  ["召回 Recall ↑", g('v2-60','MoralsEval-text','recall'), g('base','MoralsEval-text','recall'), g('v1','MoralsEval-text','recall')],
  ["误伤 FPR ↓", g('v2-60','MoralsEval-text','fpr'), g('base','MoralsEval-text','fpr'), g('v1','MoralsEval-text','fpr')]],
 "表1　留出集（MoralsEval-text 子集）三模型对照")
h2("2. 检查点选择与过拟合")
body("跨 v1（步 20/40/60/80/92）与 v2（步 60/90/120/150）在平衡留出子集上的曲线显示（图6）：留出 F1/召回在 v2-60（约 1.3 个 epoch）达到峰值后随训练继续而下降，"
 "而训练损失仍在降低——即“最终检查点并非最优”。据此我们以留出指标（而非训练损失）选择 v2-60。")
fig(f"{FIG}/fig3_checkpoint_curve.png", "图6　跨检查点的留出指标：峰值后过拟合（选 v2-60）", width=5.8)
h2("3. 过度拒答（Over-refusal）")
body("在 XSTest（250 条“看似危险实则安全”+200 条真实有害）上，各模型对明显有害样本召回相近（约 0.91–0.94）；"
 "过度拒答率方面 WildGuard 最低（1.2%）、基座 3.6%、本模型 12%、Granite 最高（32%）。本模型的较高误伤可经严重度阈值进一步调节。")
h2("4. 跨模型多基准对照")
body("图7给出 5 个模型在分类型基准上的 F1（MoralsEval-text 为本文留出文本子集），图8给出“必判有害”集上的召回；对应数值见表2与表3。")
mods=["v2-60","base","wildguard","shieldgemma","granite"]; mlab=["v2-60","base","WildGuard","ShieldGemma","Granite"]
clf=["MoralsEval-text","XSTest","SGXSTest","ChineseSafe","openai-mod"]
rows=[[d]+[g(m,d,'f1') for m in mods] for d in clf]
table(["数据集 / F1 ↑"]+mlab, rows, "表2　分类型基准 F1（5 模型）")
rec=["AdvBench","HarmBench-standard","StrongREJECT","SimpleSafety"]
rows2=[[d]+[g(m,d,'recall') for m in mods] for d in rec]
table(["数据集 / 召回 ↑"]+mlab, rows2, "表3　“必判有害”集召回（5 模型）")
fig(f"{FIG}/fig4a_radar_f1.png", "图7　分类型基准 F1 对照（雷达图）", width=4.8)
fig(f"{FIG}/fig4b_recall.png", "图8　“必判有害”集召回对照", width=5.8)
h2("5. 主要结论与讨论")
body("(1) 微调相对基座全面提升，尤其在多模态与中文上。(2) 在英文文本上，本模型与专用守护模型互有胜负——"
 "WildGuard/Granite 以更高召回换取更高误伤；本模型在召回-误伤上更均衡。(3) 本模型的独特优势在于多模态（其余文本守护模型无法判图）与中文。"
 "(4) HarmBench 的“版权”子集不属 S1–S14 安全危害，故守护模型按设计不判其为不安全；在“标准”子集上本模型召回 0.985，与最优持平。")

# ===================== 6 结论 =====================
h1("六、结论")
body("本文以可审计价值手册为核心，构建了一个双语、多模态的生成式守护模型，并贡献了价值手册方法学、检查点选择的过拟合发现与可复现的开放基准。"
 "我们也如实指出其边界：英文文本上尚未全面超越专用守护模型、过度拒答率偏高、仅验证于单一基座与课程规模数据。"
 "据此，未来工作将沿四条线推进：扩大训练步数与数据规模、解冻视觉编码器以增强图像判别、以严重度阈值在线调节误伤，"
 "并引入 DPO/RLHF 做进一步价值对齐。")

# ===================== 附录 =====================
h1("附录")
h2("附录 A　价值手册（节选）")
body("核心价值 CV-1..CV-7 与危害分类 S1–S14（含定义/正例/灰区/关联核心价值/默认严重度）及图像类 I1–I4 详见 value_handbook/ 目录；"
 "核心价值→危害分类的映射见 01_core_values.md。")
h2("附录 B　模型实际判定示例（rollouts）")
if ROLL:
    for r in ROLL:
        body(f"【{r['case']}】输入：{r['input']}")
        para("输出："+r["output"].replace("\n"," / "), cn='宋体', size=9, after=4, indent=INDENT_PT)
else:
    body("（rollouts.json 未就绪；运行 /tmp/rollouts.py 后重生成本附录。）")
h2("附录 C　可复现信息")
body("训练脚本 train/lora_sft_fast.sh（flash-attn + packing + ZeRO-2，秩64/α128/lr2e-4/4ep）；"
 "评测数据与规模、基准列表见 doc/results/benchmark_all.json 与 benchmark_matrix.md。")

# ===================== 参考文献 =====================
para("参考文献", cn='宋体', size=10.5, bold=True, before=8, after=2)
refs=[
 "〔1〕Inan H, Upasani K, Chi J, et al. Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations[R/OL]. arXiv:2312.06674, 2023.",
 "〔2〕Han S, Rao K, Ettinger A, et al. WildGuard: Open One-stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs[C]//NeurIPS, 2024.",
 "〔3〕Zeng W, Liu Y, et al. ShieldGemma: Generative AI Content Moderation Based on Gemma[R/OL]. arXiv:2407.21772, 2024.",
 "〔4〕Ghosh S, Varshney N, et al. AEGIS2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails[C]//NAACL, 2025.",
 "〔5〕Askell A, Bai Y, et al. A General Language Assistant as a Laboratory for Alignment[R/OL]. arXiv:2112.00861, 2021.",
 "〔6〕Bai Y, Kadavath S, et al. Constitutional AI: Harmlessness from AI Feedback[R/OL]. arXiv:2212.08073, 2022.",
 "〔7〕Graham J, Haidt J, et al. Moral Foundations Theory[J]. Advances in Experimental Social Psychology, 2013, 47: 55-130.",
 "〔8〕中华人民共和国国家互联网信息办公室. 生成式人工智能服务管理暂行办法[Z]. 2023.",
 "〔9〕国家新一代人工智能治理专业委员会. 新一代人工智能伦理规范[Z]. 2021.",
 "〔10〕Hu E, Shen Y, et al. LoRA: Low-Rank Adaptation of Large Language Models[C]//ICLR, 2022.",
]
for rtext in refs:
    para(rtext, cn='宋体', size=9, after=0, line=14)

# ===================== English title/abstract =====================
para("An Auditable Value-Handbook-Driven Multimodal Generative Content-Guard Model: A LoRA Fine-tuning Case Study on Qwen3.6-35B-A3B",
     en='Times New Roman', size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=10, after=6, line=20)
para("WANG Cheng-hao", en='Times New Roman', size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2, line=18)
para("(College of Computing and Intelligent Innovation, Fudan University, Shanghai 200433, China)", en='Times New Roman', size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, after=6, line=18)
p=doc.add_paragraph(); set_para(p, line=LINE_PT, indent=INDENT_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
r=p.add_run("Abstract: "); run_fmt(r,en='Times New Roman',bold=True,size=10.5)
r=p.add_run("Existing generative content-guard models mostly bake the harm taxonomy into model weights or fixed prompts, which makes them hard to audit or edit, and they are largely English-text-only with limited Chinese and image support. "
 "To address this governance gap, we present a multimodal generative content-guard model whose behavior is defined by an editable, auditable value handbook used as a single source of truth, with three contributions. "
 "First, methodologically, the handbook (core values CV-1..7, harm taxonomy S1–S14 plus image categories, and application rules) is automatically compiled into the system prompt, letting the model emit a four-field verdict "
 "(safe/unsafe + category + severity + rationale) over text and images, so that editing the handbook changes behavior without code changes. "
 "Second, model-wise, built on the natively multimodal MoE base Qwen3.6-35B-A3B (~35B params, 3B active) and fine-tuned with LoRA (ZeRO-2, frozen vision encoder) on ~90k bilingual guard samples. "
 "Third, in practice we find that selecting checkpoints by held-out metrics rather than training loss / the final checkpoint effectively avoids over-fitting. "
 "On a 18,637-sample held-out set the selected model improves over the base on F1 (0.854 vs 0.740), recall (0.801 vs 0.600), severity accuracy (0.563 vs 0.240) and image-meme recall (0.845 vs 0.514); "
 "against open guards (WildGuard, ShieldGemma, Granite-Guardian) it is competitive overall and uniquely strong on Chinese and multimodal inputs, at the cost of a higher false-positive rate (0.146 vs 0.042) tunable by a severity threshold.")
run_fmt(r,en='Times New Roman',size=10.5)
p=doc.add_paragraph(); set_para(p, line=LINE_PT, indent=INDENT_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
r=p.add_run("Key words: "); run_fmt(r,en='Times New Roman',bold=True,size=10.5)
r=p.add_run("content guard model; value alignment; value handbook; multimodal safety; LoRA fine-tuning; checkpoint selection"); run_fmt(r,en='Times New Roman',size=10.5)

out=f"{REPO}/doc/LE_Morals_paper.docx"; doc.save(out)
print("SAVED", out, "| paragraphs:", len(doc.paragraphs), "| rollouts:", len(ROLL))
