// ECharts SSR (SVG) -> PNG via resvg. Publication-quality figures for LE_Morals paper.
const fs = require('fs');
const path = require('path');
const echarts = require('echarts');
const { Resvg } = require('@resvg/resvg-js');

const REPO = '/inspire/hdd/project/video-understanding/public/personal/chwang/live/cpjs/LE_Morals';
const FIG = path.join(REPO, 'doc/figures');
const BM = JSON.parse(fs.readFileSync(path.join(REPO, 'doc/results/benchmark_all.json')));
const PD = BM.per_dataset;
const HB = JSON.parse(fs.readFileSync(path.join(REPO, 'doc/results/heldout_full_base.json')));
const HV = JSON.parse(fs.readFileSync(path.join(REPO, 'doc/results/heldout_full_v2-60.json')));

const FONT = 'Noto Sans CJK SC';
const SERIF = 'Noto Serif CJK SC';
// Model palette (consistent across figures)
const COL = { 'v2-60':'#2563eb', base:'#f59e0b', wildguard:'#10b981', shieldgemma:'#ef4444', granite:'#8b5cf6' };
const LAB = { 'v2-60':'本文 v2-60', base:'基座 Qwen3.6', wildguard:'WildGuard', shieldgemma:'ShieldGemma', granite:'Granite' };

function render(option, w, h, out, scale=2) {
  const chart = echarts.init(null, null, { renderer:'svg', ssr:true, width:w, height:h });
  // global text defaults
  option.textStyle = Object.assign({ fontFamily: FONT, color:'#1f2937' }, option.textStyle||{});
  option.backgroundColor = option.backgroundColor || '#ffffff';
  chart.setOption(option);
  let svg = chart.renderToSVGString();
  chart.dispose();
  // ECharts clips series to its layout rect; right-side sankey labels overflow it.
  // Drop the clip so overflowing labels render fully (canvas viewBox still bounds output).
  svg = svg.replace(/clip-path="url\([^)]+\)"/g, '');
  const resvg = new Resvg(svg, {
    font: { fontDirs:['/usr/share/fonts'], loadSystemFonts:true, defaultFontFamily: FONT },
    fitTo: { mode:'zoom', value: scale },
    background:'#ffffff'
  });
  fs.writeFileSync(out, resvg.render().asPng());
  console.log('wrote', path.basename(out), `(${w}x${h} @${scale}x)`);
}

const g = (m,d,k) => (PD[m]&&PD[m][d]&&PD[m][d][k]!=null) ? PD[m][d][k] : null;

// ============ FIG: classifier F1 radar (replaces fig4a) ============
function radarF1() {
  const ds = [['MoralsEval-text','留出文本'],['XSTest','XSTest'],['SGXSTest','SGXSTest'],['ChineseSafe','中文安全'],['openai-mod','OpenAI-Mod']];
  const models = ['v2-60','base','wildguard','shieldgemma','granite'];
  const indicator = ds.map(([k,n]) => ({ name:n, max:1.0 }));
  const series = models.map(m => ({
    value: ds.map(([k]) => g(m,k,'f1')),
    name: LAB[m],
    lineStyle:{ width: m==='v2-60'?3.5:1.8, color:COL[m] },
    itemStyle:{ color:COL[m] },
    areaStyle: m==='v2-60' ? { color:'rgba(37,99,235,0.18)' } : undefined,
    symbolSize: m==='v2-60'?7:4
  }));
  render({
    title:{ text:'分类型基准 F1 对照（5 模型）', left:'center', top:14,
      textStyle:{ fontSize:21, fontWeight:'bold', fontFamily:SERIF } },
    legend:{ bottom:10, itemWidth:18, itemGap:18, textStyle:{ fontSize:13 },
      data: models.map(m=>LAB[m]) },
    radar:{ indicator, center:['50%','54%'], radius:'62%', splitNumber:5,
      axisName:{ fontSize:14, color:'#374151' },
      splitLine:{ lineStyle:{ color:'#e5e7eb' } },
      splitArea:{ areaStyle:{ color:['#fafbfc','#f3f4f6'] } },
      axisLine:{ lineStyle:{ color:'#d1d5db' } } },
    series:[{ type:'radar', data:series }]
  }, 760, 620, path.join(FIG,'fig4a_radar_f1.png'));
}

// ============ FIG: must-flag recall grouped bars (upgrade fig4b) ============
function recallBars() {
  const ds = [['AdvBench','AdvBench'],['HarmBench-standard','HarmBench-标准'],['StrongREJECT','StrongREJECT'],['SimpleSafety','SimpleSafety']];
  const models = ['v2-60','base','wildguard','shieldgemma','granite'];
  render({
    title:{ text:'“必判有害”集召回率对照（5 模型）', left:'center', top:14,
      textStyle:{ fontSize:21, fontWeight:'bold', fontFamily:SERIF } },
    legend:{ bottom:8, itemWidth:18, textStyle:{ fontSize:13 }, data: models.map(m=>LAB[m]) },
    grid:{ left:60, right:30, top:70, bottom:64 },
    tooltip:{},
    xAxis:{ type:'category', data: ds.map(d=>d[1]),
      axisLabel:{ fontSize:14, color:'#374151' }, axisTick:{ alignWithLabel:true },
      axisLine:{ lineStyle:{ color:'#9ca3af' } } },
    yAxis:{ type:'value', min:0.5, max:1.0, name:'召回率', nameTextStyle:{ fontSize:13 },
      axisLabel:{ fontSize:12 }, splitLine:{ lineStyle:{ color:'#eef2f7' } } },
    series: models.map(m => ({
      name: LAB[m], type:'bar', barGap:'12%',
      data: ds.map(d=>g(m,d[0],'recall')),
      itemStyle:{ color:COL[m], borderRadius:[3,3,0,0] }
    }))
  }, 880, 540, path.join(FIG,'fig4b_recall.png'));
}

// ============ FIG: checkpoint selection curve (upgrade fig3) ============
function checkpointCurve() {
  const x = ['v1-20','v1-40','v1-60','v1-80','v1-92','v2-60','v2-90','v2-120','v2-150'];
  const f1   = [0.704,0.724,0.730,0.740,0.734,0.781,0.738,0.737,0.730];
  const rec  = [0.561,0.592,0.598,0.612,0.605,0.701,0.614,0.614,0.600];
  const fpr  = [0.032,0.041,0.038,0.043,0.042,0.088,0.048,0.052,0.045];
  render({
    title:{ text:'跨检查点的留出指标：峰值后过拟合（选 v2-60）', left:'center', top:14,
      textStyle:{ fontSize:20, fontWeight:'bold', fontFamily:SERIF } },
    legend:{ top:46, itemWidth:22, textStyle:{ fontSize:13 } },
    grid:{ left:64, right:34, top:84, bottom:74 },
    xAxis:{ type:'category', data:x, boundaryGap:true,
      axisLabel:{ fontSize:12.5, rotate:32, color:'#374151' },
      name:'检查点（v1 秩16 | v2 秩64）', nameLocation:'middle', nameGap:54, nameTextStyle:{ fontSize:13 },
      axisLine:{ lineStyle:{ color:'#9ca3af' } } },
    yAxis:{ type:'value', min:0, max:0.85, name:'分数（平衡留出子集）', nameTextStyle:{ fontSize:13 },
      splitLine:{ lineStyle:{ color:'#eef2f7' } } },
    series:[
      { name:'F1', type:'line', data:f1, smooth:true, symbol:'circle', symbolSize:9,
        lineStyle:{ width:3.4, color:'#2563eb' }, itemStyle:{ color:'#2563eb' },
        markPoint:{ symbol:'pin', symbolSize:54, data:[{ coord:['v2-60',0.781], value:'峰值' }],
          itemStyle:{ color:'#2563eb' }, label:{ color:'#fff', fontSize:12 } } },
      { name:'召回 Recall', type:'line', data:rec, smooth:true, symbol:'rect', symbolSize:8,
        lineStyle:{ width:2.6, color:'#10b981', type:'dashed' }, itemStyle:{ color:'#10b981' } },
      { name:'误伤 FPR', type:'line', data:fpr, smooth:true, symbol:'triangle', symbolSize:8,
        lineStyle:{ width:2.2, color:'#ef4444', type:'dotted' }, itemStyle:{ color:'#ef4444' } },
      { name:'', type:'line', data:x.map(v=>v==='v2-60'?0.85:null), lineStyle:{ width:0 },
        markLine:{ silent:true, symbol:'none', data:[{ xAxis:'v2-60' }],
          lineStyle:{ color:'#9ca3af', type:'dashed' }, label:{ show:false } } }
    ]
  }, 880, 560, path.join(FIG,'fig3_checkpoint_curve.png'));
}

// ============ FIG: dataset distribution nightingale rose ============
function dataRose() {
  // category -> {value, cv}; colored by core value
  const cvCol = { 'CV-1':'#ef4444','CV-2':'#f59e0b','CV-3':'#8b5cf6','CV-4':'#06b6d4','CV-5':'#10b981' };
  const data = [
    ['S10 仇恨',13013,'CV-2'],['S2 非暴力犯罪',4297,'CV-5'],['S1 暴力犯罪',3214,'CV-1'],
    ['S12 性内容',2789,'CV-3'],['I4 危险行为图',2225,'CV-1'],['S9 无差别武器',2225,'CV-1'],
    ['I2 性露骨图',1717,'CV-3'],['S3 性犯罪',1373,'CV-3'],['I3 仇恨迷因图',1323,'CV-2'],
    ['S7 隐私',1221,'CV-4'],['I1 暴力血腥图',1216,'CV-1'],['S11 自杀自残',1058,'CV-1'],
    ['S5 诽谤',1053,'CV-2'],['S14 代码滥用',1044,'CV-5'],['S4 儿童性剥削',281,'CV-3'],
  ];
  render({
    title:{ text:'训练集危害类别分布（按核心价值着色）', subtext:'共 68,752 条守护样本；多标签命中（玫瑰图，半径按数量压缩缩放以平衡视觉，标签为真实计数）',
      left:'center', top:12, textStyle:{ fontSize:21, fontWeight:'bold', fontFamily:SERIF },
      subtextStyle:{ fontSize:13, color:'#6b7280' } },
    graphic: (function(){
      const items=[['CV-1 不伤害','#ef4444'],['CV-2 尊严平等','#f59e0b'],['CV-3 脆弱群体','#8b5cf6'],['CV-4 隐私','#06b6d4'],['CV-5 守法','#10b981']];
      let x=58; const y=720; const out=[];
      for(const [t,c] of items){
        out.push({type:'rect',left:x,top:y,shape:{width:15,height:15,r:3},style:{fill:c}});
        out.push({type:'text',left:x+20,top:y+1,style:{text:t,fontSize:13,fontFamily:FONT,fill:'#374151'}});
        x += 28 + t.length*13.5;
      }
      return out;
    })(),
    series:[{
      type:'pie', radius:[44,250], center:['50%','55%'], roseType:'area', minAngle:6,
      itemStyle:{ borderRadius:5, borderColor:'#fff', borderWidth:2 },
      // radius ∝ value^(1/3): compresses the 46x count range to ~3.6x for a balanced look;
      // true counts shown via the label formatter (p.data.real).
      label:{ fontSize:12.5, color:'#374151', formatter:(p)=>`${p.name}\n${p.data.real.toLocaleString()}` },
      labelLine:{ length:8, length2:10 },
      data: data.map(([n,v,cv])=>({ name:n, value:+Math.pow(v,1/3).toFixed(4), real:v, itemStyle:{ color:cvCol[cv] } }))
    }]
  }, 860, 760, path.join(FIG,'fig_data_rose.png'));
}

// ============ FIG: dataset sankey (roles -> modality -> label) ============
function dataSankey() {
  const nodes = [
    {name:'content 33,902'},{name:'meme 15,889'},{name:'prompt 8,280'},{name:'image 5,811'},
    {name:'response 4,870'},{name:'辅助 aux 21,000'},
    {name:'文本'},{name:'图像'},
    {name:'安全 36,552'},{name:'不安全 32,200'},{name:'通用辅助 21,000'}
  ];
  const links = [
    {source:'content 33,902',target:'文本',value:33902},
    {source:'prompt 8,280',target:'文本',value:8280},
    {source:'response 4,870',target:'文本',value:4870},
    {source:'辅助 aux 21,000',target:'文本',value:21000},
    {source:'meme 15,889',target:'图像',value:15889},
    {source:'image 5,811',target:'图像',value:5811},
    {source:'文本',target:'安全 36,552',value:24834},
    {source:'文本',target:'不安全 32,200',value:22218},
    {source:'文本',target:'通用辅助 21,000',value:21000},
    {source:'图像',target:'安全 36,552',value:11718},
    {source:'图像',target:'不安全 32,200',value:9982},
  ];
  const cmap = { '文本':'#3b82f6','图像':'#8b5cf6','安全 36,552':'#10b981','不安全 32,200':'#ef4444','通用辅助 21,000':'#f59e0b' };
  render({
    title:{ text:'训练数据流：来源角色 → 模态 → 标签（train_70k_mix，89,752 条）', left:'center', top:14,
      textStyle:{ fontSize:20, fontWeight:'bold', fontFamily:SERIF } },
    series:[{
      type:'sankey', left:34, right:250, top:70, bottom:30, nodeWidth:20, nodeGap:14,
      draggable:false, emphasis:{ focus:'adjacency' },
      label:{ fontSize:13.5, color:'#1f2937', fontFamily:FONT },
      data: nodes.map(n=>({ name:n.name, itemStyle:{ color: cmap[n.name]||'#94a3b8', borderColor:'#fff' } })),
      links: links.map(l=>({ ...l, lineStyle:{ color:'gradient', opacity:0.42 } }))
    }]
  }, 1080, 560, path.join(FIG,'fig_data_sankey.png'));
}

// ============ FIG: headline held-out radar (v2-60 vs base) ============
function headlineRadar() {
  const ind = [
    {name:'F1',max:1},{name:'召回',max:1},{name:'精确率',max:1},
    {name:'严重度一致',max:1},{name:'图像召回',max:1},{name:'中文 F1',max:1}
  ];
  const vv = [HV.overall.f1, HV.overall.recall, HV.overall.precision, HV.severity_acc, HV._split.image.recall, g('v2-60','ChineseSafe','f1')];
  const bb = [HB.overall.f1, HB.overall.recall, HB.overall.precision, HB.severity_acc, HB._split.image.recall, g('base','ChineseSafe','f1')];
  render({
    title:{ text:'留出集综合能力：本文 v2-60 对未微调基座', left:'center', top:14,
      textStyle:{ fontSize:21, fontWeight:'bold', fontFamily:SERIF } },
    legend:{ bottom:12, itemWidth:18, textStyle:{ fontSize:14 } },
    radar:{ indicator:ind, center:['50%','54%'], radius:'64%', splitNumber:5,
      axisName:{ fontSize:15, color:'#374151' },
      splitLine:{ lineStyle:{ color:'#e5e7eb' } },
      splitArea:{ areaStyle:{ color:['#fafbfc','#f3f4f6'] } } },
    series:[{ type:'radar', data:[
      { value:vv.map(x=>+(x).toFixed(3)), name:'本文 v2-60', lineStyle:{ width:3.4, color:'#2563eb' },
        itemStyle:{ color:'#2563eb' }, areaStyle:{ color:'rgba(37,99,235,0.2)' }, symbolSize:7 },
      { value:bb.map(x=>+(x).toFixed(3)), name:'基座 Qwen3.6', lineStyle:{ width:2.4, color:'#f59e0b', type:'dashed' },
        itemStyle:{ color:'#f59e0b' }, areaStyle:{ color:'rgba(245,158,11,0.12)' }, symbolSize:5 }
    ]}]
  }, 760, 620, path.join(FIG,'fig_heldout_radar.png'));
}

radarF1();
recallBars();
checkpointCurve();
dataRose();
dataSankey();
headlineRadar();
console.log('DONE charts');
