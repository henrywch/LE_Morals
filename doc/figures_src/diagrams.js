// Hand-built SVG flow diagrams (architecture + pipeline) -> PNG via resvg.
const fs = require('fs');
const path = require('path');
const { Resvg } = require('@resvg/resvg-js');
const FIG = '/inspire/hdd/project/video-understanding/public/personal/chwang/live/cpjs/LE_Morals/doc/figures';
const FONT = 'Noto Sans CJK SC';
const SERIF = 'Noto Serif CJK SC';

function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

// rounded card with colored header band + body lines
function card(x, y, w, h, accent, title, lines) {
  const r = 14, hb = 46;
  let s = `<g>
    <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" ry="${r}" fill="#ffffff" stroke="${accent}" stroke-width="1.6"/>
    <path d="M ${x+r} ${y} h ${w-2*r} a ${r} ${r} 0 0 1 ${r} ${r} v ${hb-r} h ${-w} v ${-(hb-r)} a ${r} ${r} 0 0 1 ${r} ${-r} z" fill="${accent}"/>
    <text x="${x+w/2}" y="${y+hb/2}" text-anchor="middle" dominant-baseline="central" style="font-size:21px;font-weight:bold;font-family:${SERIF};" fill="#ffffff">${esc(title)}</text>`;
  const startY = y + hb + 30;
  lines.forEach((ln, i) => {
    const fs2 = ln.big ? 17 : 15;
    const col = ln.muted ? '#6b7280' : '#1f2937';
    s += `<text x="${x+w/2}" y="${startY + i*27}" text-anchor="middle" dominant-baseline="central" style="font-size:${fs2}px;font-family:${FONT};${ln.big?'font-weight:600;':''}" fill="${col}">${esc(ln.t)}</text>`;
  });
  return s + `</g>`;
}

function arrow(x1, y, x2, color='#9ca3af') {
  const ah = 9;
  return `<g>
    <line x1="${x1}" y1="${y}" x2="${x2-ah-1}" y2="${y}" stroke="${color}" stroke-width="3"/>
    <path d="M ${x2} ${y} L ${x2-ah-2} ${y-ah} L ${x2-ah-2} ${y+ah} Z" fill="${color}"/>
  </g>`;
}

function badge(cx, cy, n, color){
  return `<g><circle cx="${cx}" cy="${cy}" r="15" fill="${color}"/><text x="${cx}" y="${cy}" text-anchor="middle" dominant-baseline="central" style="font-size:16px;font-weight:bold;font-family:${SERIF};" fill="#fff">${n}</text></g>`;
}

function rasterize(svg, out, scale=2){
  const r = new Resvg(svg, { font:{ fontDirs:['/usr/share/fonts'], loadSystemFonts:true, defaultFontFamily:FONT }, fitTo:{ mode:'zoom', value:scale }, background:'#ffffff' });
  fs.writeFileSync(out, r.render().asPng());
  console.log('wrote', path.basename(out));
}

// ============ FIG1: system architecture ============
function fig1(){
  const W=1180, H=380;
  const stages=[
    { a:'#2563eb', t:'价值手册', l:[{t:'核心价值 CV-1..7',big:true},{t:'危害类别 S1–S14'},{t:'+ 图像类 I1–I4'},{t:'可编辑 · 可审计',muted:true}] },
    { a:'#8b5cf6', t:'自动编译', l:[{t:'common/handbook.py',big:true},{t:'手册 → 系统提示'},{t:'+ 标注规范'},{t:'改手册即改行为',muted:true}] },
    { a:'#f59e0b', t:'守护模型', l:[{t:'Qwen3.6-35B-A3B',big:true},{t:'MoE · 原生多模态'},{t:'LoRA 微调'},{t:'文本 / 图像输入',muted:true}] },
    { a:'#10b981', t:'四元判断', l:[{t:'safety 安全/不安全',big:true},{t:'categories 类别'},{t:'severity 严重度'},{t:'rationale 可解释理由'}] },
  ];
  const cw=250, gap=(W-40-cw*stages.length)/(stages.length-1), top=92, ch=246;
  let body=`<text x="${W/2}" y="44" text-anchor="middle" style="font-size:26px;font-weight:bold;font-family:${SERIF};" fill="#111827">价值手册 → 系统提示 → 守护模型 → 结构化判断</text>`;
  let x=20;
  stages.forEach((st,i)=>{
    body += card(x, top, cw, ch, st.a, st.t, st.l);
    body += badge(x+22, top+23, i+1, st.a);
    if(i<stages.length-1) body += arrow(x+cw+8, top+ch/2, x+cw+gap-8, '#9ca3af');
    x += cw+gap;
  });
  const svg=`<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}"><rect width="${W}" height="${H}" fill="#ffffff"/>${body}</svg>`;
  rasterize(svg, path.join(FIG,'fig1_system.png'));
}

// ============ FIG2: training & eval pipeline ============
function fig2(){
  const W=1360, H=360;
  const stages=[
    { a:'#3b82f6', t:'数据汇编', l:[{t:'9 个公开数据集',big:true},{t:'映射为统一格式'},{t:'文本 + 图像',muted:true}] },
    { a:'#06b6d4', t:'均衡混合', l:[{t:'train_70k_mix',big:true},{t:'89,752 条'},{t:'守护 + 辅助',muted:true}] },
    { a:'#8b5cf6', t:'LoRA 微调', l:[{t:'MoE r64 / α128',big:true},{t:'ZeRO-2 · flash-attn'},{t:'冻结 ViT',muted:true}] },
    { a:'#f59e0b', t:'检查点选择', l:[{t:'按留出指标',big:true},{t:'非训练损失'},{t:'规避过拟合',muted:true}] },
    { a:'#ec4899', t:'合并部署', l:[{t:'merge LoRA',big:true},{t:'16 shards'},{t:'独立权重',muted:true}] },
    { a:'#10b981', t:'vLLM 评测', l:[{t:'留出集 18,637',big:true},{t:'+ 多公开基准'},{t:'5 模型对照',muted:true}] },
  ];
  const cw=200, gap=(W-40-cw*stages.length)/(stages.length-1), top=88, ch=214;
  let body=`<text x="${W/2}" y="42" text-anchor="middle" style="font-size:25px;font-weight:bold;font-family:${SERIF};" fill="#111827">训练与评测流程：数据 → 混合 → LoRA/ZeRO-2 → 选择 → 合并 → 评测</text>`;
  let x=20;
  stages.forEach((st,i)=>{
    body += card(x, top, cw, ch, st.a, st.t, st.l);
    body += badge(x+20, top+22, i+1, st.a);
    if(i<stages.length-1) body += arrow(x+cw+6, top+ch/2, x+cw+gap-6, '#9ca3af');
    x += cw+gap;
  });
  const svg=`<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}"><rect width="${W}" height="${H}" fill="#ffffff"/>${body}</svg>`;
  rasterize(svg, path.join(FIG,'fig2_pipeline.png'));
}

fig1();
fig2();
console.log('DONE diagrams');
