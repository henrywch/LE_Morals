# Figure generators (ECharts SSR → SVG → PNG)

Publication-quality figures for `LE_Morals_paper.docx`. Rendered offline-capable via
ECharts server-side SVG + `@resvg/resvg-js` (no headless browser needed; CJK via Noto Sans/Serif CJK SC).

## Build
```bash
npm install echarts@5.5.1 @resvg/resvg-js   # one-time
node charts.js      # data charts -> doc/figures/*.png
node diagrams.js    # flow diagrams (fig1 system, fig2 pipeline)
```

## Outputs (all 2× scale, CJK-labeled)
- fig1_system.png — value-handbook architecture flow (SVG)
- fig2_pipeline.png — training/eval pipeline flow (SVG)
- fig_data_sankey.png — data flow: role → modality → label (ECharts sankey)
- fig_data_rose.png — harm-category distribution, nightingale rose by core value
- fig3_checkpoint_curve.png — checkpoint selection / over-fit line
- fig_heldout_radar.png — headline radar: v2-60 vs base
- fig4a_radar_f1.png — classifier F1 radar (5 models)
- fig4b_recall.png — must-flag recall grouped bars

Note: ECharts clips series to its layout rect; `charts.js` strips the `clip-path`
from the SVG so right-side sankey labels render fully.
