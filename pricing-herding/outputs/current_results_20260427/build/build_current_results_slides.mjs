import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..', '..');
const OUT_DIR = path.join(ROOT, 'outputs', 'current_results_20260427');
const SUMMARY_PATH = path.join(OUT_DIR, 'summary.json');
const SLIDE_SIZE = { width: 1280, height: 720 };
const PREVIEW_SCALE = 2;

const PALETTE = {
  bg: '#F5F1E8',
  card: '#FFFDF8',
  panel: '#FBF7EF',
  text: '#1B263B',
  muted: '#6A7280',
  line: '#D8D0C4',
  accent1: '#D96C45',
  accent2: '#1F8A8A',
  accent3: '#C5A46D',
  accent4: '#7C5C2E',
  soft1: '#D96C451A',
  soft2: '#1F8A8A18',
  soft3: '#C5A46D20',
  navySoft: '#1B263B12',
};

const FONT = {
  cn: { title: 'PingFang SC', body: 'PingFang SC' },
  en: { title: 'Avenir Next Condensed', body: 'Avenir Next' },
};

const PILOT_ORDER = ['claude_35_sonnet', 'llama_3_70b', 'gpt_4_turbo', 'gpt_4o', 'gemma2_9b'];
const TWO_ORDER = ['llama_3b', 'gemma_12b'];

function pctDelta(a, b) {
  return (a - b).toFixed(1);
}

async function loadSummary() {
  return JSON.parse(await fs.readFile(SUMMARY_PATH, 'utf8'));
}

function shapeText(shape, text, style = {}) {
  shape.text = Array.isArray(text) ? text : String(text);
  shape.text.typeface = style.typeface;
  shape.text.fontSize = style.fontSize;
  shape.text.bold = !!style.bold;
  shape.text.color = style.color;
  shape.text.alignment = style.alignment || 'left';
  shape.text.verticalAlignment = style.verticalAlignment || 'middle';
  shape.text.insets = style.insets || { left: 10, right: 10, top: 8, bottom: 8 };
  if (style.autoFit) shape.text.autoFit = style.autoFit;
  if (style.italic) shape.text.italic = true;
  return shape;
}

function addBox(slide, { left, top, width, height, fill = PALETTE.card, lineFill = PALETTE.line, lineWidth = 1.2, geometry = 'roundRect' }) {
  return slide.shapes.add({
    geometry,
    position: { left, top, width, height },
    fill,
    line: { width: lineWidth, fill: lineFill, style: 'solid' },
  });
}

function addText(slide, { left, top, width, height, text, typeface, fontSize, color = PALETTE.text, bold = false, alignment = 'left', verticalAlignment = 'top', fill = PALETTE.bg, lineWidth = 0, autoFit = 'shrinkText', insets }) {
  const shape = slide.shapes.add({
    geometry: 'rect',
    position: { left, top, width, height },
    fill,
    line: { width: lineWidth, fill },
  });
  return shapeText(shape, text, { typeface, fontSize, color, bold, alignment, verticalAlignment, autoFit, insets });
}

function addBackdrop(slide, lang, index) {
  const bg = slide.background;
  bg.fill = PALETTE.bg;

  addBox(slide, { left: -80, top: -90, width: 380, height: 280, fill: PALETTE.soft1, lineWidth: 0, geometry: 'ellipse' });
  addBox(slide, { left: 1010, top: -40, width: 260, height: 220, fill: PALETTE.soft2, lineWidth: 0, geometry: 'ellipse' });
  addBox(slide, { left: 980, top: 560, width: 360, height: 220, fill: PALETTE.soft3, lineWidth: 0, geometry: 'ellipse' });
  addBox(slide, { left: 50, top: 640, width: 220, height: 40, fill: PALETTE.navySoft, lineWidth: 0, geometry: 'roundRect' });

  addText(slide, {
    left: 1080,
    top: 28,
    width: 150,
    height: 36,
    text: `${String(index).padStart(2, '0')} / 07`,
    typeface: FONT[lang].body,
    fontSize: 15,
    color: PALETTE.muted,
    alignment: 'right',
    verticalAlignment: 'middle',
    fill: PALETTE.bg,
    lineWidth: 0,
  });
}

function addTitleBlock(slide, lang, { kicker, title, subtitle }) {
  addText(slide, {
    left: 88,
    top: 48,
    width: 520,
    height: 26,
    text: kicker,
    typeface: FONT[lang].body,
    fontSize: 13,
    color: PALETTE.accent1,
    bold: true,
    fill: PALETTE.bg,
    lineWidth: 0,
    verticalAlignment: 'middle',
  });
  addText(slide, {
    left: 86,
    top: 80,
    width: 760,
    height: 86,
    text: title,
    typeface: FONT[lang].title,
    fontSize: lang === 'cn' ? 34 : 36,
    color: PALETTE.text,
    bold: true,
    fill: PALETTE.bg,
    lineWidth: 0,
    verticalAlignment: 'top',
  });
  addText(slide, {
    left: 90,
    top: 142,
    width: 880,
    height: 44,
    text: subtitle,
    typeface: FONT[lang].body,
    fontSize: 16,
    color: PALETTE.muted,
    fill: PALETTE.bg,
    lineWidth: 0,
    verticalAlignment: 'top',
  });
  slide.shapes.add({
    geometry: 'rect',
    position: { left: 90, top: 186, width: 140, height: 4 },
    fill: PALETTE.accent1,
    line: { width: 0, fill: PALETTE.accent1 },
  });
}

function addFooter(slide, lang, text) {
  addText(slide, {
    left: 90,
    top: 684,
    width: 1120,
    height: 20,
    text,
    typeface: FONT[lang].body,
    fontSize: 10,
    color: PALETTE.muted,
    fill: PALETTE.bg,
    lineWidth: 0,
    verticalAlignment: 'middle',
  });
}

function addStatCard(slide, lang, { left, top, width, height, value, label, note, accent = PALETTE.accent1 }) {
  addBox(slide, { left, top, width, height, fill: PALETTE.card, lineFill: accent, lineWidth: 1.4 });
  slide.shapes.add({
    geometry: 'rect',
    position: { left: left + 18, top: top + 16, width: 42, height: 4 },
    fill: accent,
    line: { width: 0, fill: accent },
  });
  addText(slide, {
    left: left + 16,
    top: top + 28,
    width: width - 32,
    height: 44,
    text: value,
    typeface: FONT[lang].title,
    fontSize: 28,
    color: PALETTE.text,
    bold: true,
    fill: PALETTE.card,
    lineWidth: 0,
    verticalAlignment: 'middle',
  });
  addText(slide, {
    left: left + 16,
    top: top + 74,
    width: width - 32,
    height: 40,
    text: label,
    typeface: FONT[lang].body,
    fontSize: 14,
    color: PALETTE.text,
    bold: true,
    fill: PALETTE.card,
    lineWidth: 0,
    verticalAlignment: 'top',
  });
  addText(slide, {
    left: left + 16,
    top: top + 114,
    width: width - 32,
    height: height - 126,
    text: note,
    typeface: FONT[lang].body,
    fontSize: 11,
    color: PALETTE.muted,
    fill: PALETTE.card,
    lineWidth: 0,
    verticalAlignment: 'top',
  });
}

function addInfoCard(slide, lang, { left, top, width, height, title, body, accent = PALETTE.accent2, fill = PALETTE.card }) {
  addBox(slide, { left, top, width, height, fill, lineFill: PALETTE.line, lineWidth: 1.1 });
  slide.shapes.add({
    geometry: 'rect',
    position: { left: left + 18, top: top + 16, width: 36, height: 4 },
    fill: accent,
    line: { width: 0, fill: accent },
  });
  addText(slide, {
    left: left + 16,
    top: top + 24,
    width: width - 32,
    height: 30,
    text: title,
    typeface: FONT[lang].body,
    fontSize: 16,
    color: PALETTE.text,
    bold: true,
    fill,
    lineWidth: 0,
    verticalAlignment: 'middle',
  });
  addText(slide, {
    left: left + 16,
    top: top + 56,
    width: width - 32,
    height: height - 68,
    text: body,
    typeface: FONT[lang].body,
    fontSize: 13,
    color: PALETTE.muted,
    fill,
    lineWidth: 0,
    verticalAlignment: 'top',
  });
}

function addBanner(slide, lang, { left, top, width, height, text, fill = PALETTE.panel, accent = PALETTE.accent3 }) {
  addBox(slide, { left, top, width, height, fill, lineFill: accent, lineWidth: 1.1 });
  slide.shapes.add({
    geometry: 'roundRect',
    position: { left: left + 18, top: top + 14, width: 86, height: height - 28 },
    fill: accent,
    line: { width: 0, fill: accent },
  });
  addText(slide, {
    left: left + 18,
    top: top + 14,
    width: 86,
    height: height - 28,
    text: lang === 'cn' ? '说明' : 'Note',
    typeface: FONT[lang].body,
    fontSize: 13,
    color: '#FFFFFF',
    bold: true,
    alignment: 'center',
    verticalAlignment: 'middle',
    fill: accent,
    lineWidth: 0,
  });
  addText(slide, {
    left: left + 118,
    top: top + 10,
    width: width - 136,
    height: height - 20,
    text,
    typeface: FONT[lang].body,
    fontSize: 13,
    color: PALETTE.text,
    fill,
    lineWidth: 0,
    verticalAlignment: 'middle',
  });
}

function addChartPanel(slide, { left, top, width, height }) {
  addBox(slide, { left, top, width, height, fill: PALETTE.card, lineFill: PALETTE.line, lineWidth: 1.0 });
}

function styleBarChart(chart, lang, yMax = 100, legend = true) {
  chart.barOptions.direction = 'column';
  chart.hasLegend = legend;
  chart.legend.position = 'bottom';
  chart.yAxis.minimumScale = 0;
  chart.yAxis.maximumScale = yMax;
  chart.yAxis.majorUnit = 20;
  chart.dataLabels.showValue = true;
  chart.dataLabels.position = 'outEnd';
  chart.titleTextStyle.typeface = FONT[lang].body;
  chart.legend.textStyle.typeface = FONT[lang].body;
  chart.xAxis.textStyle.typeface = FONT[lang].body;
  chart.yAxis.textStyle.typeface = FONT[lang].body;
  chart.dataLabels.textStyle.typeface = FONT[lang].body;
  chart.titleTextStyle.fontSize = 12;
  chart.legend.textStyle.fontSize = 11;
  chart.xAxis.textStyle.fontSize = 11;
  chart.yAxis.textStyle.fontSize = 11;
  chart.dataLabels.textStyle.fontSize = 10;
}

function styleLineChart(chart, lang, yMax = 100) {
  chart.lineOptions.grouping = 'standard';
  chart.lineOptions.smooth = false;
  chart.hasLegend = true;
  chart.legend.position = 'bottom';
  chart.yAxis.minimumScale = 0;
  chart.yAxis.maximumScale = yMax;
  chart.yAxis.majorUnit = 10;
  chart.titleTextStyle.typeface = FONT[lang].body;
  chart.legend.textStyle.typeface = FONT[lang].body;
  chart.xAxis.textStyle.typeface = FONT[lang].body;
  chart.yAxis.textStyle.typeface = FONT[lang].body;
  chart.legend.textStyle.fontSize = 11;
  chart.xAxis.textStyle.fontSize = 11;
  chart.yAxis.textStyle.fontSize = 11;
}

function mapByKey(rows) {
  return Object.fromEntries(rows.map((row) => [row.key, row]));
}

function createDeckText(lang, summary) {
  const cn = lang === 'cn';
  const twoMap = mapByKey(summary.two_model.models);
  const pilotMap = mapByKey(summary.pilot.models);
  const cleanCounts = summary.repo_status.partial_clean_extension.counts_by_model;
  const sym = summary.two_model.urns.find((x) => x.urn === 'symmetric');
  const asym = summary.two_model.urns.find((x) => x.urn === 'asymmetric');

  return {
    cover: {
      kicker: 'LLM HERDING / CURRENT SNAPSHOT',
      title: cn ? 'LLM Herding 当前结果梳理' : 'LLM Herding: Current Results Snapshot',
      subtitle: cn ? '基于本地仓库快照（2026-04-27）的结果汇报' : 'A repo-audited update based on the local project snapshot (2026-04-27).',
      note: cn
        ? '这份 deck 只汇报已核对的本地 CSV / tables；不直接沿用 `paper/main.tex` 里尚未同步到数据表的更大样本数字。'
        : 'This deck reports only the audited local CSV/tables; it does not directly inherit the larger sample counts already written into `paper/main.tex`.',
    },
    repo: {
      kicker: 'REPO STATE / SOURCES',
      title: cn ? '现在仓库里有什么结果' : 'What Results Exist in the Repo Right Now',
      subtitle: cn ? '当前 repo 同时包含 pilot、完整扩展、部分扩展三层证据。' : 'The local repository currently contains a stable pilot, a complete larger 2-model sample, and a partial extension.',
      cards: [
        {
          title: cn ? 'A. 已完成的 5 模型 pilot' : 'A. Completed 5-model pilot',
          body: cn ? '5 个模型，300 个决策\n每个模型 60 个决策\n最适合做横向模型比较' : '5 models, 300 decisions\n60 decisions per model\nBest source for clean cross-model comparison',
          accent: PALETTE.accent1,
        },
        {
          title: cn ? 'B. 已完成的 2 模型扩展' : 'B. Completed larger 2-model sample',
          body: cn ? 'Llama-3.2-3B vs Gemma-3-12B\n各 540 个决策，共 1,080\n当前最稳的高 N 样本' : 'Llama-3.2-3B vs Gemma-3-12B\n540 decisions each, 1,080 total\nCurrently the cleanest higher-N sample',
          accent: PALETTE.accent2,
        },
        {
          title: cn ? 'C. 部分完成的 clean 扩展' : 'C. Partial clean extension',
          body: cn
            ? `Llama-3.2-3B: ${cleanCounts.llama_3b}\nGemma-3-12B: ${cleanCounts.gemma_12b}\nLlama-3.3-70B: ${cleanCounts.llama_70b}\nGemma-3-27B: ${cleanCounts.gemma_27b}`
            : `Llama-3.2-3B: ${cleanCounts.llama_3b}\nGemma-3-12B: ${cleanCounts.gemma_12b}\nLlama-3.3-70B: ${cleanCounts.llama_70b}\nGemma-3-27B: ${cleanCounts.gemma_27b}`,
          accent: PALETTE.accent3,
        },
        {
          title: cn ? 'D. 仓库同步状态' : 'D. Synchronization status',
          body: cn
            ? 'README / RESULTS_SUMMARY 仍以 300-decision pilot 为主；`paper/main.tex` 已写到更大样本，仍需与本地 CSV / tables 完全同步。'
            : 'README / RESULTS_SUMMARY still center the 300-decision pilot; `paper/main.tex` has already moved to a larger sample narrative and still needs full synchronization with local CSV/tables.',
          accent: PALETTE.accent4,
        },
      ],
      banner: cn ? '因此：本 deck 采用“已审计的本地数据优先”原则。' : 'Therefore this deck follows an “audited local data first” rule.',
    },
    pilot: {
      kicker: 'PILOT / CROSS-MODEL VIEW',
      title: cn ? '稳定 pilot：5 模型横向对比' : 'Stable Pilot: 5-Model Comparison',
      subtitle: cn ? '300 个决策，模型差异非常大。' : '300 decisions, with substantial cross-model heterogeneity.',
      overallChip: cn ? `pilot overall · Bayesian ${summary.pilot.overall.bayesian}% · accuracy ${summary.pilot.overall.accuracy}%` : `pilot overall · Bayesian ${summary.pilot.overall.bayesian}% · accuracy ${summary.pilot.overall.accuracy}%`,
      cards: [
        {
          title: cn ? 'Claude 悖论' : 'The Claude paradox',
          body: cn
            ? `Bayesian ${pilotMap.claude_35_sonnet.bayesian}%\nAccuracy ${pilotMap.claude_35_sonnet.accuracy}%\nRealized cascade ${pilotMap.claude_35_sonnet.realized_cascade}%`
            : `Bayesian ${pilotMap.claude_35_sonnet.bayesian}%\nAccuracy ${pilotMap.claude_35_sonnet.accuracy}%\nRealized cascade ${pilotMap.claude_35_sonnet.realized_cascade}%`,
        },
        {
          title: cn ? 'LLaMA-70B 最独立' : 'LLaMA-70B is most independent',
          body: cn
            ? `Cascade opportunity ${pilotMap.llama_3_70b.cascade_possible}%\nRealized cascade ${pilotMap.llama_3_70b.realized_cascade}%\n在有 herd 机会时也不跟随。`
            : `Cascade opportunity ${pilotMap.llama_3_70b.cascade_possible}%\nRealized cascade ${pilotMap.llama_3_70b.realized_cascade}%\nIt still refuses to herd when a cascade is feasible.`,
        },
        {
          title: cn ? 'pilot 启示' : 'Pilot takeaway',
          body: cn
            ? 'LLM 之间不只是“强弱差异”，\n而是 social-learning style 明显不同。'
            : 'The models differ not just in capability,\nbut in their social-learning style.',
        },
      ],
    },
    twoModel: {
      kicker: 'HIGHER N / COMPLETE SAMPLE',
      title: cn ? '更大样本：2 模型完整扩展' : 'Larger Complete Sample: 2-Model Expansion',
      subtitle: cn ? '1,080 个决策后，Llama-3.2-3B 整体优于 Gemma-3-12B。' : 'With 1,080 decisions, Llama-3.2-3B outperforms Gemma-3-12B on most headline metrics.',
      card1: cn
        ? `Bayesian +${pctDelta(twoMap.llama_3b.bayesian, twoMap.gemma_12b.bayesian)}pp\nReverse cascade ${twoMap.llama_3b.reverse}% vs ${twoMap.gemma_12b.reverse}%`
        : `Bayesian +${pctDelta(twoMap.llama_3b.bayesian, twoMap.gemma_12b.bayesian)}pp\nReverse cascade ${twoMap.llama_3b.reverse}% vs ${twoMap.gemma_12b.reverse}%`,
      card2: cn
        ? `Gemma-3-12B 的 realized cascade 达到 ${twoMap.gemma_12b.realized_cascade}%\n明显高于 Llama-3.2-3B 的 ${twoMap.llama_3b.realized_cascade}%`
        : `Gemma-3-12B reaches ${twoMap.gemma_12b.realized_cascade}% realized cascades\nversus ${twoMap.llama_3b.realized_cascade}% for Llama-3.2-3B`,
      card3: cn
        ? '样本变大后，accuracy 都接近 50%，\n说明高 N 评估下任务比 pilot 看起来更难。'
        : 'With more repetitions, both models hover around 50% accuracy,\nsuggesting the task looks harder under higher-N evaluation.',
    },
    treatment: {
      kicker: 'TREATMENT EFFECT / URN STRUCTURE',
      title: cn ? '最稳健的处理效应：非对称 urn 更难' : 'Most Robust Effect: Asymmetric Urns Are Harder',
      subtitle: cn ? '从 symmetric 到 asymmetric，理性下降、错误 herd 风险上升。' : 'Moving from symmetric to asymmetric urns lowers rationality and raises the risk of wrong herding.',
      chips: [
        cn ? `Bayesian ${sym.bayesian}% → ${asym.bayesian}%  (${(asym.bayesian - sym.bayesian).toFixed(1)}pp)` : `Bayesian ${sym.bayesian}% → ${asym.bayesian}%  (${(asym.bayesian - sym.bayesian).toFixed(1)}pp)`,
        cn ? `Cascade opportunity ${sym.cascade_possible}% → ${asym.cascade_possible}%  (+${(asym.cascade_possible - sym.cascade_possible).toFixed(1)}pp)` : `Cascade opportunity ${sym.cascade_possible}% → ${asym.cascade_possible}%  (+${(asym.cascade_possible - sym.cascade_possible).toFixed(1)}pp)`,
        cn ? '同方向结果在 300-decision pilot 里已经先出现。' : 'The same direction already appears in the 300-decision pilot.',
      ],
    },
    position: {
      kicker: 'POSITION EFFECT / HERD PRESSURE',
      title: cn ? '级联从第 3-4 位开始明显出现' : 'Cascades Become Salient Around Positions 3-4',
      subtitle: cn ? '历史信息越长，后位次越容易被 herd pressure 放大。' : 'As history accumulates, later positions face stronger herd pressure.',
      cards: [
        {
          title: 'Pos 1',
          body: cn ? 'cascade possible = 0%\n没有历史就没有 herd 机会。' : 'cascade possible = 0%\nNo history means no herding opportunity.',
        },
        {
          title: 'Pos 4',
          body: cn ? `actual cascade = ${summary.two_model.positions[3].cascade_total}%\n是完整样本里的峰值。` : `actual cascade = ${summary.two_model.positions[3].cascade_total}%\nThis is the peak in the completed sample.`,
        },
        {
          title: 'Pos 6',
          body: cn ? `reverse cascade = ${summary.two_model.positions[5].reverse}%\naccuracy = ${summary.two_model.positions[5].accuracy}%` : `reverse cascade = ${summary.two_model.positions[5].reverse}%\naccuracy = ${summary.two_model.positions[5].accuracy}%`,
        },
      ],
    },
    close: {
      kicker: 'BOTTOM LINE / NEXT STEPS',
      title: cn ? '当前结论与下一步' : 'Bottom Line and Next Steps',
      subtitle: cn ? '今天能直接讲的结论，以及下一轮最该补的工作。' : 'What is safe to say now, and what the next iteration should fix.',
      leftTitle: cn ? '今天可以直接讲' : 'What we can already say',
      rightTitle: cn ? '下一轮最该补' : 'What to do next',
      leftBody: cn
        ? [
            'LLM 确实会 herd，而且模型间差异非常大。',
            '信息更模糊的 asymmetric urn 会系统性削弱 Bayesian compliance。',
            '更大样本并没有自动带来更高 accuracy，social context 很关键。',
          ]
        : [
            'LLMs do herd, and the cross-model differences are large.',
            'More ambiguous asymmetric urns systematically weaken Bayesian compliance.',
            'A larger sample does not automatically translate into higher accuracy; social context matters.',
          ],
      rightBody: cn
        ? [
            '补齐 70B / 27B / Mistral 等剩余样本，统一到同一版 tables。',
            '把 README、paper、CSV、figures 同步到一致版本。',
            '测试 loss domain、prompt intervention、anti-herding 机制。',
          ]
        : [
            'Finish the remaining 70B / 27B / Mistral samples and unify the tables.',
            'Synchronize README, paper, CSVs, and figures to the same state.',
            'Test a loss domain, prompt interventions, and explicit anti-herding mechanisms.',
          ],
      note: cn ? '本次交付：中文版 / 英文版可编辑 PPTX + PDF。' : 'This run delivers editable Chinese and English PPTX decks plus matching PDFs.',
    },
  };
}

function addBulletBlock(slide, lang, { left, top, width, lineHeight, items, color = PALETTE.text, fill = PALETTE.card }) {
  items.forEach((item, idx) => {
    addText(slide, {
      left,
      top: top + idx * lineHeight,
      width,
      height: lineHeight,
      text: `${lang === 'cn' ? '•' : '•'} ${item}`,
      typeface: FONT[lang].body,
      fontSize: 15,
      color,
      fill,
      lineWidth: 0,
      verticalAlignment: 'middle',
    });
  });
}

function buildCover(slide, lang, summary, text) {
  addBackdrop(slide, lang, 1);
  addTitleBlock(slide, lang, text.cover);

  addText(slide, {
    left: 90,
    top: 250,
    width: 560,
    height: 120,
    text: lang === 'cn'
      ? '这个版本把 repo 里真正落地到本地 CSV / tables 的结果重新梳理一遍：\n先讲稳定 pilot，再讲高 N 完整样本，最后讲最稳健的处理效应。'
      : 'This version re-organizes only the results that are already grounded in local CSV/tables: first the stable pilot, then the higher-N completed sample, and finally the most robust treatment effect.',
    typeface: FONT[lang].body,
    fontSize: 20,
    color: PALETTE.text,
    fill: PALETTE.bg,
    lineWidth: 0,
    verticalAlignment: 'top',
  });

  addStatCard(slide, lang, {
    left: 770,
    top: 116,
    width: 190,
    height: 150,
    value: `${summary.repo_status.pilot_complete.models}`,
    label: lang === 'cn' ? '稳定 pilot 模型数' : 'Pilot models',
    note: lang === 'cn' ? '已完成横向对比' : 'Clean cross-model snapshot',
    accent: PALETTE.accent1,
  });
  addStatCard(slide, lang, {
    left: 980,
    top: 116,
    width: 210,
    height: 150,
    value: `${summary.repo_status.two_model_complete.n}`,
    label: lang === 'cn' ? '完整扩展 decisions' : 'Completed-sample decisions',
    note: lang === 'cn' ? '2 模型 × 1,080 决策' : '2 models, 1,080 decisions',
    accent: PALETTE.accent2,
  });
  addStatCard(slide, lang, {
    left: 770,
    top: 286,
    width: 190,
    height: 150,
    value: `${summary.repo_status.partial_clean_extension.models}`,
    label: lang === 'cn' ? 'clean 扩展模型数' : 'Clean extension models',
    note: lang === 'cn' ? '其中 2 个已完整、2 个部分完成' : '2 complete and 2 partial',
    accent: PALETTE.accent3,
  });
  addStatCard(slide, lang, {
    left: 980,
    top: 286,
    width: 210,
    height: 150,
    value: `${summary.repo_status.partial_clean_extension.n}`,
    label: lang === 'cn' ? '当前 clean decisions' : 'Current clean decisions',
    note: lang === 'cn' ? 'partial extension 的本地审计结果' : 'Audited local extension count',
    accent: PALETTE.accent4,
  });

  addBanner(slide, lang, {
    left: 90,
    top: 500,
    width: 1100,
    height: 90,
    text: text.cover.note,
    fill: PALETTE.panel,
    accent: PALETTE.accent3,
  });

  addFooter(slide, lang, `Source: local repo snapshot ${summary.snapshot_date}; main audited inputs are data/experiment_results.csv, data/experiment_results_2models.csv, and data/experiment_results_clean.csv.`);
}

function buildRepoSlide(slide, lang, text) {
  addBackdrop(slide, lang, 2);
  addTitleBlock(slide, lang, text.repo);

  const positions = [
    { left: 90, top: 230 },
    { left: 650, top: 230 },
    { left: 90, top: 420 },
    { left: 650, top: 420 },
  ];
  text.repo.cards.forEach((card, idx) => {
    addInfoCard(slide, lang, {
      left: positions[idx].left,
      top: positions[idx].top,
      width: 520,
      height: 150,
      title: card.title,
      body: card.body,
      accent: card.accent,
      fill: idx === 3 ? PALETTE.panel : PALETTE.card,
    });
  });

  addBanner(slide, lang, {
    left: 90,
    top: 612,
    width: 1080,
    height: 54,
    text: text.repo.banner,
    fill: PALETTE.card,
    accent: PALETTE.accent2,
  });

  addFooter(slide, lang, 'Source: README.md, RESULTS_SUMMARY.md, paper/main.tex, and audited local CSV/tables in the repository.');
}

function buildPilotSlide(slide, lang, summary, text) {
  addBackdrop(slide, lang, 3);
  addTitleBlock(slide, lang, text.pilot);

  addBox(slide, { left: 92, top: 206, width: 350, height: 58, fill: PALETTE.card, lineFill: PALETTE.line, lineWidth: 1.0 });
  slide.shapes.add({
    geometry: 'rect',
    position: { left: 110, top: 224, width: 36, height: 4 },
    fill: PALETTE.accent1,
    line: { width: 0, fill: PALETTE.accent1 },
  });
  addText(slide, {
    left: 110,
    top: 232,
    width: 310,
    height: 22,
    text: text.pilot.overallChip,
    typeface: FONT[lang].body,
    fontSize: 13,
    color: PALETTE.text,
    fill: PALETTE.card,
    lineWidth: 0,
    verticalAlignment: 'middle',
  });

  addChartPanel(slide, { left: 90, top: 280, width: 760, height: 350 });
  const chart = slide.charts.add('bar');
  chart.position = { left: 118, top: 304, width: 710, height: 295 };
  styleBarChart(chart, lang, 100, true);
  chart.categories = ['Claude', 'LLaMA-70B', 'GPT-4T', 'GPT-4o', 'Gemma-2-9B'];
  const pilotMap = mapByKey(summary.pilot.models);
  const sBayesian = chart.series.add(lang === 'cn' ? 'Bayesian' : 'Bayesian');
  sBayesian.values = PILOT_ORDER.map((key) => pilotMap[key].bayesian);
  sBayesian.fill = PALETTE.accent1;
  const sAccuracy = chart.series.add(lang === 'cn' ? 'Accuracy' : 'Accuracy');
  sAccuracy.values = PILOT_ORDER.map((key) => pilotMap[key].accuracy);
  sAccuracy.fill = PALETTE.accent2;
  const sCascade = chart.series.add(lang === 'cn' ? 'Realized cascade' : 'Realized cascade');
  sCascade.values = PILOT_ORDER.map((key) => pilotMap[key].realized_cascade);
  sCascade.fill = PALETTE.accent3;

  addInfoCard(slide, lang, { left: 880, top: 276, width: 310, height: 112, title: text.pilot.cards[0].title, body: text.pilot.cards[0].body, accent: PALETTE.accent1 });
  addInfoCard(slide, lang, { left: 880, top: 398, width: 310, height: 112, title: text.pilot.cards[1].title, body: text.pilot.cards[1].body, accent: PALETTE.accent2 });
  addInfoCard(slide, lang, { left: 880, top: 520, width: 310, height: 112, title: text.pilot.cards[2].title, body: text.pilot.cards[2].body, accent: PALETTE.accent3 });

  addFooter(slide, lang, 'Source: data/experiment_results.csv (5-model pilot, 300 decisions).');
}

function buildTwoModelSlide(slide, lang, summary, text) {
  addBackdrop(slide, lang, 4);
  addTitleBlock(slide, lang, text.twoModel);

  addChartPanel(slide, { left: 90, top: 236, width: 760, height: 370 });
  const chart = slide.charts.add('bar');
  chart.position = { left: 120, top: 258, width: 710, height: 314 };
  styleBarChart(chart, lang, 100, true);
  chart.categories = lang === 'cn' ? ['Bayesian', 'Accuracy', 'Realized cascade', 'Reverse cascade'] : ['Bayesian', 'Accuracy', 'Realized cascade', 'Reverse cascade'];
  const twoMap = mapByKey(summary.two_model.models);
  const sLlama = chart.series.add('Llama-3.2-3B');
  sLlama.values = [twoMap.llama_3b.bayesian, twoMap.llama_3b.accuracy, twoMap.llama_3b.realized_cascade, twoMap.llama_3b.reverse];
  sLlama.fill = PALETTE.accent1;
  const sGemma = chart.series.add('Gemma-3-12B');
  sGemma.values = [twoMap.gemma_12b.bayesian, twoMap.gemma_12b.accuracy, twoMap.gemma_12b.realized_cascade, twoMap.gemma_12b.reverse];
  sGemma.fill = PALETTE.accent2;

  addInfoCard(slide, lang, { left: 880, top: 238, width: 310, height: 116, title: 'Llama-3.2-3B', body: text.twoModel.card1, accent: PALETTE.accent1 });
  addInfoCard(slide, lang, { left: 880, top: 366, width: 310, height: 116, title: 'Gemma-3-12B', body: text.twoModel.card2, accent: PALETTE.accent2 });
  addInfoCard(slide, lang, { left: 880, top: 494, width: 310, height: 128, title: lang === 'cn' ? '解释' : 'Interpretation', body: text.twoModel.card3, accent: PALETTE.accent3 });

  addFooter(slide, lang, 'Source: data/experiment_results_2models.csv (completed 2-model sample, 1,080 decisions).');
}

function buildTreatmentSlide(slide, lang, summary, text) {
  addBackdrop(slide, lang, 5);
  addTitleBlock(slide, lang, text.treatment);

  addChartPanel(slide, { left: 90, top: 240, width: 1100, height: 285 });
  const chart = slide.charts.add('bar');
  chart.position = { left: 118, top: 262, width: 1045, height: 228 };
  styleBarChart(chart, lang, 100, true);
  chart.categories = ['Bayesian', 'Accuracy', 'Cascade opp.', 'Reverse cascade'];
  const sym = summary.two_model.urns.find((x) => x.urn === 'symmetric');
  const asym = summary.two_model.urns.find((x) => x.urn === 'asymmetric');
  const s1 = chart.series.add(lang === 'cn' ? 'Symmetric' : 'Symmetric');
  s1.values = [sym.bayesian, sym.accuracy, sym.cascade_possible, sym.reverse];
  s1.fill = PALETTE.accent2;
  const s2 = chart.series.add(lang === 'cn' ? 'Asymmetric' : 'Asymmetric');
  s2.values = [asym.bayesian, asym.accuracy, asym.cascade_possible, asym.reverse];
  s2.fill = PALETTE.accent1;

  addInfoCard(slide, lang, { left: 90, top: 540, width: 340, height: 96, title: lang === 'cn' ? '信号质量' : 'Signal quality', body: text.treatment.chips[0], accent: PALETTE.accent1 });
  addInfoCard(slide, lang, { left: 470, top: 540, width: 340, height: 96, title: lang === 'cn' ? '级联压力' : 'Cascade pressure', body: text.treatment.chips[1], accent: PALETTE.accent2 });
  addInfoCard(slide, lang, { left: 850, top: 540, width: 340, height: 96, title: lang === 'cn' ? '复现备注' : 'Replication note', body: text.treatment.chips[2], accent: PALETTE.accent3 });

  addFooter(slide, lang, 'Source: data/experiment_results_2models.csv; direction cross-checks against the 5-model pilot in data/experiment_results.csv.');
}

function buildPositionSlide(slide, lang, summary, text) {
  addBackdrop(slide, lang, 6);
  addTitleBlock(slide, lang, text.position);

  addChartPanel(slide, { left: 90, top: 238, width: 760, height: 360 });
  const chart = slide.charts.add('line');
  chart.position = { left: 118, top: 260, width: 710, height: 304 };
  styleLineChart(chart, lang, 50);
  chart.categories = summary.two_model.positions.map((x) => String(x.position));
  const sPossible = chart.series.add(lang === 'cn' ? 'Cascade possible' : 'Cascade possible');
  sPossible.values = summary.two_model.positions.map((x) => x.cascade_possible);
  sPossible.stroke = { width: 3, style: 'solid', fill: PALETTE.accent3 };
  sPossible.fill = PALETTE.accent3;
  const sActual = chart.series.add(lang === 'cn' ? 'Actual cascade' : 'Actual cascade');
  sActual.values = summary.two_model.positions.map((x) => x.cascade_total);
  sActual.stroke = { width: 3, style: 'solid', fill: PALETTE.accent1 };
  sActual.fill = PALETTE.accent1;

  addInfoCard(slide, lang, { left: 880, top: 242, width: 310, height: 110, title: text.position.cards[0].title, body: text.position.cards[0].body, accent: PALETTE.accent2 });
  addInfoCard(slide, lang, { left: 880, top: 366, width: 310, height: 110, title: text.position.cards[1].title, body: text.position.cards[1].body, accent: PALETTE.accent1 });
  addInfoCard(slide, lang, { left: 880, top: 490, width: 310, height: 126, title: text.position.cards[2].title, body: text.position.cards[2].body, accent: PALETTE.accent3 });

  addFooter(slide, lang, 'Source: position-level aggregation from data/experiment_results_2models.csv.');
}

function buildCloseSlide(slide, lang, text) {
  addBackdrop(slide, lang, 7);
  addTitleBlock(slide, lang, text.close);

  addInfoCard(slide, lang, { left: 90, top: 236, width: 520, height: 318, title: text.close.leftTitle, body: '', accent: PALETTE.accent1, fill: PALETTE.card });
  addBulletBlock(slide, lang, { left: 116, top: 294, width: 470, lineHeight: 72, items: text.close.leftBody, fill: PALETTE.card });

  addInfoCard(slide, lang, { left: 670, top: 236, width: 520, height: 318, title: text.close.rightTitle, body: '', accent: PALETTE.accent2, fill: PALETTE.card });
  addBulletBlock(slide, lang, { left: 696, top: 294, width: 470, lineHeight: 72, items: text.close.rightBody, fill: PALETTE.card });

  addBanner(slide, lang, { left: 90, top: 586, width: 1100, height: 58, text: text.close.note, fill: PALETTE.panel, accent: PALETTE.accent3 });

  addFooter(slide, lang, 'Sources summarized from audited local CSVs/tables; next steps focus on repository synchronization and sample completion.');
}

async function saveBlob(blob, filePath) {
  const arrayBuffer = await blob.arrayBuffer();
  await fs.writeFile(filePath, Buffer.from(arrayBuffer));
}

async function renderDeck(lang, presentation, fileStem) {
  const deckDir = path.join(OUT_DIR, `${fileStem}`);
  const previewDir = path.join(deckDir, 'previews');
  await fs.mkdir(previewDir, { recursive: true });

  const pptxBlob = await PresentationFile.exportPptx(presentation);
  const pptxPath = path.join(deckDir, `${fileStem}.pptx`);
  await pptxBlob.save(pptxPath);

  for (let idx = 0; idx < presentation.slides.items.length; idx += 1) {
    const slide = presentation.slides.items[idx];
    const preview = await presentation.export({ slide, format: 'png', scale: PREVIEW_SCALE });
    const previewPath = path.join(previewDir, `slide-${String(idx + 1).padStart(2, '0')}.png`);
    await saveBlob(preview, previewPath);
  }
  return { deckDir, pptxPath, previewDir };
}

function createPresentation(lang, summary) {
  const text = createDeckText(lang, summary);
  const presentation = Presentation.create({ slideSize: SLIDE_SIZE });

  buildCover(presentation.slides.add(), lang, summary, text);
  buildRepoSlide(presentation.slides.add(), lang, text);
  buildPilotSlide(presentation.slides.add(), lang, summary, text);
  buildTwoModelSlide(presentation.slides.add(), lang, summary, text);
  buildTreatmentSlide(presentation.slides.add(), lang, summary, text);
  buildPositionSlide(presentation.slides.add(), lang, summary, text);
  buildCloseSlide(presentation.slides.add(), lang, text);

  return presentation;
}

async function main() {
  const summary = await loadSummary();
  const cnDeck = createPresentation('cn', summary);
  const enDeck = createPresentation('en', summary);

  const cn = await renderDeck('cn', cnDeck, 'LLM_Herding_Current_Results_CN');
  const en = await renderDeck('en', enDeck, 'LLM_Herding_Current_Results_EN');

  console.log(JSON.stringify({ cn, en }, null, 2));
}

await main();
