import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

async function saveBlob(blob, out) {
  const arr = await blob.arrayBuffer();
  await fs.writeFile(out, Buffer.from(arr));
}

const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const s = p.slides.add();
s.background.fill = '#ffffff';
const title = s.shapes.add({ geometry: 'rect', position: { left: 60, top: 40, width: 1160, height: 60 }, fill: '#ffffff', line: { width: 0, fill: '#ffffff' } });
title.text = 'Chart Test';
title.text.fontSize = 28;
title.text.bold = true;
const c = s.charts.add('bar');
c.position = { left: 80, top: 120, width: 900, height: 450 };
c.title = 'Metrics';
c.categories = ['A','B','C'];
c.barOptions.direction = 'column';
c.hasLegend = true;
c.legend.position = 'bottom';
c.yAxis.minimumScale = 0;
c.yAxis.maximumScale = 100;
c.yAxis.majorUnit = 20;
c.dataLabels.showValue = true;
c.dataLabels.position = 'outEnd';
const s1 = c.series.add('Rate 1');
s1.values = [60, 80, 55];
s1.fill = '#1f77b4';
const s2 = c.series.add('Rate 2');
s2.values = [40, 50, 70];
s2.fill = '#ff7f0e';
const outDir = path.resolve('test_out');
await fs.mkdir(outDir, { recursive: true });
const preview = await p.export({ slide: s, format: 'png', scale: 1 });
await saveBlob(preview, path.join(outDir, 'slide-01.png'));
const pptx = await PresentationFile.exportPptx(p);
await pptx.save(path.join(outDir, 'test.pptx'));
console.log(outDir);
