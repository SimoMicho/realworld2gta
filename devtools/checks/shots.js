const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1440, height: 860 } });
  p.on('pageerror', e => console.log('ERR', e.message));
  await p.goto('http://127.0.0.1:8124/'); await p.waitForTimeout(1200);
  await p.evaluate(() => document.querySelectorAll('button').length);
  const btn = p.locator('text=View in 3D'); console.log(await btn.count());
  await btn.nth(+process.argv[2]||0).click(); await p.waitForFunction(() => !document.getElementById('viewerNote').textContent.startsWith('Load'), null, { timeout: 60000 });
  const views = JSON.parse(process.argv[3]);
  for (let i=0;i<views.length;i++){ await p.evaluate(v => Viewer.set(v), views[i]); await p.waitForTimeout(400); await p.screenshot({ path: `/tmp/shots/p${i}.png` }); }
  await b.close();
})();
