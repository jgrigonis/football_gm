// Plays a full game against the AI in the browser, through the call sheet.
//
// Only for testing the page; playing a game needs none of this.
//   cd scripts/browser && npm run setup          # once: Playwright and its Chromium
//   uv run uvicorn src.api.main:app --port 8765 &
//   node scripts/browser/coach_game.mjs http://localhost:8765 [mode] [shots-dir]
//   (mode: coach, key_moments or sim)
//
// Starts from the setup card, then answers every prompt: mostly the AI's
// pick, sometimes another play, a tempo or a timeout, so each kind of answer
// goes through the page. Skips the animations to keep it quick. Fails on a
// page error, a stuck prompt, or a game that doesn't finish.
import { createRequire } from 'node:module';

// Resolved like require(), so a globally installed Playwright is found too.
let chromium;
try {
  ({ chromium } = createRequire(import.meta.url)('playwright'));
} catch {
  console.error('This check needs Playwright, which playing the game does not.\nInstall it once with:  cd scripts/browser && npm run setup');
  process.exit(2);
}

const base = process.argv[2] || 'http://localhost:8765';
const mode = process.argv[3] || 'coach';
const shots = process.argv[4] || '';
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1024, height: 640 } });
// Where the CDN is out of reach, THREE_JS names a local copy of three.min.js (r128).
if (process.env.THREE_JS) {
  await page.route('**/three.js/r128/three.min.js', route => route.fulfill({ path: process.env.THREE_JS, contentType: 'text/javascript' }));
}
const errors = [];
page.on('pageerror', e => errors.push(String(e)));
page.on('console', m => { if (m.type() === 'error' && !/favicon|fonts\.g/.test(m.text())) errors.push(m.text()); });

await page.goto(`${base}/coach?seed=11`);
await page.locator('#setup').waitFor({ state: 'visible' });
if (shots) await page.screenshot({ path: `${shots}/setup.png` });
await page.locator(`#suMode button[data-v="${mode}"]`).click();
await page.locator('#suTeam button').nth(1).click();
await page.locator('#suGo').click();

const seen = {};
let n = 0, last = Date.now(), lastVersion = -1;
const started = Date.now();
for (;;) {
  const st = await page.evaluate(() => window.__coach);
  if (st.error) throw new Error(`page says: ${st.error}`);
  if (st.done) break;
  if (st.version !== lastVersion) { lastVersion = st.version; last = Date.now(); }
  if (Date.now() - last > 60_000) throw new Error(`stuck at version ${st.version}`);
  if (await page.locator('#skip').isVisible()) { await page.locator('#skip').click().catch(() => {}); continue; }
  if (!st.kind || !(await page.locator('#call').isVisible())) { await page.waitForTimeout(50); continue; }
  seen[st.kind] = (seen[st.kind] || 0) + 1;
  if (shots && seen[st.kind] === 3) await page.screenshot({ path: `${shots}/${st.kind}.png` });
  n++;
  const r = n % 10;
  if (r === 3 && await page.locator('#callTimeout').count()) await page.locator('#callTimeout').click();
  else if (r === 5 && await page.locator('#call .opt').count() > 1) {
    if (await page.locator('#call [data-tempo="hurry"]').count()) await page.locator('#call [data-tempo="hurry"]').click();
    await page.locator('#call .opt').nth(1).click();
  } else if (r === 7) await page.keyboard.press('Enter');
  else await page.locator('#takeHint').click();
  await page.waitForFunction(v => window.__coach.kind === null || window.__coach.version !== v, st.version);
}
const st = await page.evaluate(() => window.__coach);
if (shots) await page.screenshot({ path: `${shots}/final.png` });
const finalText = await page.locator('#call header').innerText();
await browser.close();
console.log(JSON.stringify({ mode, answered: st.answered, final: st.final, kinds: seen, seconds: Math.round((Date.now() - started) / 1000), finalText, errors }));
if (errors.length) { console.error('page errors:', errors); process.exit(1); }
if (!st.final || st.answered < 1 && mode !== 'sim') process.exit(1);
