// Plays a full game in the browser through the call sheet: against the AI,
// or two browsers against each other.
//
// Only for testing the page; playing a game needs none of this.
//   cd scripts/browser && npm run setup          # once: Playwright and its Chromium
//   uv run uvicorn src.api.main:app --port 8765 &
//   node scripts/browser/coach_game.mjs http://localhost:8765 [mode] [shots-dir] [clock]
//   (mode: coach, key_moments, sim, or friend for two browsers; clock: off,
//   relaxed or standard)
//
// Each page answers every prompt: mostly the AI's pick, sometimes another
// play, a tempo or a timeout, so each kind of answer goes through the page.
// It skips the animations to keep it quick. Fails on a page error, a stuck
// game, or a game that doesn't finish.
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
const clock = process.argv[5] || '';
const friend = mode === 'friend';
const browser = await chromium.launch();
const errors = [];

async function newPage(label) {
  const page = await browser.newPage({ viewport: { width: 1024, height: 640 } });
  // Where the CDN is out of reach, THREE_JS names a local copy of three.min.js (r128).
  if (process.env.THREE_JS) {
    await page.route('**/three.js/r128/three.min.js', route => route.fulfill({ path: process.env.THREE_JS, contentType: 'text/javascript' }));
  }
  page.on('pageerror', e => errors.push(`${label}: ${e}`));
  page.on('console', m => { if (m.type() === 'error' && !/favicon|fonts\.g|409/.test(m.text())) errors.push(`${label}: ${m.text()}`); });
  return page;
}

async function coach(page, label) {
  const seen = {};
  let n = 0, last = Date.now(), lastVersion = -1;
  for (;;) {
    const st = await page.evaluate(() => window.__coach);
    if (st.error) throw new Error(`${label} page says: ${st.error}`);
    if (st.done) break;
    if (st.version !== lastVersion) { lastVersion = st.version; last = Date.now(); }
    if (Date.now() - last > 90_000) throw new Error(`${label} stuck at version ${st.version}`);
    if (await page.locator('#skip').isVisible()) { await page.locator('#skip').click().catch(() => {}); continue; }
    if (!st.kind || !(await page.locator('#call').isVisible())) { await page.waitForTimeout(50); continue; }
    const kind = st.kind;
    seen[kind] = (seen[kind] || 0) + 1;
    if (shots && seen[kind] === 3) await page.screenshot({ path: `${shots}/${label}-${kind}.png` });
    n++;
    const r = n % 10;
    try {
      if (r === 3 && await page.locator('#callTimeout').count()) await page.locator('#callTimeout').click({ timeout: 8000 });
      else if (r === 5 && await page.locator('#call .opt').count() > 1) {
        if (await page.locator('#call [data-tempo="hurry"]').count()) await page.locator('#call [data-tempo="hurry"]').click({ timeout: 8000 });
        await page.locator('#call .opt').nth(1).click({ timeout: 8000 });
      } else if (r === 7) await page.keyboard.press('Enter');
      else if ((r === 1 || r === 9) && await page.locator('#call select').count()) {
        // Pre-snap motion: a shift and a man in motion (or an answer to
        // motion on defense), then a play that can use them.
        for (const sel of await page.locator('#call select').all()) {
          const n = await sel.locator('option').count();
          if (n > 1) await sel.selectOption({ index: 1 + (r === 9 ? Math.min(1, n - 2) : 0) });
        }
        seen.motion = (seen.motion || 0) + 1;
        await page.locator('#call .opt:not(.nomo)').first().click({ timeout: 8000 });
      }
      else await page.locator('#takeHint').click({ timeout: 8000 });
    } catch { /* the play clock made the call first */ }
    await page.waitForFunction(v => window.__coach.kind === null || window.__coach.version !== v, st.version);
  }
  const st = await page.evaluate(() => window.__coach);
  if (shots) await page.screenshot({ path: `${shots}/${label}-final.png` });
  return { label, answered: st.answered, expired: st.expired || 0, final: st.final, kinds: seen, finalText: await page.locator('#call header').innerText() };
}

const started = Date.now();
let results;
const q = clock ? `&clock=${clock}` : '';
if (friend) {
  const host = await newPage('host'), guest = await newPage('guest');
  await host.goto(`${base}/coach?seed=11&mode=coach&opponent=person&go=1${q}`);
  await host.waitForFunction(() => window.__coach.invite, null, { timeout: 30_000 });
  const invite = await host.evaluate(() => window.__coach.invite);
  if (shots) await host.screenshot({ path: `${shots}/invite.png` });
  await guest.goto(`${invite}&go=1`);
  await host.waitForFunction(() => window.__coach.started, null, { timeout: 30_000 });
  results = await Promise.all([coach(host, 'host'), coach(guest, 'guest')]);
  const [a, b] = results;
  if (JSON.stringify(a.final) !== JSON.stringify(b.final)) errors.push(`the two pages disagree on the final: ${a.final} vs ${b.final}`);
} else {
  const page = await newPage('page');
  await page.goto(`${base}/coach?seed=11${q}`);
  await page.locator('#setup').waitFor({ state: 'visible' });
  if (shots) await page.screenshot({ path: `${shots}/setup.png` });
  await page.locator(`#suMode button[data-v="${mode}"]`).click();
  await page.locator('#suTeam button').nth(1).click();
  await page.locator('#suGo').click();
  results = [await coach(page, 'page')];
}
await browser.close();
console.log(JSON.stringify({ mode, clock, seconds: Math.round((Date.now() - started) / 1000), results, errors }));
if (errors.length) { console.error('page errors:', errors); process.exit(1); }
if (results.some(r => !r.final || (r.answered < 1 && mode !== 'sim'))) process.exit(1);
