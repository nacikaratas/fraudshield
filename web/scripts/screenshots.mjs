// Produces docs/screenshots/* from the running compose stack (docker compose up -d).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(here, '../../docs/screenshots');
const WEB = process.env.WEB_URL ?? 'http://localhost:3003';
const API = process.env.API_URL ?? 'http://localhost:8000';
fs.mkdirSync(OUT, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1560, height: 1000 } });
const shot = async (name, opts = {}) => {
  await page.screenshot({ path: path.join(OUT, name), ...opts });
  console.log('wrote', name);
};

// fill the pipeline with synthetic traffic (30% of simulated cards get a fraud episode)
await fetch(`${API}/v1/simulate`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ count: 2500, fraud_share: 0.3 }) });
for (let i = 0; i < 60; i++) {
  const s = await (await fetch(`${API}/v1/stats`)).json();
  if (s.stream.queued > 0 && s.stream.pending === 0 && Object.values(s.decisions).reduce((a, b) => a + b, 0) >= 2000) break;
  await sleep(500);
}

await page.goto(WEB);
await page.waitForSelector('[data-testid="queue"] li:not(.empty)');

// 1. dashboard + riskiest case opened by "Claim next case"
await page.click('text=Claim next case');
await page.waitForSelector('[data-testid="case-detail"]');
await sleep(600);
await shot('01-review-queue-and-case.png', { fullPage: true });

// 2. confirm fraud on a few, mark a few legitimate -> review precision appears; screenshot the resolved banner
await page.fill('textarea[aria-label="analyst note"]', 'Cardholder confirmed they did not make this purchase.');
await page.click('text=Confirm fraud');
await page.waitForSelector('text=Resolved as');
await sleep(400);
await shot('02-case-resolved.png', { fullPage: true });
for (let i = 0; i < 6; i++) {
  await page.click('text=Claim next case');
  await page.waitForSelector('button:has-text("Mark legitimate")');
  await page.click(i % 3 === 0 ? 'button:has-text("Mark legitimate")' : 'button:has-text("Confirm fraud")');
  await page.waitForSelector('text=Resolved as');
}

// 3. declined decisions with their reasons
await page.click('button.tab:has-text("Live decisions")');
await page.selectOption('select[aria-label="decision filter"]', 'decline');
await sleep(2800);
await shot('03-live-decisions-declined.png');

// 4. model card: hybrid vs rules-only vs model-only, per-scenario recall, limitations
await page.click('button.tab:has-text("Model card")');
await sleep(800);
await shot('04-model-card.png', { fullPage: true });

// 5. Swagger UI
await page.goto(`${API}/docs`);
await page.waitForSelector('.opblock-tag');
await shot('05-swagger-ui.png', { fullPage: false });

// 6. latency benchmark, rendered from the real CLI output
const bench = fs.readFileSync(path.resolve(here, '../../docs/benchmark.txt'), 'utf8');
await page.setContent(`<body style="background:#0d1117;color:#e6edf3;font:15px/1.6 Consolas,monospace;padding:28px;width:1100px"><div style="color:#8b949e">$ python -m fraudshield bench --n 5000</div><pre>${bench.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</pre></body>`);
await page.setViewportSize({ width: 1200, height: 230 });
await shot('06-latency-benchmark.png');

await browser.close();
