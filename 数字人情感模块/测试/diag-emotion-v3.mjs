// v3.1.43 页面冒烟：确认 emotion.js e10 加载无报错、对话情绪识别链路生效
import puppeteer from 'puppeteer-core';

const exe = 'D:/workbuddy-node/browsers/chrome-headless-shell/win64-158.0.8127.88/chrome-headless-shell-win64/chrome-headless-shell.exe';
const b = await puppeteer.launch({
    executablePath: exe,
    args: ['--enable-unsafe-swiftshader', '--no-sandbox'],
    defaultViewport: { width: 900, height: 600 },
});
const pg = await b.newPage();
const errors = [];
pg.on('pageerror', (e) => errors.push(String(e)));

await pg.goto('http://localhost:8888', { waitUntil: 'domcontentloaded', timeout: 90000 });
await pg.evaluate(() => { localStorage.setItem('dh_guide_seen', '1'); });
await pg.reload({ waitUntil: 'domcontentloaded', timeout: 90000 });
await new Promise((r) => setTimeout(r, 8000));

const ver = await pg.evaluate(() => document.body.innerHTML.includes('v3.1.43'));
console.log('页面版本 v3.1.43:', ver ? '✓' : '✗');
console.log('页面报错:', errors.length ? errors.join(' | ') : '无 ✓');

// 冒烟：直接在页面上下文 import e10 并跑一条否定用例
const r = await pg.evaluate(async () => {
    const m = await import('./js/emotion.js?v=e10');
    return m.analyzeEmotion('不开心');
});
console.log('页面内否定用例「不开心」→', r.emotion, r.emotion === 'sad' ? '✓' : '✗');

await b.close();
