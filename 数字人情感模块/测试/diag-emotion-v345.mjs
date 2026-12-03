import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: 'D:/workbuddy-node/browsers/chrome-headless-shell/win64-158.0.8127.88/chrome-headless-shell-win64/chrome-headless-shell.exe',
  args: ['--enable-unsafe-swiftshader', '--no-sandbox'],
  defaultViewport: { width: 900, height: 600 },
});
const page = await browser.newPage();
const errs = [];
page.on('pageerror', e => errs.push(e.message));
await page.goto('http://localhost:8888', { waitUntil: 'domcontentloaded', timeout: 90000 });
await new Promise(r => setTimeout(r, 6500));

// 1. 版本与函数存在性
const base = await page.evaluate(() => ({
  hasEffRate: typeof window.__effRate === 'function',
  hasEffPitch: typeof window.__effPitch === 'function',
  hasSetEmotion: typeof window.setEmotion === 'function',
}));

// 2. 通过 setEmotion 切情绪，读取韵律乘数（需暴露调试钩子）
const prosody = await page.evaluate(() => {
  const out = {};
  const read = () => ({ rate: window.__effRate(), pitch: window.__effPitch() });
  window.setEmotion('neutral', 1); out.neutral = read();
  window.setEmotion('happy', 1);   out.happy = read();
  window.setEmotion('angry', 1);   out.angry = read();
  window.setEmotion('sad', 1);     out.sad = read();
  window.setEmotion('neutral', 1);
  return out;
});

// 3. 呼吸感：设成喜，采样 mouthSmileLeft 在 4 秒内的变化
const breath = await page.evaluate(async () => {
  window.setEmotion('happy', 1);
  const samples = [];
  for (let i = 0; i < 9; i++) {
    samples.push(Number(window.face.getValue('mouthSmileLeft').toFixed(4)));
    await new Promise(r => setTimeout(r, 500));
  }
  return { samples, min: Math.min(...samples), max: Math.max(...samples) };
});

console.log('版本函数:', JSON.stringify(base));
console.log('韵律乘数:', JSON.stringify(prosody));
console.log('呼吸采样:', JSON.stringify(breath));
console.log('页面错误:', errs.length ? errs.join(' | ') : '无');
console.log('--- 判定 ---');
console.log('声情联动:', prosody.happy.rate > prosody.neutral.rate && prosody.happy.pitch > prosody.neutral.pitch && prosody.sad.rate < prosody.neutral.rate ? '✓ 通过' : '✗ 失败');
console.log('呼吸起伏:', (breath.max - breath.min) > 0.005 ? '✓ 通过（幅度 ' + (breath.max - breath.min).toFixed(4) + '）' : '✗ 失败（无波动）');
await browser.close();
