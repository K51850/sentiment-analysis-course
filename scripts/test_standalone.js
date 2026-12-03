// 用 Node 直接执行 web/standalone.html 里的原始推理代码，跑完整测试集。
// 用法: node scripts/test_standalone.js <testset.json> <out.json>
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync("web/standalone.html", "utf8");

// 1) 取出页面内嵌的模型 JSON
const m = html.match(/<script type="application\/json" id="model-data">([\s\S]*?)<\/script>/);
if (!m) throw new Error("未找到 model-data");

// 2) 取出页面里那段推理脚本（从 const M = JSON.parse 开始）
const codeMatch = html.match(/<script>\s*(const M = JSON\.parse[\s\S]*?)<\/script>/);
if (!codeMatch) throw new Error("未找到推理脚本");

// 3) 最小 DOM 桩：只满足顶层 document.getElementById(...).textContent
const sandbox = {
  document: {
    getElementById: (id) => ({
      get textContent() { return id === "model-data" ? m[1] : ""; },
      set innerHTML(v) {},
      get value() { return ""; },
      set value(v) {},
    }),
  },
  console,
  JSON, Math, Set, Array, Object, String, Number,
};
vm.createContext(sandbox);
vm.runInContext(codeMatch[1], sandbox);

// 4) 逐条推理
const rows = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = rows.map((r) => {
  const res = sandbox.predict(r.text);
  return { label: r.label, prob: res.p_pos, pred: res.p_pos >= 0.5 ? 1 : 0, n_hit: res.n_hit };
});

fs.writeFileSync(process.argv[3], JSON.stringify(out));
const acc = out.filter((x) => x.pred === x.label).length / out.length;
const noHit = out.filter((x) => x.n_hit === 0).length;
console.log(`样本数 ${out.length}  Accuracy(JS) = ${acc.toFixed(4)}  未命中任何特征的样本 ${noHit}`);
