
const VER = "v2.0";

const SAMPLES = [
  {k: "影评", t: "电影前半段节奏拖沓，但结局的反转把情绪拉回来了，值得一看"},
  {k: "数码", t: "用了半年的笔记本突然开不了机，售后说主板烧了还要我自己出钱"},
  {k: "外卖", t: "骑手送到还是热的，包装也没洒，就是味道比店里差一点点"},
  {k: "客服", t: "客服全程敷衍，问题推来推去，最后让我自己看说明书"},
  {k: "聊天", t: "算了 不想说了 反正每次都是我主动 你忙你的吧"},
  {k: "微博", t: "终于把拖了三个月的论文交了，整个人都轻了"},
  {k: "新闻", t: "受强降雨影响，多趟列车停运，旅客滞留车站"},
  {k: "中性边界", t: "今天下午三点在三楼会议室开会，请准时参加"},
  {k: "长文（截断）", t: "这次出门玩了一周，酒店的位置确实方便，楼下就是地铁口，去哪都不用打车。" +
    "前台办理入住的速度很快，行李也有人帮忙送到房间，还主动介绍了周边的早餐店。" +
    "房间的面积比想象中大，窗户朝南，白天采光很好，床垫软硬适中，睡起来挺舒服。" +
    "卫生间的干湿分离做得不错，热水来得快，水压也稳，洗漱用品是小瓶装而不是散装。" +
    "早餐品种算丰富，中西都有，现煮的面条味道不错，只是咖啡偏淡，水果补货有点慢。" +
    "楼下的健身房虽然不大，但器械基本齐全，晚上十点前都能用。" +
    "唯一比较遗憾的是隔音，隔壁房间晚上看电视的声音能听清，走廊有人走过也听得见。" +
    "另外空调出风口正对床头，晚上开久了会觉得有点干，建议自备一个加湿器。" +
    "退房那天赶早班车，前台帮忙提前叫了车，还打包了两份早餐，这点做得很贴心。" +
    "总体来说这次入住还是满意的，性价比在同价位里算高的，下次来这个城市还会考虑。" +
    "如果要提改进建议，一是把隔音再做一层，二是空调位置调一下，三是早餐咖啡换个牌子。"},
  {k: "分歧示例", t: "跟图片一模一样，非常满意"}
];

const MODEL_LABEL = {tfidf_svm: "TF-IDF(词)+SVM", tfidf_lr: "TF-IDF(词)+LR", tfidf_nb: "TF-IDF(词)+NB",
                     char_svm: "TF-IDF(字符)+SVM", char_lr: "TF-IDF(字符)+LR", tfidf_mlp: "TF-IDF(词)+MLP",
                     textcnn: "TextCNN", lstm: "LSTM", bilstm: "BiLSTM", gru: "GRU"};
const LABEL_COLOR = {"正面": "#1e8e5a", "负面": "#c0392b", "中性": "#5b6b7a"};
const LABELS3 = ["负面", "正面", "中性"];

const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

(function buildSamples() {
  const box = document.getElementById("samples");
  SAMPLES.forEach(s => {
    const b = document.createElement("button");
    b.textContent = s.k;
    b.title = s.t;
    b.onclick = () => { document.getElementById("txt").value = s.t; run(); };
    box.appendChild(b);
  });
})();

function card(r, consensus) {
  if (r.error) {
    return `<div class="m"><div class="name"><span>${r.name || MODEL_LABEL[r.model] || r.model}</span></div>
      <div class="lab" style="color:#95a5a6;font-size:14px;font-weight:400">推理失败</div>
      <div class="num"><span>${esc(r.error).slice(0, 36)}</span></div></div>`;
  }
  const pv = r.probs || {};
  const neg = pv["负面"] || 0, pos = pv["正面"] || 0, neu = pv["中性"] || 0;
  const color = LABEL_COLOR[r.label] || "#333";
  const split = consensus !== "分歧" && r.label !== consensus;
  return `<div class="m ${split ? "split" : ""}">
    <div class="name"><span>${r.name || MODEL_LABEL[r.model] || r.model}</span>
      ${split ? '<span class="bsplit">少数派</span>' : `<span style="font-size:11px">${r.ms} ms</span>`}</div>
    <div class="lab" style="color:${color}">${r.label}</div>
    <div class="pbar3" title="负面 ${neg.toFixed(3)} · 中性 ${neu.toFixed(3)} · 正面 ${pos.toFixed(3)}">
      <span class="neg" style="width:${(neg * 100).toFixed(1)}%"></span>
      <span class="neu" style="width:${(neu * 100).toFixed(1)}%"></span>
      <span class="pos" style="width:${(pos * 100).toFixed(1)}%"></span>
    </div>
    <div class="num"><span>正面 <b>${pos.toFixed(2)}</b></span><span>中性 <b>${neu.toFixed(2)}</b></span><span>负面 <b>${neg.toFixed(2)}</b></span></div>
  </div>`;
}

function renderPipe(d) {
  const toks = d.tokens.filter(w => w.trim());
  const kept = d.kept.map(w => `<span class="chip">${esc(w)}</span>`).join("");
  const dropped = d.dropped.map(([w, why]) =>
    `<span class="chip drop" title="${why}">${esc(w)}</span>`).join("");
  const pairs = d.vocab_pairs.map(([w, id]) =>
    `<span class="chip mono ${d.oov.includes(w) ? "oov" : ""}">${esc(w)}<b>${id}</b></span>`).join("");
  const rules = d.clean_rules.map(([n, v]) => `<span class="rule">${n} · ${v}</span>`).join("")
    || `<span class="rule" style="background:#eefbf3;border-color:#bfe8d2;color:#1e8e5a">未命中任何噪声规则</span>`;
  const ids = d.ids_head.join(", ");
  const pad = Math.max(0, d.max_len - d.n_real);

  document.getElementById("pipe").innerHTML = `
    <div class="step"><div class="no">1</div><div class="body">
      <div class="ttl">原始文本</div>
      <div class="sub">用户输入的原样内容，共 ${d.clean_len[0]} 个字符</div>
      <div class="txt">${esc(d.raw)}</div></div></div>

    <div class="step"><div class="no">2</div><div class="body">
      <div class="ttl">清洗去噪</div>
      <div class="sub">去 HTML / 链接 / @提及 / 表情 / 重复字符 / 标点，全角转半角，长度 ${d.clean_len[0]} → ${d.clean_len[1]}</div>
      <div class="txt">${esc(d.cleaned) || "<span style='color:#adb8c2'>（清洗后为空）</span>"}</div>
      <div style="margin-top:6px">${rules}</div></div></div>

    <div class="step"><div class="no">3</div><div class="body">
      <div class="ttl">jieba 分词</div>
      <div class="sub">精确模式切分，得到 ${toks.length} 个词</div>
      <div>${toks.map(w => `<span class="chip">${esc(w)}</span>`).join("")}</div></div></div>

    <div class="step"><div class="no">4</div><div class="body">
      <div class="ttl">停用词过滤</div>
      <div class="sub">去掉 ${d.dropped.length} 个停用词或单字符标点，保留 ${d.kept.length} 个词。否定词与情感词做了保护，不会被误删</div>
      <div>${kept || "<span style='color:#adb8c2'>（无有效词）</span>"}</div>
      ${dropped ? `<div style="margin-top:4px;padding-top:8px;border-top:1px dotted #dde3ea">
        <span style="font-size:12px;color:var(--muted);margin-right:6px">已丢弃</span>${dropped}</div>` : ""}</div></div>

    <div class="step"><div class="no">5</div><div class="body">
      <div class="ttl">查词表映射 ID</div>
      <div class="sub">词表共 ${d.vocab_size} 个词，每个词后面的数字是它的编号${d.oov.length
        ? `；<span style="color:#c0392b">${d.oov.length} 个词未登录，映射为 &lt;UNK&gt;</span>` : "；全部命中词表"}</div>
      <div>${pairs || "<span style='color:#adb8c2'>（无）</span>"}</div></div></div>

    <div class="step"><div class="no">6</div><div class="body">
      <div class="ttl">编码成向量</div>
      <div class="sub">共 ${d.max_len} 维，前 ${d.n_real} 位是实词 ID，其余 ${pad} 位补 0（PAD）${d.truncated ? "；原文超长，后面的词已被截断" : ""}</div>
      <div class="ids">[ ${ids} … ]</div></div></div>`;
}

async function run() {
  const txt = document.getElementById("txt").value.trim();
  const btn = document.getElementById("go"), out = document.getElementById("out");
  if (!txt) { out.innerHTML = "<div class='note'>请先输入一段文本。</div>"; return; }
  btn.disabled = true; btn.textContent = "推理中…";
  try {
    const body = JSON.stringify({text: txt});
    const hdr = {"Content-Type": "application/json"};
    const [r, rp] = await Promise.all([
      fetch("/api/predict_all", {method: "POST", headers: hdr, body}),
      fetch("/api/pipeline", {method: "POST", headers: hdr, body}).catch(() => null)
    ]);
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();
    if (rp && rp.ok) renderPipe(await rp.json());

    const st = d.status || {code: "ok", label: "", detail: ""};
    const ic = {empty: "⛔", too_short: "⚠️", uncertain: "🤔", ok: "✓"}[st.code] || "✓";
    const banner = st.code === "ok" ? "" :
      `<div class="state ${st.code === "empty" ? "bad" : "warn"}">
         <span class="ic">${ic}</span>
         <div><b>${st.label}</b>${st.detail}</div>
       </div>`;

    // 清洗后一个字都不剩，卡片区没有意义
    if (st.code === "empty") {
      out.innerHTML = banner + `<div class="note">这一段没有可分析的词，所以不显示模型分数——
        对空输入做分类，输出只是模型先验，不构成判断。</div>`;
      loadSegments(txt);
      return;
    }

    const votes = d.votes || {};
    const nz = LABELS3.filter(l => (votes[l] || 0) > 0).length;
    const unanimous = nz <= 1;
    const vt = LABELS3.filter(l => (votes[l] || 0) > 0)
                      .map(l => `${votes[l]} 个判${l}`).join("、");
    const head = unanimous
      ? `${d.n_models} / ${d.n_models} 个模型判断一致：${d.consensus}`
      : `${d.n_models} 个模型出现分歧：${vt}`;
    const mp = d.mean_probs || {};
    const meta = `一致率 ${(d.agreement * 100).toFixed(0)}% · 平均概率
      正面 ${(mp["正面"] || 0).toFixed(3)} / 中性 ${(mp["中性"] || 0).toFixed(3)} / 负面 ${(mp["负面"] || 0).toFixed(3)}
      （${d.n_models} 个模型三类概率的算术平均，<b>未做概率校准</b>，只看相对高低，不代表可信度）· 总耗时 ${d.total_ms} ms`;

    const trunc = d.stat.truncated
      ? `<div class="trunc"><b>已分析前 ${d.stat.max_len} 个词，原文共 ${d.stat.n_token} 个词</b>——
         后面 ${d.stat.n_cut} 个词没有参与判断。深度模型的最大输入长度就是 ${d.stat.max_len} 词；
         字符级 TF-IDF 模型按字符 n-gram 处理，不受这个限制。如果关键信息落在被截断的部分，上面的结果会偏。</div>`
      : "";

    out.innerHTML = banner +
      `<div class="agree ${st.code === "uncertain" ? "warn" : ""}">
         <div class="big">${head}</div>
         <div class="meta">${meta}</div>
       </div>` + trunc +
      `<div class="fold">
         <button class="foldhead" aria-expanded="false">
           <span>${d.n_models} 个模型对比明细</span>
           <span class="fh-s">${vt}</span>
           <span class="cr">&#9662;</span>
         </button>
         <div class="foldbody" hidden>
           <div class="cmp">${d.results.map(x => card(x, d.consensus)).join("")}</div>
           <div class="legend">
             <span><s style="background:#7fd3a4"></s>正面概率</span>
             <span><s style="background:#cfd8e3"></s>中性概率</span>
             <span><s style="background:#f0a8a2"></s>负面概率</span>
             <span>三段之和恒为 1，长度即该模型给出的概率</span>
           </div>
         </div>
       </div>`;

    loadSegments(txt);
  } catch (e) {
    document.getElementById("static-note").style.display = "block";
    out.innerHTML = "";
  } finally {
    btn.disabled = false; btn.textContent = "全部模型预测";
  }
}

// ---------------- 逐句 / 分段分析 ----------------
let segMode = "sentence", segText = "";

const SEG_STATUS = {empty: "无有效文本", too_short: "有效词不足", uncertain: "无明确倾向", ok: ""};

async function loadSegments(text) {
  segText = text;
  const box = document.getElementById("segout");
  if (!box) return;
  box.innerHTML = `<p class="note">正在切分并逐段推理…</p>`;
  try {
    const r = await fetch("/api/segment", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text, mode: segMode})
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    renderSegments(await r.json());
  } catch (e) {
    box.innerHTML = `<p class="note">分段分析不可用：需要本地服务运行中。</p>`;
  }
}

function curveSvg(segs) {
  const W = 960, H = 190, L = 46, R = 18, T = 20, B = 30;
  const n = segs.length, iw = W - L - R, ih = H - T - B;
  const X = i => n === 1 ? L + iw / 2 : L + i * iw / (n - 1);
  const Y = p => T + (1 - p) * ih;
  const pts = segs.map((s, i) => [X(i), Y(s.prob_pos)]);
  const line = pts.map((q, i) => (i ? "L" : "M") + q[0].toFixed(1) + " " + q[1].toFixed(1)).join(" ");

  const grid = [0, 0.25, 0.5, 0.75, 1].map(v => {
    const y = Y(v), mid = v === 0.5;
    return `<line x1="${L}" y1="${y.toFixed(1)}" x2="${W - R}" y2="${y.toFixed(1)}"
      stroke="${mid ? "#c7d0da" : "#eef1f5"}"${mid ? ' stroke-dasharray="4 4"' : ""}/>
      <text x="${L - 8}" y="${(y + 3.5).toFixed(1)}" font-size="10" fill="#9aa7b3" text-anchor="end">${v.toFixed(2)}</text>`;
  }).join("");

  const dots = segs.map((s, i) => {
    const c = s.prob_pos >= 0.5 ? "#1e8e5a" : "#c0392b";
    return `<circle cx="${pts[i][0].toFixed(1)}" cy="${pts[i][1].toFixed(1)}" r="4.2"
      fill="#fff" stroke="${c}" stroke-width="2"><title>第 ${i + 1} 段 · 正面倾向 ${s.prob_pos.toFixed(3)}</title></circle>`;
  }).join("");

  const step = Math.ceil(n / 14);
  const xlab = segs.map((s, i) => (i % step === 0 || i === n - 1)
    ? `<text x="${pts[i][0].toFixed(1)}" y="${H - 10}" font-size="10" fill="#9aa7b3"
        text-anchor="middle">${i + 1}</text>` : "").join("");

  const body = n === 1
    ? ""
    : `<path d="${line} L ${pts[n - 1][0].toFixed(1)} ${T + ih} L ${pts[0][0].toFixed(1)} ${T + ih} Z"
         fill="rgba(52,152,219,.08)"/>
       <path d="${line}" fill="none" stroke="#3498db" stroke-width="2" stroke-linejoin="round"/>`;

  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="情感变化曲线">
    ${grid}${body}${dots}${xlab}
    <text x="${W - R}" y="${T - 5}" font-size="10" fill="#9aa7b3" text-anchor="end">纵轴：正面倾向（0.5 为无倾向）</text>
  </svg>`;
}

function renderSegments(d) {
  const box = document.getElementById("segout"), stat = document.getElementById("segstat");
  const unit = d.mode === "paragraph" ? "段" : "句";
  if (!d.n) { box.innerHTML = `<p class="note">没有切出任何${unit}。</p>`; if (stat) stat.textContent = ""; return; }
  if (stat) stat.textContent = `${d.n} ${unit} · 逐段多模型推理 ${d.elapsed_ms} ms`;

  const segs = d.segments;
  segs.forEach(s => { if (s.prob_pos == null) s.prob_pos = s.pos_score || 0; });
  const best = segs.reduce((a, b) => b.prob_pos > a.prob_pos ? b : a);
  const worst = segs.reduce((a, b) => b.prob_pos < a.prob_pos ? b : a);
  const spread = best.prob_pos - worst.prob_pos;

  const keys = (segs.length >= 2 && spread > 0.15) ? `<div class="keyrow">
      <div class="keycard"><div class="kh">最偏向正面 · 第 ${best.i + 1} ${unit} · 倾向 ${best.prob_pos.toFixed(2)}</div>
        <div class="kt">${esc(best.text)}</div></div>
      <div class="keycard neg"><div class="kh">最偏向负面 · 第 ${worst.i + 1} ${unit} · 倾向 ${worst.prob_pos.toFixed(2)}</div>
        <div class="kt">${esc(worst.text)}</div></div>
    </div>` : "";

  const rows = segs.map(s => {
    const mp = s.mean_probs || {};
    const neg = mp["负面"] || 0, pos = mp["正面"] || 0, neu = mp["中性"] || 0;
    const color = LABEL_COLOR[s.consensus] || "#5b6b7a";
    const tag = SEG_STATUS[s.status] || "";
    // 票数指向的类别与平均概率最高类不一致 → 临界样本
    const edge = s.consensus === "分歧" ||
      (s.consensus && LABELS3.reduce((a, b) => (mp[a] || 0) >= (mp[b] || 0) ? a : b) !== s.consensus);
    return `<div class="segrow">
      <span class="no">${s.i + 1}</span>
      <div class="body">
        <div class="tx">${esc(s.text)}</div>
        <div class="pbar3" title="负面 ${neg.toFixed(3)} · 中性 ${neu.toFixed(3)} · 正面 ${pos.toFixed(3)}">
          <span class="neg" style="width:${(neg * 100).toFixed(1)}%"></span>
          <span class="neu" style="width:${(neu * 100).toFixed(1)}%"></span>
          <span class="pos" style="width:${(pos * 100).toFixed(1)}%"></span>
        </div>
        <div class="meta2">
          <span>${s.consensus} · ${s.agree} 票${tag ? " · " + tag : ""}
            ${edge ? `<span class="tag p" title="票数与平均概率最高的类别不一致，属于临界样本">临界</span>` : ""}</span>
          <span style="color:${color}">正面 ${pos.toFixed(2)} · 中性 ${neu.toFixed(2)} · 负面 ${neg.toFixed(2)}</span>
        </div>
      </div>
    </div>`;
  }).join("");

  const hint = d.mode === "paragraph" && segs.length === 1
    ? `<p class="note">这段文本没有换行，按段切只得到 1 段。可以切换到「按句」看句内起伏。</p>` : "";

  box.innerHTML = `<div class="segchart">${curveSvg(segs)}</div>` + hint + keys +
    `<div class="segl">${rows}</div>` +
    (d.dropped ? `<p class="note">超出上限的 ${d.dropped} ${unit}未参与分析。</p>` : "");
}

(function bindSegMode() {
  const bar = document.querySelector(".segbar");
  if (!bar) return;
  bar.addEventListener("click", ev => {
    const b = ev.target.closest("[data-mode]");
    if (!b) return;
    segMode = b.dataset.mode;
    bar.querySelectorAll("[data-mode]").forEach(x => x.classList.toggle("on", x === b));
    if (segText) loadSegments(segText);
  });
})();

// ---------------- 工作台导航 ----------------
(function bindTabs() {
  const tabs = document.getElementById("tabs");
  if (!tabs) return;
  const panes = [...document.querySelectorAll("section[data-pane]")];
  const valid = ["text", "batch", "exp"];
  function show(p) {
    panes.forEach(s => { s.hidden = s.dataset.pane !== p; });
    tabs.querySelectorAll(".tab").forEach(b => b.classList.toggle("on", b.dataset.pane === p));
    if (location.hash.slice(1) !== p) history.replaceState(null, "", "#" + p);
    if (p === "exp" && window.__fbFit) requestAnimationFrame(window.__fbFit);
  }
  tabs.addEventListener("click", ev => {
    const b = ev.target.closest(".tab");
    if (!b) return;
    show(b.dataset.pane);
    window.scrollTo({top: 0, behavior: "smooth"});
  });
  const init = location.hash.slice(1);
  show(valid.includes(init) ? init : "text");
})();

// 折叠块通用交互（结果区的模型明细、预处理链共用）
document.addEventListener("click", ev => {
  const h = ev.target.closest(".foldhead");
  if (!h) return;
  const body = h.parentElement.querySelector(".foldbody");
  const open = h.getAttribute("aria-expanded") === "true";
  h.setAttribute("aria-expanded", open ? "false" : "true");
  if (body) body.hidden = open;
});

const errState = { pair: "all" };
const ERR_SHOW = 3;
let errData = null, errExpanded = false;

function renderErrs() {
  const bar = document.getElementById("errbar"), grid = document.getElementById("errgrid");
  if (!errData) return;
  const all = errData.cases || [];
  const pairs = {};
  all.forEach(c => { const k = c.true + ">" + c.pred; (pairs[k] = pairs[k] || []).push(c); });
  const keys = Object.keys(pairs).sort((a, b) => pairs[b].length - pairs[a].length);
  const cur = errState.pair === "all" ? null : errState.pair;
  const list = cur ? (pairs[cur] || []) : all;

  const btn = (k, label, cnt) =>
    `<button class="fbtn${(cur === k || (!cur && k === "all")) ? " on" : ""}" data-k="${k}">${label}<span class="c">${cnt}</span></button>`;

  bar.innerHTML = `<div class="frow"><span class="lead">混淆方向</span>
      ${btn("all", "全部", all.length)}
      ${keys.map(k => btn(k, k.replace(">", " → "), pairs[k].length)).join("")}
      <span class="stat">模型 ${esc(errData.model)} · 测试集 ${errData.n_total} 条 · 错 ${errData.n_errors} 条（${(errData.error_rate * 100).toFixed(1)}%）</span>
    </div>`;

  const cm = errData.confusion || [];
  const cmHtml = `<div class="errcm"><table>
      <tr><th>真实 \\ 预测</th>${LABELS3.map(l => `<th>${l}</th>`).join("")}</tr>
      ${cm.map((row, i) => `<tr><th>${LABELS3[i]}</th>${row.map((v, j) =>
        `<td class="${i === j ? "diag" : "off"}">${v}</td>`).join("")}</tr>`).join("")}
    </table></div>`;

  grid.innerHTML = cmHtml + list.map((x, i) => `
      <div class="erritem"${i >= ERR_SHOW && !errExpanded ? " hidden" : ""}>
        <div class="txt" onclick="this.classList.toggle('open')">${esc(x.text)}</div>
        <div class="tags">
          <span class="tag y">真实 ${x.true}</span>
          <span class="tag n">判成 ${x.pred}</span>
          <span class="tag p">该类别概率 ${(x.conf || 0).toFixed(3)}</span>
        </div>
      </div>`).join("")
    + (list.length > ERR_SHOW
      ? `<button class="morebtn" data-m="1">${errExpanded ? "收起" : "展开其余 " + (list.length - ERR_SHOW) + " 条"}</button>` : "");
}

(function loadErrs() {
  const bar = document.getElementById("errbar"), grid = document.getElementById("errgrid");
  if (!bar || !grid) return;
  fetch("/api/errors").then(async r => {
    if (!r.ok) throw new Error("HTTP " + r.status);
    errData = await r.json();
    renderErrs();
  }).catch(() => {
    bar.style.display = "none";
    grid.innerHTML = "<p class='note'>加载失败：请先运行 <code>python src/demo_server3.py</code>，再访问 <code>http://127.0.0.1:8765</code>。</p>";
  });
  bar.addEventListener("click", ev => {
    const b = ev.target.closest(".fbtn");
    if (!b || !b.dataset.k) return;
    errState.pair = b.dataset.k;
    errExpanded = false;
    renderErrs();
  });
  grid.addEventListener("click", ev => {
    const m = ev.target.closest(".morebtn");
    if (!m) return;
    errExpanded = !errExpanded;
    renderErrs();
  });
})();

// ---------------- 批量文本分析 ----------------
const $b = id => document.getElementById(id);
const MODEL_SHORT = { bilstm: "BiLSTM", textcnn: "TextCNN", lstm: "LSTM", gru: "GRU", char_svm: "SVM" };
const BATCH_ROWS = 300;
let bDemoRaw = null, bDemoLabels = null, bResult = null, bFilter = "all";

function bLines() {
  return $b("btxt").value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
}
function bUpdateCount() {
  const n = bLines().length;
  $b("bcount").textContent = `${n} 条 · 上限 2000`;
  $b("bcount").style.color = n > 2000 ? "#c0392b" : "";
}
function firstCsvField(line) {
  if (line[0] === '"') {
    let i = 1, s = "";
    while (i < line.length) {
      if (line[i] === '"') {
        if (line[i + 1] === '"') { s += '"'; i += 2; continue; }
        break;
      }
      s += line[i++];
    }
    return s;
  }
  const c = line.indexOf(",");
  return c === -1 ? line : line.slice(0, c);
}

$b("btxt").addEventListener("input", bUpdateCount);
$b("bpick").onclick = () => $b("bfile").click();
$b("bfile").onchange = ev => {
  const f = ev.target.files[0];
  if (!f) return;
  const isCsv = /\.csv$/i.test(f.name);
  const rd = new FileReader();
  rd.onload = () => {
    let rows = String(rd.result).replace(/^\uFEFF/, "").split(/\r?\n/)
      .map(l => l.trim()).filter(Boolean).map(l => (isCsv ? firstCsvField(l) : l).trim()).filter(Boolean);
    if (isCsv && rows.length && /^(text|评论|内容|review|comment)$/i.test(rows[0])) rows.shift();
    $b("btxt").value = rows.join("\n");
    bDemoRaw = null; bDemoLabels = null;
    bUpdateCount();
  };
  rd.readAsText(f, "utf-8");
  ev.target.value = "";
};
$b("bclear").onclick = () => {
  $b("btxt").value = ""; $b("bres").innerHTML = "";
  bDemoRaw = null; bDemoLabels = null; bResult = null; bUpdateCount();
};
$b("bdemo").onclick = async () => {
  const btn = $b("bdemo");
  btn.disabled = true; btn.textContent = "载入中…";
  try {
    const d = await (await fetch("/api/batch/demo")).json();
    $b("btxt").value = d.texts.join("\n");
    bDemoRaw = d.texts.join("\n");
    bDemoLabels = d.labels;
    bUpdateCount();
    $b("bres").innerHTML = `<p class="note">已载入${d.source}，带真实标签，分析后会多出「准确率」和「判错」两列。</p>`;
  } catch (e) {
    $b("bres").innerHTML = `<p class="note">载入失败：确认服务在运行。</p>`;
  } finally {
    btn.disabled = false; btn.textContent = "载入带标签测试集 50 条";
  }
};

// 多领域示例：无标签，只用于看各场景下模型的判定倾向
const BMIX = [
  ["影评", "电影前半段节奏拖沓，但结局的反转把情绪拉回来了，值得一看"],
  ["影评", "全程靠配乐硬撑，剧情漏洞太多，看完只想赶紧走"],
  ["数码", "用了半年的笔记本突然开不了机，售后说主板烧了还要我自己出钱"],
  ["外卖", "骑手送到还是热的，包装也没洒，就是味道比店里差一点点"],
  ["客服", "客服全程敷衍，问题推来推去，最后让我自己看说明书"],
  ["聊天", "算了 不想说了 反正每次都是我主动 你忙你的吧"],
  ["聊天", "到啦到啦 刚下地铁 十分钟就到 等我一下"],
  ["微博", "终于把拖了三个月的论文交了，整个人都轻了"],
  ["新闻", "受强降雨影响，多趟列车停运，旅客滞留车站"],
  ["新闻", "本次展会将持续三天，市民可凭身份证免费入场"],
  ["客观陈述", "今天下午三点在三楼会议室开会，请准时参加"],
  ["转折句", "东西是好东西，就是价格实在劝退，纠结了半个月还是没下单"]
];
$b("bmix").onclick = () => {
  $b("btxt").value = BMIX.map(x => x[1]).join("\n");
  bDemoRaw = null; bDemoLabels = null; bResult = null;
  bUpdateCount();
  $b("bres").innerHTML = `<p class="note">已载入 ${BMIX.length} 条多领域示例（${[...new Set(BMIX.map(x => x[0]))].join(" / ")}）。
    这批<strong>没有人工标签</strong>，所以只出判定和构成，不计算准确率——要验证效果得用带标签的测试集。</p>`;
};
$b("brun").onclick = async () => {
  const texts = bLines();
  if (!texts.length) {
    $b("bres").innerHTML = `<p class="note">先粘贴几条文本，或点「载入多领域示例」「载入带标签测试集」。</p>`;
    return;
  }
  const body = { texts };
  // 只有原文没被改动过才带标签，避免用户改了几行导致标签错位
  if (bDemoLabels && bDemoRaw && $b("btxt").value === bDemoRaw && bDemoLabels.length === texts.length) {
    body.labels = bDemoLabels;
  }
  const btn = $b("brun");
  btn.disabled = true; btn.textContent = "分析中…";
  try {
    const r = await fetch("/api/batch", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "HTTP " + r.status);
    bResult = d; bFilter = "all"; renderBatch();
  } catch (e) {
    $b("bres").innerHTML = `<p class="note">分析失败：${esc(e.message)}</p>`;
  } finally {
    btn.disabled = false; btn.textContent = "开始分析";
  }
};

function renderBatch() {
  const d = bResult, s = d.summary, n = d.n;
  const pct = v => (v * 100).toFixed(1) + "%";
  const k = (v, n2, cls) => `<div class="k ${cls || ""}"><div class="v">${v}</div><div class="n">${n2}</div></div>`;
  let kpis = [k(n, "分析条数"), k(s.pos, "判为正面", "pos"), k(s.neg, "判为负面", "neg"),
              k(s.neu, "判为中性", "warn"), k(s.split, "模型有分歧", "warn"),
              k(d.elapsed_ms + " ms", "总耗时"), k(d.throughput, "条 / 秒")];
  if (d.labeled) kpis.push(k(pct(s.accuracy), "共识准确率", "warn"));

  const pPos = (s.pos / n) * 100, pNeg = (s.neg / n) * 100, pNeu = (s.neu / n) * 100;
  const bar = `
    <div class="dbar"><i style="width:${pNeg}%;background:#e74c3c"></i><i style="width:${pNeu}%;background:#95a5a6"></i><i style="width:${pPos}%;background:#2ecc71"></i></div>
    <div class="dleg">
      <span><s style="background:#e74c3c"></s>负面 ${s.neg} 条（${pNeg.toFixed(1)}%）</span>
      <span><s style="background:#95a5a6"></s>中性 ${s.neu} 条（${pNeu.toFixed(1)}%）</span>
      <span><s style="background:#2ecc71"></s>正面 ${s.pos} 条（${pPos.toFixed(1)}%）</span>
      <span>全部模型一致 ${pct(s.unanimous_rate)}</span>
    </div>`;

  const strip = d.models.map(m => {
    const key = m.key, v = d.per_model[key] || {};
    return `<span class="m"><b>${m.name}</b> 负 ${v.neg} · 中 ${v.neu} · 正 ${v.pos}`
      + (v.accuracy != null ? ` · 准确 ${pct(v.accuracy)}` : "")
      + `</span>`;
  }).join("");

  const cnt = { all: n, neg: s.neg, neu: s.neu, pos: s.pos, split: s.split,
                miss: d.labeled ? d.items.filter(x => x.hit === 0).length : 0 };
  const chips = [["all", "全部"], ["neg", "负面"], ["neu", "中性"], ["pos", "正面"], ["split", "有分歧"]];
  if (d.labeled) chips.push(["miss", "判错"]);

  const list = d.items.filter(x =>
    bFilter === "pos" ? x.consensus === "正面" :
    bFilter === "neg" ? x.consensus === "负面" :
    bFilter === "neu" ? x.consensus === "中性" :
    bFilter === "split" ? !x.unanimous :
    bFilter === "miss" ? x.hit === 0 : true);

  const head = `<tr><th>#</th><th>原文</th><th>共识判定</th><th>票数分布</th><th>平均概率（正/中/负）</th>`
    + (d.labeled ? `<th>真实</th><th>对错</th>` : "") + `</tr>`;
  const idxOf = new Map(d.items.map((x, i) => [x, i + 1]));
  const rows = list.slice(0, BATCH_ROWS).map(x => {
    const i = idxOf.get(x);
    const cls = {"正面": "y", "负面": "n", "中性": "p"}[x.consensus] || "n";
    const tag = `<span class="tag ${cls}">${x.consensus}</span>`;
    const v = x.votes || {};
    const vote = x.unanimous ? `<span style="color:#7f8c8d">${x.agree}/${d.models.length}</span>`
      : `<span style="color:#b9770e;font-weight:600">负${v["负面"]||0} 中${v["中性"]||0} 正${v["正面"]||0}</span>`;
    const raw = x.text.length > 96 ? x.text.slice(0, 96) + "…" : x.text;
    const mp = x.mean_probs || {};
    return `<tr class="${d.labeled && x.hit === 0 ? "bad" : ""}">
      <td>${i}</td>
      <td class="tx" title="${esc(x.text)}">${esc(raw)}</td>
      <td>${tag}</td><td>${vote}</td>
      <td>${(mp["正面"]||0).toFixed(2)} / ${(mp["中性"]||0).toFixed(2)} / ${(mp["负面"]||0).toFixed(2)}</td>
      ${d.labeled ? `<td>${LABELS3[x.label] || x.label}</td>
        <td><span class="mk ${x.hit ? "y" : "n"}">${x.hit ? "✓" : "✗"}</span></td>` : ""}
    </tr>`;
  }).join("");

  const more = list.length > BATCH_ROWS
    ? `表格仅显示前 ${BATCH_ROWS} 条，导出 CSV 含全部 ${list.length} 条。` : "";
  const trunc = d.truncated ? `另有 ${d.truncated} 条超出 2000 条上限未分析。` : "";

  $b("bres").innerHTML = `
    <div class="bkpi">${kpis.join("")}</div>${bar}
    <div class="mstrip">${strip}</div>
    <div class="brow">
      ${chips.map(([f, t]) => `<button class="fbtn${bFilter === f ? " on" : ""}" data-f="${f}">${t}<span class="c">${cnt[f]}</span></button>`).join("")}
      <span class="stat">当前显示 ${list.length} 条</span>
      <button class="gbtn" id="bcsv">导出 CSV</button>
    </div>
    <table class="btable"><thead>${head}</thead><tbody>${rows}</tbody></table>
    <div class="bnote">${more}${trunc}${d.labeled ? "「✗」标红的是共识判定与真实标签不符的条目。" : "上传的文件没有标签，所以不计算准确率；用「载入测试集样本」可以看带标签的版本。"}</div>`;

  $b("bres").querySelectorAll("[data-f]").forEach(b => {
    b.onclick = () => { bFilter = b.dataset.f; renderBatch(); };
  });
  $b("bcsv").onclick = exportBatchCsv;
}

function exportBatchCsv() {
  const d = bResult;
  if (!d) return;
  const head = ["序号", "原文", "共识判定", "票数分布", "正面概率", "中性概率", "负面概率"];
  if (d.labeled) head.push("真实标签", "是否正确");
  const q = v => `"${String(v).replace(/"/g, '""')}"`;
  const lines = [head.map(q).join(",")];
  d.items.forEach((x, i) => {
    const v = x.votes || {}, mp = x.mean_probs || {};
    const row = [i + 1, x.text, x.consensus,
                 `负${v["负面"] || 0} 中${v["中性"] || 0} 正${v["正面"] || 0}`,
                 (mp["正面"] || 0).toFixed(4), (mp["中性"] || 0).toFixed(4), (mp["负面"] || 0).toFixed(4)];
    if (d.labeled) row.push(LABELS3[x.label] || x.label, x.hit ? "正确" : "错误");
    lines.push(row.map(q).join(","));
  });
  const blob = new Blob(["\uFEFF" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `批量情感分析_三分类_${d.n}条.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

bUpdateCount();

/* 实验图表翻页图册 */
function fbBindToggles(root, after) {
  root.querySelectorAll(".fb-tog").forEach(btn => {
    btn.onclick = () => {
      const pan = root.querySelector(`[data-pid="${btn.dataset.pan}"]`);
      const open = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", open ? "false" : "true");
      if (pan) pan.classList.toggle("open", !open);
      if (after) after();
    };
  });
}

(function () {
  const box = document.getElementById("fb");
  if (!box) return;
  const track = box.querySelector(".fb-track");
  const slides = box.querySelectorAll(".fb-slide");
  const dots = [...box.querySelectorAll(".fb-dot")];
  const prev = box.querySelector(".fb-nav.prev");
  const next = box.querySelector(".fb-nav.next");
  const cur = document.getElementById("fbcur");
  const stage = box.querySelector(".fb-stage");
  const n = slides.length;
  let i = 0;

  function fit() {
    track.style.height = slides[i].offsetHeight + "px";
    const fig = slides[i].querySelector(".fb-fig");
    if (fig) stage.style.setProperty("--fh", fig.offsetHeight + "px");
  }

  function go(k) {
    i = Math.max(0, Math.min(n - 1, k));
    track.style.transform = `translateX(${-i * 100}%)`;
    dots.forEach((d, j) => d.classList.toggle("on", j === i));
    prev.disabled = i === 0;
    next.disabled = i === n - 1;
    if (cur) cur.textContent = i + 1;
    fit();
  }

  prev.onclick = () => go(i - 1);
  next.onclick = () => go(i + 1);
  dots.forEach((d, j) => { d.onclick = () => go(j); });

  fbBindToggles(box, fit);

  document.addEventListener("keydown", e => {
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    const r = box.getBoundingClientRect();
    if (r.bottom < 0 || r.top > window.innerHeight) return;
    if (e.key === "ArrowLeft") go(i - 1);
    if (e.key === "ArrowRight") go(i + 1);
  });

  let sx = null;
  const vp = box.querySelector(".fb-vp");
  vp.addEventListener("touchstart", e => { sx = e.touches[0].clientX; }, { passive: true });
  vp.addEventListener("touchend", e => {
    if (sx === null) return;
    const dx = e.changedTouches[0].clientX - sx;
    if (Math.abs(dx) > 45) go(i + (dx < 0 ? 1 : -1));
    sx = null;
  });

  go(0);
  window.__fbFit = fit;          // 切到「实验与评估」时重新量高度（隐藏时高度为 0）
  window.addEventListener("load", fit);
  window.addEventListener("resize", fit);
  box.querySelectorAll(".fb-fig img").forEach(im => {
    if (!im.complete) im.addEventListener("load", fit);
  });
})();

/* 单图区块（十模型）复用同一套折叠按钮 */
document.querySelectorAll(".fb-single").forEach(el => fbBindToggles(el));

/* 三分类指标表：从 /api/results 动态渲染，指标更新后刷新页面即生效 */
(async function fillMetrics() {
  const t = document.getElementById("tbl3");
  if (!t) return;
  try {
    const d = await (await fetch("/api/results")).json();
    const list = d.models || [];
    if (!list.length) throw new Error("空指标");
    const best = Math.max(...list.map(m => m.metrics.f1_macro));
    t.querySelector("tbody").innerHTML = list.map(m => {
      const mt = m.metrics, pc = mt.per_class || {};
      const f = k => ((pc[k] || {}).f1 ?? 0).toFixed(4);
      const cls = mt.f1_macro === best ? " class='best'" : "";
      const tt = m.train_time_s == null ? "—" : (m.train_time_s > 120 ? (m.train_time_s / 60).toFixed(1) + " min" : m.train_time_s + " s");
      return `<tr${cls}><td>${esc(m.model)}</td><td>${mt.accuracy.toFixed(4)}</td>`
        + `<td>${mt.f1_macro.toFixed(4)}</td><td>${f("负面")}</td><td>${f("正面")}</td>`
        + `<td>${f("中性")}</td><td>${tt}</td></tr>`;
    }).join("");
  } catch (e) {
    t.querySelector("tbody").innerHTML =
      `<tr><td colspan="7" style="color:#c0392b">指标加载失败：请确认服务端已启动（python src/demo_server3.py）</td></tr>`;
  }
})();

console.log("sentiment dashboard " + VER);
