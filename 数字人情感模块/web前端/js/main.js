import * as THREE from 'three';
import { createScene } from './scene.js';
import { loadModel } from './model-loader.js';
import { FaceController } from './face-controller.js?v=f2';
import { EMOTIONS, EMOTION_ORDER, getEmotionShape, analyzeEmotion } from './emotion.js?v=e11';
import { chatWithBot, resetChatMemory } from './api.js';
import { renderMarkdown, looksLikeMarkdown } from './markdown.js';
import { initInteraction } from './interaction.js?v=13';

const container = document.getElementById('canvas-container');
const { scene, camera, renderer, controls } = createScene(container);

// ⭐ 版本标记：控制台看到这一行才说明浏览器加载的是新版 JS（不是缓存）
console.log('🧩 小灵 main.js v3.1.2 — 笑自带闭口 + 全量音素修正 + 点击互动（语音仍走 <audio> 直出 mp3）');

window.THREE = THREE;
window.scene = scene;
window.camera = camera;
window.controls = controls;

let faceMeshes = [];
let model = null;
let face = null; // ⭐ 分层形态键控制器（情绪/口型/眨眼统一出口）
let interaction = null; // ⭐ v3.1 点击互动（射线拾取 + 头姿偏移 + 气泡）

// ============================================================
//  ⭐ v1.8 本地偏好（静音 / 语速 / 音调 / 音色 / 自动识别）
// ============================================================
const PREF_KEY = 'dh_prefs_v1';
const prefs = Object.assign(
    { muted: false, rate: 1.0, pitch: 1.0, voiceURI: '', autoEmotion: true,
      lipDur: 210, commaPause: 480, stopPause: 720, lipAmp: 1.0 },
    JSON.parse(localStorage.getItem(PREF_KEY) || '{}')
);
function savePrefs() {
    try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch (e) { /* 隐私模式忽略 */ }
}

// ⭐ v3.1.47 声情联动：情绪对语速/音调/音量的乘数（叠在用户手动设置之上，不写回 prefs）
//   喜=轻快上扬，怒=快而沉，哀=缓慢轻柔，平静=基准
//   v3.1.47 调整：哀 pitch -5Hz→-2.5Hz（整句硬压 5Hz 会显得闷、语调轮廓反而失真），
//   补 volume 维度（哀=轻声细语感）；句尾渐弱由 fetchEdgeTtsOnce 的标点变换负责
const PROSODY_BY_EMOTION = {
    neutral: { rate: 1.00, pitch: 1.00, volume: 1.00 },
    happy:   { rate: 1.10, pitch: 1.15, volume: 1.05 },
    angry:   { rate: 1.05, pitch: 0.90, volume: 1.02 },
    sad:     { rate: 0.90, pitch: 0.95, volume: 0.93 },
};
let emotionProsody = { rate: 1.00, pitch: 1.00, volume: 1.00 };
// 实际生效值 = 用户基准 × 情绪乘数（限幅防止越界）
const effRate = () => Math.max(0.5, Math.min(2.0, prefs.rate * emotionProsody.rate));
const effPitch = () => Math.max(0.5, Math.min(2.0, prefs.pitch * emotionProsody.pitch));
const effVolume = () => Math.max(0.1, Math.min(1.2, 1.0 * emotionProsody.volume));

// ?v= 破浏览器对 59MB 模型的强缓存（模型已做唇峰上提 + 笑自带闭口）
loadModel(scene, 'models/new_model.glb?v=v311restored', (loaded, total) => {
        const loadText = document.getElementById('loadText');
        const loadBar = document.getElementById('loadBar');
        if (total > 0) {
            const pct = Math.min(100, Math.round((loaded / total) * 100));
            if (loadText) loadText.textContent = `⏳ 加载数字人模型... ${pct}%`;
            if (loadBar) loadBar.style.width = pct + '%';
        } else {
            const mb = (loaded / 1048576).toFixed(1);
            if (loadText) loadText.textContent = `⏳ 加载数字人模型... ${mb} MB`;
            if (loadBar) loadBar.style.width = '40%';
        }
    })
    .then((result) => {
        model = result.model;
        faceMeshes = result.faceMeshes;

        window.myModel = model;
        window.faceMeshes = faceMeshes;

        // ⭐ 初始化分层控制器：情绪层 / 口型层 / 待机层
        face = new FaceController(faceMeshes);
        window.face = face;
        console.log('🎭 分层控制器就绪，绑定形态键数:', face.keys.length);

        // ⭐ v3.1 点击互动：点头顶/眼睛/脸颊/嘴/身体各有不同反应，双击彩蛋
        try {
            interaction = initInteraction({
                camera,
                dom: renderer.domElement,
                getModel: () => model,
                face,
                setEmotion: (name, i) => setEmotion(name, i),
                speak: (text) => speakText(text),
                busy: () => !!edgeAudioEl || !!currentUtterance,
            });
            console.log('👆 点击互动已启用');
        } catch (e) {
            console.warn('点击互动初始化失败（不影响其他功能）:', e);
        }

        const loading = document.getElementById('loading');
        if (loading) loading.classList.add('hidden');

        const statusBadge = document.getElementById('statusBadge');
        const statusText = document.getElementById('statusText');
        if (statusBadge) {
            statusBadge.textContent = '待机';
            statusBadge.className = 'badge idle';
        }
        if (statusText) statusText.textContent = '就绪';

        // ⭐ v2.3 加载完成后自动打招呼（一次性，走完整情绪+口型链路）
        setTimeout(() => {
            speakText('你好呀，我是小灵，很高兴见到你！今天想聊点什么？');
        }, 700);

        console.log('✅ 模型加载完成，网格数:', faceMeshes.length);
    })
    .catch((err) => {
        console.error('❌ 模型加载失败:', err);
        const loading = document.getElementById('loading');
        if (loading) {
            loading.innerHTML = `
                <p style="color:#ff6b6b;">❌ 模型加载失败</p>
                <p style="color:#888;font-size:12.5px;margin-top:6px;">${String(err && err.message || err).slice(0, 120)}</p>
                <button onclick="location.reload()" style="margin-top:16px;padding:9px 26px;border:none;border-radius:10px;background:#4fc3f7;color:#0a0a12;font-size:14px;font-weight:600;cursor:pointer;">重试</button>
            `;
        }
    });

// ============================================================
//  字数统计
// ============================================================
const textInput = document.getElementById('textInput');
const charCount = document.getElementById('charCount');

if (textInput && charCount) {
    charCount.textContent = `字数: ${textInput.value.length}`;
    textInput.addEventListener('input', () => {
        charCount.textContent = `字数: ${textInput.value.length}`;
    });
}

// ============================================================
//  ⭐ 阿拉伯数字 → 中文数字
// ============================================================
// ============================================================
//  ⭐ 阿拉伯数字 → 中文数字（智能转换）
// ============================================================
function convertNumbersToChinese(text) {
    const digits = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    const units = ['', '十', '百', '千'];

    function numToChinese(num) {
        if (num === 0) return '零';

        // 4 位以内
        if (num < 10000) {
            let str = String(num);
            let result = '';
            let len = str.length;
            let zeroFlag = false;

            for (let i = 0; i < len; i++) {
                const digit = parseInt(str[i]);
                const unit = units[len - 1 - i];

                if (digit === 0) {
                    zeroFlag = true;
                } else {
                    if (zeroFlag) {
                        result += '零';
                        zeroFlag = false;
                    }
                    // 特殊处理：10-19 读"十几"而非"一十几"
                    if (digit === 1 && unit === '十' && i === 0) {
                        result += unit;
                    } else {
                        result += digits[digit] + unit;
                    }
                }
            }
            return result;
        }

        // 4 位以上，逐位读（简化处理）
        return String(num).split('').map(d => digits[parseInt(d)]).join('');
    }

    return text.replace(/\d+/g, (match, offset, fullText) => {
        const num = parseInt(match);
        // 看数字后面跟的是什么
        const after = fullText.slice(offset + match.length, offset + match.length + 1);

        // 年份：4 位数 + 后面跟"年"
        if (match.length === 4 && after === '年') {
            return match.split('').map(d => digits[parseInt(d)]).join('');
        }

        // 日期：1-2 位数 + 后面跟"月"或"日"
        if ((after === '月' || after === '日') && num <= 31) {
            return numToChinese(num);
        }

        // 其他：按普通数字读
        return numToChinese(num);
    });
}
// ============================================================
//  ⭐ v3.1.46 儿化音预处理（只影响朗读文本，不改页面显示）
// ============================================================
// 扣子回复常写"歇会/等会/一会儿漏儿字"，edge-TTS 照字面读会缺儿化音。
// 把口语中习惯儿化的词补上"儿"，让语音自然；聊天气泡仍显示原文。
// 保守词表：只处理"X会"类高频词，避免误伤"会议/会话/开会"等词。
function applyErhua(text) {
    const rules = [
        // v3.1.48：edge-tts 读「歇会儿」会把「会」重读得很生硬（歇HUÌR），
        // 换成高频搭配「歇一会儿」后自然轻读，儿化音保留（用户试听 G 版本选定）
        [/歇会儿?/g, '歇一会儿'],
        // 等会儿 / 一会儿 / 这会儿 / 那会儿 / 哪会儿 / 半会儿
        // 负向断言排除：已带"儿"的、"会议/会话"开头的
        [/等会(?!儿)(?!议|话)/g, '等会儿'],
        [/一会(?!儿)(?!议|话)/g, '一会儿'],
        [/这会(?!儿)(?!议|话)/g, '这会儿'],
        [/那会(?!儿)(?!议|话)/g, '那会儿'],
        [/哪会(?!儿)(?!议|话)/g, '哪会儿'],
        [/半会(?!儿)(?!议)/g, '半会儿'],
    ];
    let out = text;
    for (const [re, rep] of rules) out = out.replace(re, rep);
    return out;
}

// ============================================================
//  ⭐ 音素 → 形态键映射
// ============================================================
// v2.8 精细化音素表：
//  · 元音按舌位高低给不同开口度，圆唇/展唇用 pucker / stretch 区分
//  · 声母按发音部位建模：双唇音真闭唇（mouthClose）、唇齿音下唇内卷、卷舌音轻撮
//  · 新增鼻韵尾 n / ng 的收口形状
const PHONEME_MAP = {
    // ── 单韵母 ──
    // v3.1：开口度按舌位高低排队 a(0.80) > ê(0.44) > o/e(0.34) > u/ü(0.13~0.14) > i(0.10)
    'a': { jawOpen: 0.80, mouthStretchLeft: 0.12, mouthStretchRight: 0.12 },
    // ê [ɛ]：ie / üe / ian / üan 里的那个"也"字音，比 e 更开、更展唇
    'ê': { jawOpen: 0.44, mouthStretchLeft: 0.36, mouthStretchRight: 0.36, mouthUpperUpLeft: 0.08, mouthUpperUpRight: 0.08 },
    'o': { jawOpen: 0.34, mouthFunnel: 0.66, mouthPucker: 0.16 },
    'e': { jawOpen: 0.34, mouthStretchLeft: 0.28, mouthStretchRight: 0.28, mouthFunnel: 0.10, mouthUpperUpLeft: 0.06, mouthUpperUpRight: 0.06 },
    'i': { jawOpen: 0.10, mouthStretchLeft: 0.50, mouthStretchRight: 0.50, mouthUpperUpLeft: 0.12, mouthUpperUpRight: 0.12 },
    'u': { jawOpen: 0.14, mouthPucker: 0.78, mouthFunnel: 0.30 },
    'ü': { jawOpen: 0.13, mouthPucker: 0.62, mouthFunnel: 0.34, mouthStretchLeft: 0.08, mouthStretchRight: 0.08 },
    'er': { jawOpen: 0.28, mouthStretchLeft: 0.18, mouthStretchRight: 0.18, mouthShrugLower: 0.16, mouthRollLower: 0.10 },

    // ── 舌尖元音（v3.1 新增）──
    // 此前 zhi/chi/shi/ri 与 zi/ci/si 的 "i" 被当成舌面 i，说"是、知、字"时嘴拉得跟"一"一样宽，
    // 实测这是最出戏的一处：舌尖元音几乎不展唇，只是微张。
    'i_back': { jawOpen: 0.12, mouthStretchLeft: 0.16, mouthStretchRight: 0.16, mouthUpperUpLeft: 0.04, mouthUpperUpRight: 0.04 },
    'i_front': { jawOpen: 0.10, mouthStretchLeft: 0.20, mouthStretchRight: 0.20 },

    // ── 鼻韵尾（收口）──
    // v3.1：韵尾与声母分开建模 —— 声母 n（拿/n/）嘴是开的，韵尾 n（an 的尾）舌尖抵齿龈、嘴几乎闭合
    'n': { jawOpen: 0.12, mouthStretchLeft: 0.06, mouthStretchRight: 0.06 },
    'n_final': { jawOpen: 0.05, mouthClose: 0.22 },
    // ng 是软腭鼻音：舌根抬起、双唇完全不动，绝不能有 mouthClose（会变成 m 的闭嘴）
    'ng_final': { jawOpen: 0.12 },
    'ng': { jawOpen: 0.12 },

    // ── 声母 ──
    // v3.1：双唇音闭唇加强（0.45~0.55 → 0.58~0.70），此前"爸爸/妈妈"看着像在抿嘴而不是闭合
    'b': { jawOpen: 0.02, mouthClose: 0.68, mouthPressLeft: 0.26, mouthPressRight: 0.26 },
    'p': { jawOpen: 0.03, mouthClose: 0.70, mouthPressLeft: 0.36, mouthPressRight: 0.36 },
    'm': { jawOpen: 0.02, mouthClose: 0.58, mouthPressLeft: 0.22, mouthPressRight: 0.22 },
    // 唇齿音 f：下唇必须内卷贴住上门齿，0.12 太轻看不出唇齿接触
    'f': { jawOpen: 0.06, mouthClose: 0.18, mouthLowerDownLeft: 0.14, mouthLowerDownRight: 0.14, mouthRollLower: 0.24 },
    'd': { jawOpen: 0.09, mouthStretchLeft: 0.06, mouthStretchRight: 0.06 },
    't': { jawOpen: 0.11, mouthStretchLeft: 0.06, mouthStretchRight: 0.06 },
    'l': { jawOpen: 0.12, mouthStretchLeft: 0.08, mouthStretchRight: 0.08 },
    'g': { jawOpen: 0.08, mouthClose: 0.05 },
    'k': { jawOpen: 0.12, mouthClose: 0.05 },
    'h': { jawOpen: 0.12, mouthFunnel: 0.08 },
    'j': { jawOpen: 0.04, mouthStretchLeft: 0.22, mouthStretchRight: 0.22, mouthUpperUpLeft: 0.05, mouthUpperUpRight: 0.05 },
    'q': { jawOpen: 0.06, mouthStretchLeft: 0.22, mouthStretchRight: 0.22 },
    'x': { jawOpen: 0.05, mouthStretchLeft: 0.25, mouthStretchRight: 0.25 },
    'zh': { jawOpen: 0.08, mouthPucker: 0.18, mouthFunnel: 0.10 },
    'ch': { jawOpen: 0.11, mouthPucker: 0.18, mouthFunnel: 0.10 },
    'sh': { jawOpen: 0.08, mouthPucker: 0.22, mouthFunnel: 0.12 },
    'r': { jawOpen: 0.08, mouthPucker: 0.20, mouthShrugLower: 0.10 },
    'z': { jawOpen: 0.04, mouthStretchLeft: 0.10, mouthStretchRight: 0.10 },
    'c': { jawOpen: 0.07, mouthStretchLeft: 0.10, mouthStretchRight: 0.10 },
    's': { jawOpen: 0.04, mouthStretchLeft: 0.14, mouthStretchRight: 0.14 },
    'y': { jawOpen: 0.04, mouthStretchLeft: 0.20, mouthStretchRight: 0.20 },
    'w': { jawOpen: 0.06, mouthPucker: 0.40, mouthFunnel: 0.15 },
};

// v3.1 复韵母 = 两三个目标之间的滑动（真人说话嘴形是渐变的，不是跳变）
// 格式：'韵母': [[目标音, 时长占比], ...]
// 相对 v2.8 的三处修正：
//   ① 补齐正字法缩写拆开后的三合元音（iou / uei / uai / uen），此前被压成两段，滑得太快像抽搐
//   ② ian / ie / üe / üan 里的中段用 ê（[ɛ]）而不是 e（[ɤ]），"也、边、月"的开口被低估了
//   ③ 韵尾改用 n_final / ng_final，与声母 n 分开（鼻音收口 vs 开口的 n）
const COMPOUND_FINALS = {
    // ── 二合元音 ──
    'ai': [['a', 0.60], ['i', 0.40]],
    'ei': [['e', 0.55], ['i', 0.45]],
    'ao': [['a', 0.60], ['u', 0.40]],
    'ou': [['o', 0.55], ['u', 0.45]],
    'ia': [['i', 0.35], ['a', 0.65]],
    'ie': [['i', 0.42], ['ê', 0.58]],
    'üe': [['ü', 0.42], ['ê', 0.58]],
    'ua': [['u', 0.35], ['a', 0.65]],
    'uo': [['u', 0.38], ['o', 0.62]],
    // ── 三合元音（中间那个过渡元音必须给足时长，否则听感上"跳"过去）──
    'iao': [['i', 0.22], ['a', 0.46], ['u', 0.32]],
    'iou': [['i', 0.32], ['o', 0.30], ['u', 0.38]],
    'uai': [['u', 0.28], ['a', 0.40], ['i', 0.32]],
    'uei': [['u', 0.28], ['e', 0.34], ['i', 0.38]],
    // ── 鼻韵母 ──
    'an': [['a', 0.68], ['n_final', 0.32]],
    'en': [['e', 0.66], ['n_final', 0.34]],
    'ang': [['a', 0.64], ['ng_final', 0.36]],
    'eng': [['e', 0.58], ['ng_final', 0.42]],
    'ong': [['u', 0.48], ['ng_final', 0.52]],
    'ian': [['i', 0.18], ['ê', 0.48], ['n_final', 0.34]],
    'in': [['i', 0.70], ['n_final', 0.30]],
    'iang': [['i', 0.18], ['a', 0.46], ['ng_final', 0.36]],
    'ing': [['i', 0.64], ['ng_final', 0.36]],
    'iong': [['i', 0.16], ['ü', 0.36], ['ng_final', 0.48]],
    'uan': [['u', 0.28], ['a', 0.42], ['n_final', 0.30]],
    'uen': [['u', 0.30], ['e', 0.36], ['n_final', 0.34]],
    'uang': [['u', 0.28], ['a', 0.42], ['ng_final', 0.30]],
    'ueng': [['u', 0.30], ['e', 0.34], ['ng_final', 0.36]],
    'üan': [['ü', 0.30], ['ê', 0.42], ['n_final', 0.28]],
    'ün': [['ü', 0.70], ['n_final', 0.30]],
};

// 拼音缩写别名：解析层已经还原成 iou/uei/uen，这里保留旧键只为兼容绕过解析的调用
COMPOUND_FINALS['iu'] = COMPOUND_FINALS['iou'];
COMPOUND_FINALS['ui'] = COMPOUND_FINALS['uei'];
COMPOUND_FINALS['un'] = COMPOUND_FINALS['uen'];

// 旧版定时器路径（legacySpeak）兜底：复韵母取第一个目标形状
for (const [k, parts] of Object.entries(COMPOUND_FINALS)) {
    if (!PHONEME_MAP[k]) PHONEME_MAP[k] = PHONEME_MAP[parts[0][0]] || { jawOpen: 0.3 };
}

// ============================================================
//  拼音工具
// ============================================================
// 高频多音字纠正：pinyin-pro 默认取最常用读音，会把「了」读成 liao3
// 但它在句子末尾几乎一律是轻声 le，读 liao 会让嘴多滑一段 i→a→u，明显不对
const PINYIN_OVERRIDE = { '了': 'le' };

function getPinyin(char) {
    const ov = PINYIN_OVERRIDE[char];
    if (ov) return ov;
    try {
        if (window.pinyinPro && typeof window.pinyinPro.pinyin === 'function') {
            return window.pinyinPro.pinyin(char, {
                toneType: 'none',
                type: 'string',
            }) || '';
        }
    } catch (e) {
        console.warn('拼音转换失败:', char, e);
    }
    return '';
}

// ⭐ v3.1 标准声韵母拆分
// 旧版用 `lower.includes(v)` 猜韵母，顺序一错就全错：zhuan 含 "an" 所以被当成 an、
// guai 含 "ai" 被当成 ai、shi 含 "i" 被当成舌面 i。全量体检 407 个真实音节，错 99 个（24%）。
// 现在按拼音正字法做确定性拆分：声母最长匹配 → 零声母还原 → 缩写还原 → 舌尖元音。
const SYLLABLE_CONS = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's'];

// 零声母还原：y / w 只是正字法符号，本身不是声母，不单独摆口型
// yi→i、you→iou、ye→ie、yu→ü、yue→üe、yun→ün、yuan→üan、yong→iong …
// wu→u、wei→uei、wen→uen、wo→uo、wang→uang、weng→ueng …
const ZERO_INITIAL = {
    'y': { 'i': 'i', 'u': 'ü', 'ue': 'üe', 'uan': 'üan', 'un': 'ün', 'ou': 'iou', 'e': 'ie', 'ao': 'iao', 'an': 'ian', 'in': 'in', 'ang': 'iang', 'ing': 'ing', 'ong': 'iong' },
    'w': { 'u': 'u', 'a': 'ua', 'o': 'uo', 'ai': 'uai', 'ei': 'uei', 'an': 'uan', 'en': 'uen', 'ang': 'uang', 'eng': 'ueng' },
};

function splitPinyin(py) {
    const lower = (py || '').toLowerCase().trim();
    if (!lower) return { cons: '', fin: 'a' };

    // 叹词「嗯」写作 ng，直接给鼻音
    if (lower === 'ng') return { cons: '', fin: 'ng_final' };

    let cons = '';
    for (const c of SYLLABLE_CONS) {
        if (lower.startsWith(c)) { cons = c; break; }
    }
    let fin = lower.slice(cons.length);

    if (!cons && ZERO_INITIAL[lower[0]]) {
        const table = ZERO_INITIAL[lower[0]];
        const rest = lower.slice(1);
        fin = table[rest] || rest;
    } else if ((cons === 'j' || cons === 'q' || cons === 'x') && fin[0] === 'u') {
        // j/q/x 后的 u 实际念 ü：居 ju、去 qu、需 xu，写成 ü 才会撮口而不是圆唇后缩
        fin = 'ü' + fin.slice(1);
    } else if (fin === 'iu') {
        fin = 'iou';   // iou 的缩写
    } else if (fin === 'ui') {
        fin = 'uei';   // uei 的缩写
    } else if (fin === 'un') {
        fin = 'uen';   // uen 的缩写
    }

    // 舌尖元音：zhi/chi/shi/ri 是 [ʅ]、zi/ci/si 是 [ɿ]，都不是舌面 i，嘴几乎不展
    if (fin === 'i') {
        if (cons === 'zh' || cons === 'ch' || cons === 'sh' || cons === 'r') fin = 'i_back';
        else if (cons === 'z' || cons === 'c' || cons === 's') fin = 'i_front';
    }

    return { cons, fin };
}

function pinyinToPhonemes(py) {
    const { cons, fin } = splitPinyin(py);
    const out = [];
    if (cons) out.push(cons);
    if (fin) out.push(fin);
    if (!out.length) out.push('a');
    return out;
}

// ============================================================
//  ⭐ v3.0 声调 → 开口度曲线
// ============================================================
// 真人说四声时下颌轨迹是不一样的：四声从最开快速收，二声渐开，三声中间塌下去。
// 之前每个音节从头到尾开口度恒定，听起来平，像在念经。
function getTone(char) {
    if (PINYIN_OVERRIDE[char]) return 5;   // 覆盖表里的都是轻声
    try {
        if (window.pinyinPro && typeof window.pinyinPro.pinyin === 'function') {
            const s = window.pinyinPro.pinyin(char, { toneType: 'num', type: 'string' }) || '';
            const m = s.match(/([1-5])$/);
            return m ? parseInt(m[1], 10) : 5;
        }
    } catch (e) { /* 忽略，按轻声处理 */ }
    return 5;
}

// u ∈ [0,1] 为韵母段内进度，返回 jawOpen 的乘数（1.0 为不做修饰）
function toneCurve(tone, u) {
    switch (tone) {
        case 1: return 1.00;                                   // 阴平：平
        case 2: return 0.96 + 0.10 * u;                        // 阳平：渐开
        case 3: return 0.88 + 0.32 * Math.abs(u - 0.55);       // 上声：中间塌、两头高
        case 4: return 1.10 - 0.24 * u;                        // 去声：开头最开、快速收
        default: return 1.00;                                  // 轻声：不修饰
    }
}

// ============================================================
//  ⭐ 应用形态键（只驱动【口型层】，不再碰眉毛和眼睛）
// ============================================================
// v1.4 之前这里会重置全部嘴部键，导致情绪表情刚出现就被抹掉。
// 现在口型只写自己的层，情绪由 FaceController 的 emotion 层负责，两者叠加。
function applyBlendshape(shape) {
    if (!face) return;
    face.setViseme(shape || {});
}

// ============================================================
//  定时器
// ============================================================
let lipSyncTimer = null;
let speakWatchdog = null;
let lipSession = 0; // ⭐ 口型会话令牌：停止/重置/新一轮朗读时作废所有未触发的定时器回调

/** 状态栏复位（待机 + 就绪 + 音素清空） */
function resetStatusUI() {
    const statusBadge = document.getElementById('statusBadge');
    const statusText = document.getElementById('statusText');
    const phonemeDisplay = document.getElementById('phonemeDisplay');
    if (statusBadge) {
        statusBadge.textContent = '待机';
        statusBadge.className = 'badge idle';
    }
    if (statusText) statusText.textContent = '就绪';
    if (phonemeDisplay) phonemeDisplay.textContent = '音素: —';
    if (face) face.restMouthClose = REST_MOUTH_CLOSE;   // ⭐ 恢复静息唇位
}

// ⭐ v3.1.7 静息唇位：平静时叠加微量 mouthClose（基础网格唇缝天生微张）
const REST_MOUTH_CLOSE = 0.15;

// ============================================================
//  ⭐ 按钮绑定（TTS + 数字转换 + 双保险清零）
// ============================================================
const btnSpeak = document.getElementById('btnSpeak');
const btnStop = document.getElementById('btnStop');
const btnReset = document.getElementById('btnReset');

let currentUtterance = null;

// ============================================================
//  ⭐ 朗读（TTS + 口型 + 自动情绪）—— 可被按钮和对话流程复用
// ============================================================
if (btnSpeak) {
    btnSpeak.addEventListener('click', () => {
        if (typeof gazeFollowMode !== 'undefined' && gazeFollowMode) {
            console.log('👁 注视模式下不能朗读');
            const st = document.getElementById('statusText');
            if (st) { const old = st.textContent; st.textContent = '注视模式下不能朗读'; setTimeout(()=>{ if(st.textContent==='注视模式下不能朗读') st.textContent='就绪'; }, 1500); }
            return;
        }
        speakText(textInput ? textInput.value : '');
    });
}

// ════════════════════════════════════════════════════════════════
// ⭐ v2.7 音频驱动口型：edge TTS 本地服务（127.0.0.1:8900）
//    服务端返回真实语音 + 词级时间轴，前端按音频时钟逐字驱动口型，
//    取代"每字 250ms 猜节奏"；服务未启动时自动回退 legacySpeak。
// ════════════════════════════════════════════════════════════════
// ⭐ v2.9：播放改用 <audio> 元素（不受 AudioContext 手势限制，声音必定是 mp3 本身）
//    AudioContext 只用于「预计算音量包络」，不参与出声，因此 suspended 也不影响播放
let edgeAudioEl = null;
let edgeEnv = null;      // { curve: Float32Array(RMS), rate: 每秒采样数 }
let edgeRaf = 0;
let edgeClockStart = 0;

function b64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
}

function stopEdgeTts() {
    if (edgeRaf) { cancelAnimationFrame(edgeRaf); edgeRaf = 0; }
    if (edgeAudioEl) {
        try {
            edgeAudioEl.onended = null;
            edgeAudioEl.onerror = null;
            edgeAudioEl.pause();
            edgeAudioEl.src = '';
        } catch (e) { /* 已停止 */ }
        edgeAudioEl = null;
    }
}

// ⭐ v2.9 预计算整段音频的 RMS 包络曲线（离线分析，不参与出声）
//    解码失败只是没有力度起伏，绝不影响播放音色
async function computeEnvelope(b64) {
    let ctx = null;
    try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        ctx = new Ctx();
        const buf = await ctx.decodeAudioData(b64ToArrayBuffer(b64));
        const ch = buf.getChannelData(0);
        const rate = 40;                                  // 每秒 40 个采样点
        const n = Math.max(1, Math.ceil(buf.duration * rate));
        const curve = new Float32Array(n);
        const step = Math.max(1, Math.floor(ch.length / n));
        for (let i = 0; i < n; i++) {
            const start = i * step;
            const end = Math.min(ch.length, start + step);
            let sum = 0;
            for (let j = start; j < end; j++) sum += ch[j] * ch[j];
            curve[i] = Math.sqrt(sum / Math.max(1, end - start));
        }
        return { curve, rate };
    } catch (e) {
        console.warn('ℹ️ 包络分析跳过（不影响播放）:', e.message || e);
        return null;
    } finally {
        if (ctx) { try { ctx.close(); } catch (e) { /* ignore */ } }
    }
}

async function fetchEdgeTts(text) {
    // 前端也重试一次：网络抖动时不至于立刻退回系统音色
    for (let attempt = 0; attempt < 2; attempt++) {
        const r = await fetchEdgeTtsOnce(text);
        if (r) return r;
        if (attempt === 0) await new Promise((res) => setTimeout(res, 600));
    }
    return null;
}

async function fetchEdgeTtsOnce(text) {
    try {
        // 轻量清理 markdown 符号，避免 TTS 把 # * 等读出来
        let clean = text
            .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
            .replace(/https?:\/\/\S+/g, '链接')
            .replace(/[#*_`~>|]/g, '')
            .trim();
        if (!clean) return null;
        // v3.1.47 语调整形：哀情绪句尾「。」→「……」，让 edge-tts 自然做出收尾渐弱，
        // 避免安慰的话用明快的降调收尾（只改朗读，不改显示）
        const emo = (window.__getEmotion && window.__getEmotion()) || 'neutral';
        if (emo === 'sad') {
            clean = clean.replace(/。+\s*$/, '……');
        }
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 60000);
        const resp = await fetch('http://127.0.0.1:8900/api/tts', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            // v3.1.47：用户基准 × 情绪乘数 → 声情联动（含音量维度）
            body: JSON.stringify({ text: clean, rate: effRate(), pitch: effPitch(), volume: effVolume() }),
            signal: ctrl.signal,
        });
        clearTimeout(timer);
        if (!resp.ok) {
            console.warn('⚠️ 语音服务返回 ' + resp.status + '，这句改用系统音色');
            return null;
        }
        return await resp.json();
    } catch (e) {
        console.warn('⚠️ 语音服务不可用，这句改用系统音色:', e.message || e);
        return null;
    }
}

async function speakEdgeTry(text) {
    const data = await fetchEdgeTts(text);
    if (!data || !data.audio || !Array.isArray(data.words) || !data.words.length) return false;
    try {
        await playEdge(data);
        return true;
    } catch (e) {
        console.warn('edge TTS 播放失败，回退浏览器 TTS:', e);
        return false;
    }
}

async function playEdge(data) {
    const mySession = ++lipSession;
    stopEdgeTts();
    if (lipSyncTimer) clearTimeout(lipSyncTimer);
    if (speakWatchdog) clearTimeout(speakWatchdog);

    // mouthStretch 阻尼（防眼角抽动）+ 面板幅度 + 实时力度增益
    const STRETCH_DAMP = 0.55;
    const amp = Math.max(0.3, Math.min(1.6, prefs.lipAmp || 1));
    // v3.0：闭唇键不吃力度增益 —— 轻读时 b/p/m 若跟着音量变小，嘴唇就闭不紧了
    function dynShape(base, gain) {
        const g = gain || 1;
        const out = {};
        for (const [k, v] of Object.entries(base || {})) {
            const d = k.indexOf('mouthStretch') === 0 ? STRETCH_DAMP : 1;
            const gg = (k === 'mouthClose' || k.indexOf('mouthPress') === 0) ? 1 + (g - 1) * 0.3 : g;
            out[k] = Math.min(1, v * amp * d * gg);
        }
        return out;
    }

    // 词级时间轴 → 字级排程（有声母的字分到更多时长）
    const schedule = [];
    for (const w of data.words) {
        const list = Array.from(w.text || '');
        if (!list.length) continue;
        const weights = list.map((ch) => {
            const ph = pinyinToPhonemes(getPinyin(ch));
            return ph.length > 1 ? 2 : 1;
        });
        const sum = weights.reduce((a, b) => a + b, 0) || 1;
        let t = w.t;
        list.forEach((ch, i) => {
            const d = (w.dur || 0.25) * weights[i] / sum;
            const py = getPinyin(ch);
            schedule.push({
                start: t, end: t + d, char: ch, py,
                tone: getTone(ch),
                phonemes: pinyinToPhonemes(py),
            });
            t += d;
        });
    }
    if (!schedule.length) throw new Error('空时间轴');

    // 字内分段：声母（按发音方式定时长，塞音要留够闭唇可见时间）
    //           + 韵母（复韵母拆成滑动目标，鼻韵尾收口）
    for (const s of schedule) {
        s.segments = [];
        const total = s.end - s.start;
        if (total <= 0) {
            s.segments.push({ key: 'a', s: s.start, e: s.start });
            continue;
        }
        const ph = s.phonemes.slice();
        const consKey = ph.length >= 2 ? ph[0] : null;
        const finalKey = ph.length >= 2 ? ph[1] : (ph[0] || 'a');

        let consDur = 0;
        if (consKey) {
            const plosive = ['b', 'p', 'd', 't', 'g', 'k'].indexOf(consKey) >= 0;
            const fricative = ['f', 's', 'sh', 'x', 'h', 'z', 'c', 'zh', 'ch'].indexOf(consKey) >= 0;
            consDur = Math.min(total * 0.42, plosive ? 0.07 : fricative ? 0.055 : 0.045);
        }

        let cur = s.start;
        if (consKey) {
            s.segments.push({ key: consKey, s: cur, e: cur + consDur, isFinal: false });
            cur += consDur;
        }

        const rest = s.end - cur;
        const exp = COMPOUND_FINALS[finalKey];
        if (exp) {
            let acc = cur;
            exp.forEach(([k, w], idx) => {
                const isLast = idx === exp.length - 1;
                const d = isLast ? (s.end - acc) : rest * w;
                s.segments.push({ key: k, s: acc, e: acc + d, isFinal: true });
                acc += d;
            });
        } else {
            s.segments.push({ key: finalKey, s: cur, e: s.end, isFinal: true });
        }

        // 每段挂上所属字的信息（展平后做跨字协同发音时要用）
        for (const g of s.segments) {
            g.char = s.char; g.py = s.py; g.tone = s.tone;
        }
    }

    // 展平成一条有序音素段序列：跨字/跨词的过渡都在这条线上算
    const flat = [];
    for (const s of schedule) for (const g of s.segments) flat.push(g);

    const statusBadge = document.getElementById('statusBadge');
    const statusText = document.getElementById('statusText');
    if (statusBadge) { statusBadge.textContent = '播放中'; statusBadge.className = 'badge active'; }
    if (statusText) statusText.textContent = '朗读中...';
    if (face) face.restMouthClose = 0;   // ⭐ 说话时撤销静息闭嘴，口型不被压住

    const phonemeDisplay = document.getElementById('phonemeDisplay');
    const total = schedule[schedule.length - 1].end;
    let lastKey = 'init';

    function resetUI() {
        if (speakWatchdog) clearTimeout(speakWatchdog);
        applyBlendshape({});
        if (face) face.restMouthClose = REST_MOUTH_CLOSE;   // ⭐ 恢复静息唇位
        if (statusBadge) { statusBadge.textContent = '待机'; statusBadge.className = 'badge idle'; }
        if (statusText) statusText.textContent = '就绪';
        if (phonemeDisplay) phonemeDisplay.textContent = '音素: —';
    }

    // ⭐ v2.9 播放：<audio> 元素（不受 AudioContext 手势限制，音色必定是 mp3 本身）
    //    包络在播放前离线预计算，解码失败只是少了力度起伏，绝不退回系统音色
    edgeEnv = await computeEnvelope(data.audio);
    if (mySession !== lipSession) return;

    const audio = new Audio('data:audio/mpeg;base64,' + data.audio);
    audio.preload = 'auto';
    edgeAudioEl = audio;
    audio.onended = () => {
        console.log('✅ edge TTS 播放完成');
        if (edgeRaf) { cancelAnimationFrame(edgeRaf); edgeRaf = 0; }
        applyBlendshape({});
        resetUI();
    };
    audio.onerror = () => {
        console.warn('⚠️ 音频元素播放失败:', audio.error && audio.error.code);
        if (edgeRaf) { cancelAnimationFrame(edgeRaf); edgeRaf = 0; }
        resetUI();
    };

    let started = false;
    const engineTag = document.getElementById('voiceEngine');
    if (!prefs.muted) {
        try {
            await audio.play();
            started = true;
            console.log('🔊 edge TTS 播放（mp3 直出 + 预计算包络）');
            if (engineTag) { engineTag.textContent = 'v3.1.49 · 语音: 晓晓 ✓'; engineTag.style.color = '#4fd18b'; }
        } catch (e) {
            console.warn('🔇 浏览器拒绝自动播放，改静音驱动口型:', e.message || e);
            if (engineTag) { engineTag.textContent = 'v3.1.49 · 语音: 晓晓(静音)'; engineTag.style.color = '#e6a23c'; }
        }
    } else {
        console.log('🔇 静音朗读（仅口型，按时间轴 + 包络）');
        if (engineTag) { engineTag.textContent = 'v3.1.49 · 语音: 已静音'; engineTag.style.color = '#8ab4f8'; }
    }

    let env = 0;
    let segIdx = 0;                                   // 单调游标，避免每帧全表扫描
    const REST = { jawOpen: 0.06, mouthClose: 0.04 };  // 停顿时的自然微张位（不是全闭）
    const MAX_GAP = 0.14;                             // 超过 140ms 的空档是真停顿，不做协同
    // 塞音（爆破音）：闭唇/闭塞要一直绷到爆破那一刻，提前混合会把爆破抹成黏糊过渡
    const PLOSIVE = { b: 1, p: 1, d: 1, t: 1, g: 1, k: 1 };

    // 某段在进度 u 处的形状（声调只修饰韵母段的开口度）
    function segShape(g, u) {
        const base = PHONEME_MAP[g.key] || { jawOpen: 0.3 };
        if (g.isFinal && g.tone && base.jawOpen != null) {
            const m = toneCurve(g.tone, u);
            if (m !== 1) {
                const out = {};
                for (const [k, v] of Object.entries(base)) out[k] = v;
                out.jawOpen = Math.min(1, base.jawOpen * m);
                return out;
            }
        }
        return base;
    }

    // 形状线性插值：w=0 取 a，w=1 取 b。某键只在一侧出现时按比例淡入/淡出
    function lerpShape(a, b, w) {
        if (w <= 0) return a;
        if (w >= 1) return b;
        const out = {};
        for (const k in a) out[k] = a[k] * (1 - w);
        for (const k in b) out[k] = (out[k] || 0) + b[k] * w;
        return out;
    }

    // 交叉淡化半宽：不超过段长的 40%，短音段之间不会互相吃掉
    function blendHalf(dur) {
        return Math.min(0.042, Math.max(0.012, dur * 0.4));
    }

    function tick() {
        if (mySession !== lipSession) return;
        // 播放中用音频真实时钟；静音/被拒时用性能时钟
        const t = started
            ? audio.currentTime
            : Math.max(0, (performance.now() - edgeClockStart) / 1000);

        // 预计算包络查表（重读时嘴张得更大，轻读时收敛）
        let e = 0;
        if (edgeEnv && edgeEnv.curve.length) {
            const idx = Math.min(edgeEnv.curve.length - 1, Math.max(0, Math.floor(t * edgeEnv.rate)));
            e = edgeEnv.curve[idx];
        }
        // 快攻慢放，模拟肌肉惯性
        env = e > env ? env * 0.4 + e * 0.6 : env * 0.88 + e * 0.12;
        const envNorm = Math.max(0, Math.min(1, env * 3.2));
        const gain = 0.78 + 0.37 * envNorm;

        // 游标推进到当前段（音素段首尾相接，t 单调递增）
        if (segIdx >= flat.length || t < flat[segIdx].s) segIdx = 0;
        while (segIdx < flat.length && t >= flat[segIdx].e) segIdx++;

        const cur = segIdx < flat.length ? flat[segIdx] : null;   // 即将/正在播的音素段
        const prev = segIdx > 0 ? flat[segIdx - 1] : null;
        let shape;

        if (cur && t >= cur.s) {
            const dur = Math.max(0.012, cur.e - cur.s);
            const u = Math.max(0, Math.min(1, (t - cur.s) / dur));
            shape = segShape(cur, u);
            const B = blendHalf(dur);

            // ⭐ 前瞻式协同发音：真人不是"这个音说完再摆下一个音"。
            //    边界两侧各给 50% 权重做对称交叉淡化，所以跨边界时形状是连续的。
            //    塞音例外：闭塞保持到爆破瞬间，否则"b/a"就没爆破了。
            if (prev && !PLOSIVE[prev.key] && (t - cur.s) < B && (cur.s - prev.e) < MAX_GAP) {
                shape = lerpShape(shape, segShape(prev, 1), 0.5 * (1 - (t - cur.s) / B));
            }
            const after = segIdx + 1 < flat.length ? flat[segIdx + 1] : null;
            if (after && !PLOSIVE[cur.key] && (cur.e - t) < B && (after.s - cur.e) < MAX_GAP) {
                shape = lerpShape(shape, segShape(after, 0), 0.5 * (1 - (cur.e - t) / B));
            }

            const key = cur.char + '/' + cur.key;
            if (key !== lastKey) {
                lastKey = key;
                if (phonemeDisplay) phonemeDisplay.textContent = '🎤 ' + cur.char + ' (' + cur.py + ')';
            }
        } else {
            // 段间空档：短空档保持上一音（嘴不弹回），长停顿（标点）落到微张呼吸位
            const gapFrom = prev ? prev.e : 0;
            const longPause = !prev || (t - gapFrom) > 0.12;
            shape = longPause ? REST : segShape(prev, 1);
            if (longPause && lastKey !== 'rest') lastKey = 'rest';

            // 临近下一段时平滑起动（起始口型最多吃 50%，与下一段段首的混合值衔接）
            if (cur) {
                const B = blendHalf(Math.max(0.012, cur.e - cur.s));
                const toNext = cur.s - t;
                if (toNext < B) {
                    shape = lerpShape(shape, segShape(cur, 0), 0.5 * (1 - toNext / B));
                }
            }
        }

        applyBlendshape(dynShape(shape, gain));
        if (t < total + 0.12) {
            edgeRaf = requestAnimationFrame(tick);
        } else {
            console.log('✅ 口型时间轴播完');
            applyBlendshape({});
            if (!started) resetUI();   // 静音/被拒时没有 onended，这里收尾
        }
    }

    edgeClockStart = performance.now();
    edgeRaf = requestAnimationFrame(tick);

    // 看门狗：防止 onended 不触发导致状态卡死
    speakWatchdog = setTimeout(resetUI, (total + 4) * 1000);
}

function speakText(input) {
    const rawText = (input || '').trim();
    if (!rawText) {
        console.log('⚠️ 请输入文字');
        return;
    }

    // ⭐ 数字转中文 + 儿化音预处理（v3.1.46）
    const text = applyErhua(convertNumbersToChinese(rawText));
    console.log('▶ 播放（TTS）:', text);

    // ⭐ 自动情绪识别（勾选"自动识别"时生效）
    const autoEmotion = document.getElementById('autoEmotion');
    if (autoEmotion && autoEmotion.checked) {
        const result = analyzeEmotion(rawText);
        console.log('🎭 情绪识别:', result);
        setEmotion(result.emotion, result.intensity || 1);
    }

    window.speechSynthesis.cancel();
    if (lipSyncTimer) clearTimeout(lipSyncTimer);

    // ⭐ v2.7：优先 edge TTS（真实语音 + 词级时间轴），失败回退浏览器 TTS
    const stEl = document.getElementById('statusText');
    if (stEl) stEl.textContent = '合成语音...';
    speakEdgeTry(text).then((ok) => { if (!ok) legacySpeak(text); });
}

/** ⭐ v3.1.49 三线同步开口：预合成语音 → 音频就绪那一刻，
 *  onStart（文字上屏/打字机启动）+ 情绪上脸 + 音频播放同时开始。
 *  韵律参数仍需提前按情绪计算（合成要用），所以情绪只延后「视觉呈现」。
 *  仅对话链路使用；手动朗读等场景继续用 speakText（无文字可同步）。 */
async function speakSynced(input, onStart) {
    const rawText = (input || '').trim();
    if (!rawText) return;

    // 数字转中文 + 儿化音预处理
    const text = applyErhua(convertNumbersToChinese(rawText));
    console.log('▶ 同步播放（TTS 预合成）:', text);

    // ⭐ 自动情绪识别：先只更新韵律/内部状态（合成需要），视觉延后
    const autoEmotion = document.getElementById('autoEmotion');
    let emo = null;
    if (autoEmotion && autoEmotion.checked) {
        emo = analyzeEmotion(rawText);
        console.log('🎭 情绪识别:', emo);
        setEmotion(emo.emotion, emo.intensity || 1, true);
    }

    window.speechSynthesis.cancel();
    if (lipSyncTimer) clearTimeout(lipSyncTimer);

    const stEl = document.getElementById('statusText');
    if (stEl) stEl.textContent = '合成语音...';

    // ⭐ 预合成（不播放）
    const data = await fetchEdgeTts(text);
    const ready = data && data.audio && Array.isArray(data.words) && data.words.length;

    // —— 音频就绪：三线同启 ——
    if (onStart) { try { onStart(); } catch (e) { /* 显示层出错不阻断播放 */ } }
    if (emo) applyEmotionVisual(emo.emotion, emo.intensity || 1);

    if (ready) {
        try {
            await playEdge(data);
            return;
        } catch (e) {
            console.warn('edge TTS 播放失败，回退浏览器 TTS:', e);
        }
    }
    legacySpeak(text);
}

function legacySpeak(text) {
    {
        console.warn('⚠️ 走系统音色（edge 语音不可用）');
        if (face) face.restMouthClose = 0;   // ⭐ 说话时撤销静息闭嘴
        const tag = document.getElementById('voiceEngine');
        if (tag) { tag.textContent = 'v3.1.49 · 语音: 系统音色 ✗'; tag.style.color = '#f56c6c'; }
        currentUtterance = new SpeechSynthesisUtterance(text);
        currentUtterance.lang = 'zh-CN';
        currentUtterance.rate = effRate();
        currentUtterance.pitch = effPitch();
        currentUtterance.volume = Math.min(1, effVolume()); // Web Speech 音量上限 1

        // ⭐ 音色：优先用设置里选的，否则取第一个中文音色
        const voices = window.speechSynthesis.getVoices();
        const chosen = voices.find(v => v.voiceURI === prefs.voiceURI)
            || voices.find(v => v.lang.includes('zh'));
        if (chosen) currentUtterance.voice = chosen;

        // ⭐ 提取字符：中文 + 标点（同时记录每个字符在原文中的位置，供 boundary 校正用）
        const chars = [];
        const charPositions = [];
        for (let i = 0; i < text.length; i++) {
            const char = text[i];
            if (char.match(/[\u4e00-\u9fa5，。！？、；：""''（）《》【】\s]/)) {
                chars.push(char);
                charPositions.push(i);
            }
        }

        if (chars.length === 0) {
            console.log('⚠️ 没有可读的字符');
            return;
        }

        // ⭐ 口型节拍：全部由设置面板可调（跟随语速滑块缩放）
        //    默认 210ms/字 = 实测微软中文音色词内语速，口型略领先观感最自然
        const charDuration = prefs.lipDur / effRate();
        let charIndex = 0;
        let lipStarted = false;
        let startFallback = null;
        const mySession = ++lipSession; // 会话令牌：新一轮朗读作废旧定时器

        // ⭐ 嘴型幅度：口型层整体缩放（情绪层不受影响）
        //    mouthStretch（拉嘴角音）在 Faceit 绑定上会把脸颊连带拉向眼角，
        //    单独压低防止说话时“眼角抽动”（v2.6.1）
        const STRETCH_DAMP = 0.55;
        const amp = Math.max(0.3, Math.min(1.6, prefs.lipAmp || 1));
        function scaleViseme(shape) {
            const out = {};
            for (const [k, v] of Object.entries(shape)) {
                const d = k.indexOf('mouthStretch') === 0 ? STRETCH_DAMP : 1;
                out[k] = Math.min(1, v * amp * d);
            }
            return out;
        }

        function driveLipSync() {
            if (charIndex >= chars.length) {
                lipSyncTimer = setTimeout(() => {
                    applyBlendshape({});
                    console.log('✅ 口型已复位（定时器）');
                }, 200);
                return;
            }

            const char = chars[charIndex];

            // ⭐ 判断标点
            const isPunctuation = /[，。！？、；：""''（）《》【】\s]/.test(char);

            if (isPunctuation) {
                console.log(`⏸ 停顿: "${char}"`);
                applyBlendshape({});

                // 标点停顿（面板可调，跟随语速）
                let pauseDuration = 150 / effRate();
                if (char.match(/[，、；：]/)) pauseDuration = prefs.commaPause / effRate();
                if (char.match(/[。！？]/)) pauseDuration = prefs.stopPause / effRate();

                charIndex++;
                lipSyncTimer = setTimeout(driveLipSync, pauseDuration);
                return;
            }

            // 正常字
            const py = getPinyin(char);
            const phonemes = pinyinToPhonemes(py);

            console.log(`🎤 正在读: ${char} (拼音: ${py})`);

            const phonemeDisplay = document.getElementById('phonemeDisplay');
            if (phonemeDisplay) {
                phonemeDisplay.textContent = `🎤 ${char} (${py})`;
            }

            // 辅音先出、元音跟上（错开间隔也跟随语速）
            phonemes.forEach((phoneme, i) => {
                setTimeout(() => {
                    if (mySession !== lipSession) return;
                    const shape = PHONEME_MAP[phoneme] || { jawOpen: 0.05 };
                    applyBlendshape(scaleViseme(shape));
                }, i * (70 / effRate()));
            });

            charIndex++;
            lipSyncTimer = setTimeout(driveLipSync, charDuration);
        }

        // ⭐ 等语音真正开始发声（onstart）再启动口型，起点对齐；
        //    无 TTS 环境（onstart 不触发）由 900ms 兜底启动
        function startLipSync() {
            if (lipStarted || mySession !== lipSession) return;
            lipStarted = true;
            if (startFallback) clearTimeout(startFallback);
            console.log('🎬 口型与语音同步开始');
            charIndex = 0;
            driveLipSync();
        }

        const statusBadge = document.getElementById('statusBadge');
        const statusText = document.getElementById('statusText');
        if (statusBadge) {
            statusBadge.textContent = '播放中';
            statusBadge.className = 'badge active';
        }
        if (statusText) statusText.textContent = '朗读中...';

        // ⭐ 静音模式：不出声，但口型照常驱动（"哑剧朗读"）
        if (!prefs.muted) {
            currentUtterance.onstart = () => {
                console.log('🔊 TTS 实际开始发声');
                startLipSync();
            };
            // ⭐ boundary 精校：语音引擎每读完一个词会回调位置，
            //    据此把口型快进到实际进度（只前进不后退），消除长句累积漂移。
            //    引擎不支持时无影响（定时器节拍兜底）。
            currentUtterance.onboundary = (e) => {
                if (typeof e.charIndex !== 'number' || !lipStarted) return;
                let i = charIndex;
                while (i < charPositions.length && charPositions[i] < e.charIndex) i++;
                if (i > charIndex && i < chars.length) {
                    console.log(`⏩ boundary 校正: 第${charIndex}字 → 第${i}字`);
                    charIndex = i;
                    if (lipSyncTimer) clearTimeout(lipSyncTimer);
                    driveLipSync();
                }
            };
            window.speechSynthesis.speak(currentUtterance);
            startFallback = setTimeout(() => {
                if (!lipStarted) {
                    console.log('⚠️ 未收到 onstart，兜底启动口型');
                    startLipSync();
                }
            }, 900);
        } else {
            console.log('🔇 静音朗读（仅口型）');
            startLipSync();
        }

        // ⭐ 看门狗：部分环境（无音频设备 / 无头浏览器）不会触发 onend，
        //    到预计结束时间还没收到就强制复位界面，避免状态永远卡在"播放中"
        if (speakWatchdog) clearTimeout(speakWatchdog);
        speakWatchdog = setTimeout(() => {
            console.log('⚠️ 未收到 onend，看门狗复位界面');
            resetStatusUI();
        }, chars.length * charDuration + 5000);

        currentUtterance.onend = () => {
            console.log('✅ TTS 播放完成');
            if (speakWatchdog) clearTimeout(speakWatchdog);
            if (lipSyncTimer) clearTimeout(lipSyncTimer);
            applyBlendshape({});
            if (face) face.restMouthClose = REST_MOUTH_CLOSE;   // ⭐ 恢复静息唇位
            console.log('✅ 口型已复位（onend）');

            const statusBadge = document.getElementById('statusBadge');
            const statusText = document.getElementById('statusText');
            if (statusBadge) {
                statusBadge.textContent = '待机';
                statusBadge.className = 'badge idle';
            }
            if (statusText) statusText.textContent = '就绪';

            const phonemeDisplay = document.getElementById('phonemeDisplay');
            if (phonemeDisplay) phonemeDisplay.textContent = '音素: —';
        };
    }
}
if (btnStop) {
    btnStop.addEventListener('click', () => {
        window.speechSynthesis.cancel();
        stopEdgeTts();
        lipSession++; // ⭐ 作废未触发的口型定时器
        if (lipSyncTimer) clearTimeout(lipSyncTimer);
        if (speakWatchdog) clearTimeout(speakWatchdog);
        applyBlendshape({});

        const phonemeDisplay = document.getElementById('phonemeDisplay');
        if (phonemeDisplay) phonemeDisplay.textContent = '⏹ 已停止';

        const statusBadge = document.getElementById('statusBadge');
        if (statusBadge) {
            statusBadge.textContent = '待机';
            statusBadge.className = 'badge idle';
        }
        console.log('⏹ 已停止');
    });
}

if (btnReset) {
    btnReset.addEventListener('click', () => {
        window.speechSynthesis.cancel();
        stopEdgeTts();
        lipSession++; // ⭐ 作废未触发的口型定时器
        if (lipSyncTimer) clearTimeout(lipSyncTimer);
        if (speakWatchdog) clearTimeout(speakWatchdog);
        applyBlendshape({});

        // ⭐ 重置时把情绪也归零
        if (face) face.clear();
        setEmotion('neutral', 0);

        const phonemeDisplay = document.getElementById('phonemeDisplay');
        if (phonemeDisplay) phonemeDisplay.textContent = '音素: —';

        // ⭐ v1.8：重置同时清空聊天记录
        clearChat();
        saveHist([]); // v2.4：本地存档同步清空，刷新后不会"复活"

        const statusBadge = document.getElementById('statusBadge');
        if (statusBadge) {
            statusBadge.textContent = '待机';
            statusBadge.className = 'badge idle';
        }
        console.log('↺ 重置');
    });
}

// ============================================================
//  ⭐ 情绪控制（手动切换 + 自动识别）
// ============================================================
let currentEmotion = 'neutral';

/** 切换情绪并同步 UI
 *  v3.1.49 deferVisual：只更新韵律/内部状态，不上脸。
 *  用于对话链路——韵律参数要在合成前就位，但脸要等开口那一刻才切换。 */
function setEmotion(name, intensity = 1, deferVisual = false) {
    if (!EMOTIONS[name]) name = 'neutral';
    currentEmotion = name;

    // ⭐ v3.1.45 声情联动：情绪切换时同步韵律乘数（用户滑块基准保持不变）
    emotionProsody = PROSODY_BY_EMOTION[name] || PROSODY_BY_EMOTION.neutral;

    if (!deferVisual) {
        applyEmotionVisual(name, intensity);
    }
    console.log(`🎭 情绪 → ${EMOTIONS[name].label} (强度 ${intensity.toFixed(2)})${deferVisual ? '（视觉延迟到开口）' : ''}`);
    return name;
}

/** v3.1.49 情绪视觉呈现：上脸 + 按钮高亮 + 状态栏（与开口同步调用） */
function applyEmotionVisual(name, intensity) {
    if (face) face.setEmotion(getEmotionShape(name, intensity));

    // 按钮高亮
    document.querySelectorAll('[data-emotion]').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.emotion === name);
    });

    // 状态栏文案
    const display = document.getElementById('emotionDisplay');
    if (display) {
        display.textContent = `情绪: ${EMOTIONS[name].label}`;
        display.className = name === 'neutral' ? 'neutral' : `active ${name}`;
    }
}

// 暴露到控制台，方便调试：setEmotion('happy', 1)
window.setEmotion = setEmotion;
window.EMOTIONS = EMOTIONS;
// ⭐ v3.1.45 调试钩子：声情联动韵律 + FaceController 实例（供无头测试与控制台自检）
window.__effRate = effRate;
window.__effPitch = effPitch;
window.__getEmotion = () => currentEmotion;

// 情绪按钮绑定
document.querySelectorAll('[data-emotion]').forEach((btn) => {
    btn.addEventListener('click', () => {
        const name = btn.dataset.emotion;
        // ⭐ v3.1.27 用户手动选情绪时，取消注视模式触发的「怒 1s 回平静」
        if (typeof gazeAngryTimer !== 'undefined' && gazeAngryTimer) {
            clearTimeout(gazeAngryTimer);
            gazeAngryTimer = null;
        }
        // 连点同一个按钮 = 取消情绪，回到平静
        setEmotion(currentEmotion === name && name !== 'neutral' ? 'neutral' : name, 1);
        stopEmotionDemo(); // 手动切情绪时停掉轮播
    });
});

// ============================================================
//  ⭐ v3.1.19 眼神跟随模式：开启后按住鼠标左键，眼睛跟随鼠标
//  - 点「👁 注视」切换模式（按钮高亮 = 开启）
//  - 模式内：左键按住 → 眼球看向鼠标方向（ARKit eyeLook 键，idle 层写入）
//           松开左键 → 眼睛平滑回正，恢复待机眼神游移
//  - 按住期间禁用 OrbitControls，避免左键拖视角与眼神跟随冲突
// ============================================================
let gazeFollowMode = false;   // 模式开关
let gazePressing = false;     // 当前是否按住左键
let gazeAngryTimer = null;    // ⭐ v3.1.27 切入注视时「怒 1 秒后回平静」的定时器
// ⭐ v3.1.29 长按疲劳机制：按住 10s → 休息 3s（停止跟随+气泡）→ 恢复，循环
let gazeFatigueTimer = null;  // 长按 10s 疲劳计时
let gazeRestTimer = null;     // 休息 3s 计时
let gazeResting = false;      // 是否在休息中（休息时不跟随鼠标）
let gazeLastMouse = null;     // 最近一次鼠标位置（休息结束恢复跟随用）
const GAZE_FATIGUE_MS = 10000;
const GAZE_REST_MS = 3000;

function startGazeFatigue() {
    if (gazeFatigueTimer) clearTimeout(gazeFatigueTimer);
    gazeFatigueTimer = setTimeout(() => {
        gazeFatigueTimer = null;
        gazeResting = true;
        // 停止跟随：眼睛回正、头部回正
        if (face) for (const k of GAZE_KEYS_ALL) face.layerTarget.idle[k] = 0;
        gazeHeadPitchTarget = 0;
        // ⭐ v3.1.31 气泡弹出同时表情变怒
        setEmotion('angry', 1);
        // 气泡提示（复用互动气泡样式），3s 后自动隐藏
        if (interaction && interaction.bubble) interaction.bubble('我累了，先休息一下', GAZE_REST_MS);
        else console.log('💬 我累了，先休息一下');
        gazeRestTimer = setTimeout(() => {
            gazeRestTimer = null;
            gazeResting = false;
            // ⭐ v3.1.31 气泡消失，表情恢复平静
            setEmotion('neutral', 1);
            // 若仍按着左键 → 恢复跟随，并开始新一轮 10s 计时（循环）
            if (gazePressing && gazeLastMouse) applyGazeFollow(gazeLastMouse.clientX, gazeLastMouse.clientY);
            if (gazePressing) startGazeFatigue();
        }, GAZE_REST_MS);
    }, GAZE_FATIGUE_MS);
}

function cancelGazeFatigue() {
    if (gazeFatigueTimer) { clearTimeout(gazeFatigueTimer); gazeFatigueTimer = null; }
    if (gazeRestTimer) { clearTimeout(gazeRestTimer); gazeRestTimer = null; }
    // ⭐ v3.1.31 若松开时正在休息（怒容气泡中），表情恢复平静
    if (gazeResting) setEmotion('neutral', 1);
    gazeResting = false;
}
const GAZE_LOOK_MAX = 0.85;   // eyeLook 最大权重（v3.1.20 用户要求加大转动幅度）
const GAZE_HEAD_PITCH_MAX = 0.05; // v3.1.28 头部俯仰配合最大角度（弧度，约 2.9°，用户要求再调小）
let gazeHeadPitchTarget = 0;  // 头部俯仰目标（注视模式驱动）
let gazeHeadPitchCur = 0;     // 头部俯仰当前值（每帧向目标平滑）
// 注：本模型无颈骨/头骨（Faceit 纯面部绑定），头颈躯干是一整块蒙皮，
//     无法只转头不动脖子，俯仰只能整体微倾（v3.1.24 实验后回退）
const GAZE_KEYS_ALL = [
    'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft', 'eyeLookDownLeft',
    'eyeLookInRight', 'eyeLookOutRight', 'eyeLookUpRight', 'eyeLookDownRight',
];

function applyGazeFollow(clientX, clientY) {
    if (!face || !camera || !renderer) return;
    // 锚点 = 相机注视点（面部中心）投影到屏幕
    const rect = renderer.domElement.getBoundingClientRect();
    const anchor = controls.target.clone().project(camera);
    const ax = (anchor.x * 0.5 + 0.5) * rect.width + rect.left;
    const ay = (-anchor.y * 0.5 + 0.5) * rect.height + rect.top;
    // 鼠标相对锚点的偏移，按半屏尺寸归一化并限幅
    let dx = (clientX - ax) / (rect.width * 0.32);   // 0.32：离中心 1/3 屏即到最大幅度
    let dy = (clientY - ay) / (rect.height * 0.32);
    dx = Math.max(-1, Math.min(1, dx));
    dy = Math.max(-1, Math.min(1, dy));
    // 屏幕方向 → ARKit eyeLook 键（模型面向观察者：屏幕右 = 模型左 = 左眼 Out / 右眼 In）
    const w = GAZE_LOOK_MAX;
    const shape = {};
    if (dx >= 0) { shape.eyeLookOutLeft = w * dx; shape.eyeLookInRight = w * dx; }
    else { shape.eyeLookInLeft = w * -dx; shape.eyeLookOutRight = w * -dx; }
    if (dy <= 0) { shape.eyeLookUpLeft = w * -dy; shape.eyeLookUpRight = w * -dy; }
    else { shape.eyeLookDownLeft = w * dy; shape.eyeLookDownRight = w * dy; }
    for (const [k, v] of Object.entries(shape)) face.layerTarget.idle[k] = v;
    // ⭐ v3.1.21 眼睛上下看时，头部俯仰跟着配合（上看 = 微仰头，下看 = 微点头）
    gazeHeadPitchTarget = dy * GAZE_HEAD_PITCH_MAX;
}

function releaseGazeFollow() {
    gazePressing = false;
    gazeHeadPitchTarget = 0;   // 头部回正（animate 里平滑过渡）
    controls.enabled = true;
    if (!face) return;
    for (const k of GAZE_KEYS_ALL) face.layerTarget.idle[k] = 0;
    face.gaze.enabled = true; // 恢复待机眼神游移
}

// ⭐ v3.1.27 切入注视模式时，把相机平滑过渡回初始状态（不再瞬跳）
function resetCameraToInitial() {
    // 若自动环绕开着，先关掉（按钮状态一并复位）
    if (orbitOn) {
        orbitOn = false;
        orbitBase = null;
        const ob = document.getElementById('btnOrbit');
        if (ob) ob.classList.remove('active');
    }
    viewIndex = 0;      // 视角预设回到「半身」
    camGoalR = null;    // 推拉交由补间接管，避免两股力量叠加
    orbitBase = null;
    camTween = {
        t0: performance.now(),
        dur: 900,
        fromPos: camera.position.clone(),
        toPos: new THREE.Vector3(0, 0.3, 1.2),
        fromTgt: controls.target.clone(),
        toTgt: new THREE.Vector3(0, 0.3, 0),
    };
    setViewLabel('视角：半身');
}

const btnGaze = document.getElementById('btnGaze');
if (btnGaze) {
    btnGaze.addEventListener('click', () => {
        gazeFollowMode = !gazeFollowMode;
        window.gazeFollowMode = gazeFollowMode; // ⭐ v3.1.32 供 interaction.js 判断（指引气泡不弹）
        btnGaze.classList.toggle('active', gazeFollowMode);
        btnGaze.textContent = gazeFollowMode ? '👁 注视中' : '👁 注视';
        // ⭐ v3.1.28 注视模式下禁用朗读按钮（恢复模式时解禁）
        const btnSpeakEl = document.getElementById('btnSpeak');
        if (btnSpeakEl) {
            btnSpeakEl.disabled = gazeFollowMode;
            btnSpeakEl.title = gazeFollowMode ? '注视模式下不能朗读，请先关闭注视模式' : '朗读输入框中的文本';
        }
        if (gazeFollowMode) {
            // ⭐ v3.1.27 切入注视：立即停止说话（口型目标清零 → 嘴平滑闭拢）
            window.speechSynthesis.cancel();
            stopEdgeTts();
            lipSession++; // 作废未触发的口型定时器
            if (lipSyncTimer) clearTimeout(lipSyncTimer);
            if (speakWatchdog) clearTimeout(speakWatchdog);
            applyBlendshape({});
            const phonemeDisplay = document.getElementById('phonemeDisplay');
            if (phonemeDisplay) phonemeDisplay.textContent = '⏹ 已停止';
            const statusBadge = document.getElementById('statusBadge');
            if (statusBadge) { statusBadge.textContent = '待机'; statusBadge.className = 'badge idle'; }
            // ⭐ v3.1.32 表情默认平静（不再「怒 1 秒回平静」，怒只留给疲劳气泡）
            if (typeof gazeAngryTimer !== 'undefined' && gazeAngryTimer) {
                clearTimeout(gazeAngryTimer);
                gazeAngryTimer = null;
            }
            setEmotion('neutral', 1);
            // 相机平滑归位（900ms 补间）
            resetCameraToInitial();
        }
        cancelGazeFatigue();               // ⭐ v3.1.29 关模式取消疲劳机制
        if (!gazeFollowMode && gazePressing) releaseGazeFollow();
        if (!gazeFollowMode) {
            // 关模式时若眼睛还停在某个注视位，一并归零
            if (face) for (const k of GAZE_KEYS_ALL) face.layerTarget.idle[k] = 0;
            const bs = document.getElementById('btnSpeak');
            if (bs) { bs.disabled = false; bs.title = '朗读输入框中的文本'; }
        }
    });

    const dom = renderer.domElement;
    dom.addEventListener('mousedown', (e) => {
        if (!gazeFollowMode || e.button !== 0 || !face) return;
        gazePressing = true;
        gazeLastMouse = { clientX: e.clientX, clientY: e.clientY };
        controls.enabled = false;          // 按住期间不让左键拖动视角
        face.gaze.enabled = false;         // 关掉待机游移，避免每帧清掉注视键
        applyGazeFollow(e.clientX, e.clientY);
        startGazeFatigue();                // ⭐ v3.1.29 开始 10s 疲劳计时
    });
    window.addEventListener('mousemove', (e) => {
        if (!gazeFollowMode || !gazePressing) return;
        gazeLastMouse = { clientX: e.clientX, clientY: e.clientY };
        if (gazeResting) return;           // ⭐ v3.1.29 休息中眼睛不动
        applyGazeFollow(e.clientX, e.clientY);
    });
    window.addEventListener('mouseup', (e) => {
        if (!gazeFollowMode || e.button !== 0) return;
        cancelGazeFatigue();               // ⭐ v3.1.29 松开即取消疲劳/休息
        if (gazePressing) releaseGazeFollow();
    });
}

// 键盘快捷键：1~4 切换情绪（平静/喜/怒/哀）
window.addEventListener('keydown', (e) => {
    const idx = ['1', '2', '3', '4', '5'].indexOf(e.key);
    if (idx >= 0 && EMOTION_ORDER[idx] && document.activeElement.tagName !== 'TEXTAREA') {
        setEmotion(EMOTION_ORDER[idx], 1);
        stopEmotionDemo();
    }
});

// ⭐ v2.6 表情轮播演示：自动依次展示 平静→喜→怒→哀，方便观察校准后的表情效果
let demoTimer = null;
const DEMO_SEQ = ['neutral', 'happy', 'angry', 'sad'];
function stopEmotionDemo() {
    if (demoTimer) {
        clearInterval(demoTimer);
        demoTimer = null;
    }
    const b = document.getElementById('btnDemo');
    if (b) b.textContent = '▶ 轮播';
}
function startEmotionDemo() {
    let i = 0;
    setEmotion(DEMO_SEQ[0], 1); // 先从平静开始
    demoTimer = setInterval(() => {
        i = (i + 1) % DEMO_SEQ.length;
        setEmotion(DEMO_SEQ[i], 1);
    }, 4000);
    const b = document.getElementById('btnDemo');
    if (b) b.textContent = '⏸ 停止';
}
const demoBtn = document.getElementById('btnDemo');
if (demoBtn) {
    demoBtn.addEventListener('click', () => {
        if (demoTimer) stopEmotionDemo();
        else startEmotionDemo();
    });
}

// ============================================================
//  ⭐ 对话（后端 /api/chat → 回复 → 情绪 → 朗读）
// ============================================================
const chatLog = document.getElementById('chatLog');
const btnChat = document.getElementById('btnChat');
let chatBusy = false;
let mockHintShown = false;

/** 有消息后隐藏空态欢迎卡片 */
function markChatNonEmpty() {
    if (!chatLog) return;
    chatLog.classList.add('has-msg');
}

function nowTime() {
    const t = new Date();
    return `${String(t.getHours()).padStart(2, '0')}:${String(t.getMinutes()).padStart(2, '0')}`;
}

// ============================================================
//  ⭐ v2.4 对话历史本地存档（导出 / 刷新恢复 / 清空）
// ============================================================
const HIST_KEY = 'dh_history_v1';
const HIST_MAX = 200;

function loadHist() {
    try {
        const arr = JSON.parse(localStorage.getItem(HIST_KEY) || '[]');
        return Array.isArray(arr) ? arr : [];
    } catch (e) {
        return [];
    }
}

function saveHist(list) {
    try {
        localStorage.setItem(HIST_KEY, JSON.stringify(list.slice(-HIST_MAX)));
    } catch (e) {
        /* 隐私模式 / 超配额时忽略 */
    }
}

function pushHist(role, text, time) {
    const t = (text || '').trim();
    if (!t) return;
    const list = loadHist();
    list.push({ role, text: t, time: time || nowTime() });
    saveHist(list);
}

/**
 * 追加一条消息。opts:
 *   timestamp=false 不带时间戳
 *   返回 { row, bubble } 便于后续改造（打字机 / 移除）
 */
function appendMessage(role, text, opts = {}) {
    if (!chatLog) return null;
    markChatNonEmpty();
    chatLog.classList.add('show');

    const row = document.createElement('div');
    row.className = `msg ${role}`;

    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    // ⭐ v2.5 机器人回复支持 Markdown（用户消息保持纯文本，避免自己发的星号被吃掉）
    if (role === 'bot' && text && looksLikeMarkdown(text)) {
        bubble.classList.add('md');
        bubble.dataset.raw = text;
        bubble.innerHTML = renderMarkdown(text);
    } else {
        bubble.textContent = text;
    }

    row.appendChild(bubble);

    // ⭐ v2.3 机器人消息悬浮操作：复制 / 重新朗读
    if (role === 'bot') {
        const actions = document.createElement('span');
        actions.className = 'msg-actions';

        const btnCopy = document.createElement('button');
        btnCopy.textContent = '复制';
        btnCopy.addEventListener('click', (e) => {
            e.stopPropagation();
            const t = (bubble.dataset.raw || bubble.textContent).trim();
            if (t && navigator.clipboard) {
                navigator.clipboard.writeText(t).catch(() => {});
                btnCopy.textContent = '已复制 ✓';
                setTimeout(() => (btnCopy.textContent = '复制'), 1200);
            }
        });

        const btnReplay = document.createElement('button');
        btnReplay.textContent = '重读';
        btnReplay.addEventListener('click', (e) => {
            e.stopPropagation();
            const t = (bubble.dataset.raw || bubble.textContent).trim();
            if (t) speakText(t);
        });

        actions.appendChild(btnCopy);
        actions.appendChild(btnReplay);
        row.appendChild(actions);
    }

    if (opts.timestamp !== false) {
        const meta = document.createElement('span');
        meta.className = 'meta';
        meta.textContent = opts.time || nowTime();
        row.appendChild(meta);
    }

    // ⭐ v2.4 写入本地历史（打字机回复在 replace 完成时单独记账，避免空消息）
    if (!opts.noHist && text) pushHist(role, text, opts.time);

    chatLog.appendChild(row);
    chatLog.scrollTop = chatLog.scrollHeight;
    return { row, bubble };
}

/** "思考中"占位气泡（三点跳动），回复到达后移除或替换为打字机 */
function appendThinking() {
    const { row, bubble } = appendMessage('bot', '', { timestamp: false });
    bubble.innerHTML = '<span class="dots"><i></i><i></i><i></i></span>';
    return {
        remove() { row.remove(); },
        replace(text) {
            // ⭐ v2.4 立刻记账（不等打字机结束，导出才完整）
            const stamp = nowTime();
            pushHist('bot', text, stamp);

            const isMd = looksLikeMarkdown(text);
            if (isMd) bubble.dataset.raw = text;

            // 打字机：长回复自动加速；用 Array.from 防 emoji 破碎
            bubble.textContent = '';
            const chars = Array.from(text);
            const step = chars.length > 160 ? 10 : chars.length > 80 ? 16 : 26;
            let i = 0;
            (function tick() {
                if (i >= chars.length) {
                    // ⭐ v2.5 打完再上样式，避免逐字时满屏星号乱跳
                    if (isMd) {
                        bubble.classList.add('md');
                        bubble.innerHTML = renderMarkdown(text);
                    }
                    const meta = document.createElement('span');
                    meta.className = 'meta';
                    meta.textContent = stamp;
                    row.appendChild(meta);
                    chatLog.scrollTop = chatLog.scrollHeight;
                    return;
                }
                bubble.textContent += chars[i++];
                chatLog.scrollTop = chatLog.scrollHeight;
                setTimeout(tick, step);
            })();
        }
    };
}

function appendSystemLine(text) {
    if (!chatLog) return;
    chatLog.classList.add('show');
    const p = document.createElement('div');
    p.className = 'sys-line';
    p.textContent = text;
    chatLog.appendChild(p);
    chatLog.scrollTop = chatLog.scrollHeight;
}

async function sendChat(input) {
    const text = (input || '').trim();
    if (!text || chatBusy) return;

    chatBusy = true;
    if (btnChat) {
        btnChat.disabled = true;
        btnChat.textContent = '思考中…';
    }
    appendMessage('user', text);

    // 清空输入框并同步字数
    if (textInput) {
        textInput.value = '';
        autoGrowTextarea();
        textInput.dispatchEvent(new Event('input'));
    }

    const thinking = appendThinking();

    try {
        const data = await chatWithBot(text);
        const reply = (data.reply || '').trim();

        console.log(`💬 对话完成 source=${data.source} 耗时=${data.elapsed_ms}ms`);

        // ⭐ v3.1.49 三线同步：先预合成语音，就绪后「文字上屏 + 情绪上脸 + 开口」同时开始。
        // 不 await——说话期间按钮即可恢复，与旧版一致。
        if (!reply) {
            thinking.replace('');   // 空回复也要收掉"思考中"气泡
        } else {
            speakSynced(reply, () => {
            // ⭐ "思考中"气泡原地变成打字机，逐字浮现，与朗读并行
            thinking.replace(reply);

            if (data.source === 'mock' && !mockHintShown) {
                mockHintShown = true;
                appendSystemLine('当前为本地模拟回复（mode=mock），在 Tomcat 的 conf\\coze.properties 填上 bot_id 与令牌即可切换为真模型。');
            }

            // 后端调用真模型失败时，把真实原因显示出来，方便排查
            if (data.source === 'error') {
                appendSystemLine('后端报错：' + (data.error || '未知错误'));
            }
            }).catch((e) => console.warn('同步播放链路异常:', e));
        }
    } catch (err) {
        console.error('对话失败:', err);
        thinking.remove();
        appendMessage('bot', `（连接后端失败：${err.message}）`);
    } finally {
        chatBusy = false;
        if (btnChat) {
            btnChat.disabled = false;
            btnChat.textContent = '对话';
        }
    }
}

if (btnChat) {
    btnChat.addEventListener('click', () => sendChat(textInput ? textInput.value : ''));
}

// 输入框里按 Enter 直接发送（Shift+Enter 换行）
if (textInput) {
    textInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendChat(textInput.value);
        }
    });
}

// ⭐ 快捷提问 chips：点击直接发送
document.querySelectorAll('#chatEmpty .chip').forEach((chip) => {
    chip.addEventListener('click', () => sendChat(chip.textContent.trim()));
});

/** 清空聊天记录（恢复空态欢迎卡片） */
function clearChat() {
    if (!chatLog) return;
    chatLog.querySelectorAll('.msg, .sys-line').forEach((n) => n.remove());
    chatLog.classList.remove('has-msg');
    chatLog.scrollTop = 0;
}

// ============================================================
//  ⭐ v2.5 镜头控制：视角预设（推拉）+ 自动环绕摇镜
// ============================================================
const VIEWS = [
    { name: '半身', r: 1.2 },
    { name: '特写', r: 0.66 },
    { name: '远景', r: 1.9 },
];
let viewIndex = 0;
let camGoalR = null;       // 推拉目标距离（null = 不动）
let orbitOn = false;       // 自动环绕开关
let orbitBase = null;      // 环绕基准（球坐标）
let camTween = null;       // ⭐ v3.1.27 相机复位补间（平滑过渡）

function setViewLabel(text) {
    const statusText = document.getElementById('statusText');
    if (!statusText || window.speechSynthesis.speaking) return;
    statusText.textContent = text;
    setTimeout(() => {
        if (!window.speechSynthesis.speaking && !asrListening) statusText.textContent = '就绪';
    }, 1600);
}

const btnView = document.getElementById('btnView');
if (btnView) {
    btnView.addEventListener('click', () => {
        viewIndex = (viewIndex + 1) % VIEWS.length;
        const v = VIEWS[viewIndex];
        camGoalR = v.r;
        if (orbitOn && orbitBase) orbitBase.r = v.r;
        setViewLabel(`视角：${v.name}`);
        console.log('🎯 视角 →', v.name, `(r=${v.r})`);
    });
}

const btnOrbit = document.getElementById('btnOrbit');
if (btnOrbit) {
    btnOrbit.addEventListener('click', () => {
        orbitOn = !orbitOn;
        btnOrbit.classList.toggle('active', orbitOn);
        // 环绕时接管相机，暂停手动旋转，避免两股力量打架
        controls.enabled = !orbitOn;

        if (orbitOn) {
            const dir = camera.position.clone().sub(controls.target);
            const sph = new THREE.Spherical().setFromVector3(dir);
            orbitBase = { r: sph.radius, phi: sph.phi, theta: sph.theta };
        }
        setViewLabel(orbitOn ? '自动环绕：开' : '自动环绕：关');
        console.log(orbitOn ? '🔄 自动环绕开' : '🔄 自动环绕关');
    });
}

// ============================================================
//  动画循环
// ============================================================
const clock = new THREE.Clock();

function animate() {
    requestAnimationFrame(animate);

    // ⭐ 每帧推进分层控制器（情绪平滑 + 口型平滑 + 眨眼 + 眼球扫视），再统一写入网格
    const dt = clock.getDelta();
    if (face) face.update(dt);

    // ⭐ v3.1 点击互动：先推进头姿偏移，再与待机摆动叠加（避免两处都写 rotation 互相覆盖）
    if (interaction) interaction.update(dt);

    // ⭐ v2.3 待机微动作：模型整体缓慢摆动（Faceit 面部绑定无颈部骨骼，
    //    用根节点多频率正弦叠加模拟“人在自然晃头”，幅度很小避免诡异）
    //    ⭐ 调试开关：window.freezeSway = true 时冻结（用于截图级像素对比）
    // ⭐ v3.1.21 注视模式头部俯仰平滑（每帧向目标缓动）
    gazeHeadPitchCur += (gazeHeadPitchTarget - gazeHeadPitchCur) * Math.min(1, dt * 6);
    if (model && !window.freezeSway) {
        const t = clock.elapsedTime;
        const ho = interaction ? interaction.headOffset : null;
        model.rotation.y = Math.sin(t * 0.31) * 0.035 + Math.sin(t * 0.11) * 0.02 + (ho ? ho.yaw : 0);
        model.rotation.x = Math.sin(t * 0.23) * 0.012 + (ho ? ho.pitch : 0) + gazeHeadPitchCur;
        model.rotation.z = Math.sin(t * 0.17) * 0.008 + (ho ? ho.roll : 0);
    }

    controls.update();

    // ⭐ v3.1.27 相机复位补间：900ms easeInOutCubic 平滑归位
    if (camTween) {
        const p = Math.min(1, (performance.now() - camTween.t0) / camTween.dur);
        const e = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
        camera.position.lerpVectors(camTween.fromPos, camTween.toPos, e);
        controls.target.lerpVectors(camTween.fromTgt, camTween.toTgt, e);
        controls.update();
        if (p >= 1) camTween = null;
    }
    // ⭐ v2.5 镜头推拉：朝目标距离缓动（用户滚轮操作时目标自动让位）
    else if (camGoalR !== null) {
        const dir = camera.position.clone().sub(controls.target);
        const curR = dir.length() || 0.001;
        const nextR = curR + (camGoalR - curR) * Math.min(1, dt * 5.5);
        camera.position.copy(controls.target).add(dir.multiplyScalar(nextR / curR));
        if (Math.abs(nextR - camGoalR) < 0.005) camGoalR = null;
    }

    // ⭐ v2.5 自动环绕：左右各摆约 22°，只摇不转圈（人物是半身像，转到背面会穿帮）
    if (orbitOn && orbitBase) {
        const t = clock.elapsedTime;
        const sph = new THREE.Spherical(
            orbitBase.r,
            orbitBase.phi,
            orbitBase.theta + Math.sin(t * 0.5) * 0.38
        );
        camera.position.setFromSpherical(sph).add(controls.target);
        camera.lookAt(controls.target);
    }

    renderer.render(scene, camera);
}
animate();

// ⭐ 左右布局：画布尺寸跟随左侧容器（不是整个窗口）
function resizeStage() {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
}

window.addEventListener('resize', resizeStage);
if (window.ResizeObserver) {
    new ResizeObserver(resizeStage).observe(container);
}
resizeStage();

// ============================================================
//  ⭐ v1.8 完成度增强
// ============================================================

// ---------- 输入框自动增高 ----------
function autoGrowTextarea() {
    if (!textInput) return;
    textInput.style.height = 'auto';
    textInput.style.height = Math.min(textInput.scrollHeight, 96) + 'px';
}
if (textInput) {
    textInput.addEventListener('input', autoGrowTextarea);
    autoGrowTextarea();
}

// ---------- 静音按钮 ----------
const btnMute = document.getElementById('btnMute');
function syncMuteIcon() {
    if (btnMute) btnMute.textContent = prefs.muted ? '🔇' : '🔊';
}
if (btnMute) {
    btnMute.classList.toggle('muted', prefs.muted);
    syncMuteIcon();
    btnMute.addEventListener('click', () => {
        prefs.muted = !prefs.muted;
        savePrefs();
        syncMuteIcon();
        btnMute.classList.toggle('muted', prefs.muted);
        if (prefs.muted) { window.speechSynthesis.cancel(); stopEdgeTts(); }
        console.log(prefs.muted ? '🔇 已静音（口型照常）' : '🔊 已取消静音');
    });
}

// ---------- 朗读设置浮层 ----------
const btnSettings = document.getElementById('btnSettings');
const voiceSettings = document.getElementById('voiceSettings');
const voiceSelect = document.getElementById('voiceSelect');
const rateSlider = document.getElementById('rateSlider');
const pitchSlider = document.getElementById('pitchSlider');
const rateVal = document.getElementById('rateVal');
const pitchVal = document.getElementById('pitchVal');

if (btnSettings && voiceSettings) {
    btnSettings.addEventListener('click', (e) => {
        e.stopPropagation();
        voiceSettings.classList.toggle('hidden');
    });
    document.addEventListener('click', (e) => {
        if (!voiceSettings.classList.contains('hidden')
            && !voiceSettings.contains(e.target)
            && e.target !== btnSettings) {
            voiceSettings.classList.add('hidden');
        }
    });
}

// 音色列表（浏览器异步加载，onvoiceschanged 时刷新）
function refreshVoices() {
    if (!voiceSelect) return;
    const voices = window.speechSynthesis.getVoices().filter(v => v.lang.includes('zh'));
    voiceSelect.innerHTML = '';
    if (voices.length === 0) {
        voiceSelect.innerHTML = '<option>（无可用中文音色）</option>';
        return;
    }
    voices.forEach((v) => {
        const opt = document.createElement('option');
        opt.value = v.voiceURI;
        opt.textContent = `${v.name} (${v.lang})`;
        voiceSelect.appendChild(opt);
    });
    // 恢复上次选择的音色
    if (prefs.voiceURI && voices.some(v => v.voiceURI === prefs.voiceURI)) {
        voiceSelect.value = prefs.voiceURI;
    }
}
if (voiceSelect) {
    refreshVoices();
    window.speechSynthesis.onvoiceschanged = refreshVoices;
    voiceSelect.addEventListener('change', () => {
        prefs.voiceURI = voiceSelect.value;
        savePrefs();
    });
}
if (rateSlider && rateVal) {
    rateSlider.value = prefs.rate;
    rateVal.textContent = prefs.rate.toFixed(2).replace(/0$/, '') + '×';
    rateSlider.addEventListener('input', () => {
        prefs.rate = parseFloat(rateSlider.value);
        rateVal.textContent = prefs.rate.toFixed(2).replace(/0$/, '') + '×';
        savePrefs();
    });
}
if (pitchSlider && pitchVal) {
    pitchSlider.value = prefs.pitch;
    pitchVal.textContent = prefs.pitch.toFixed(2).replace(/0$/, '');
    pitchSlider.addEventListener('input', () => {
        prefs.pitch = parseFloat(pitchSlider.value);
        pitchVal.textContent = prefs.pitch.toFixed(2).replace(/0$/, '');
        savePrefs();
    });
}

// 自动识别开关状态持久化
const autoEmotion = document.getElementById('autoEmotion');
if (autoEmotion) {
    autoEmotion.checked = prefs.autoEmotion !== false;
    autoEmotion.addEventListener('change', () => {
        prefs.autoEmotion = autoEmotion.checked;
        savePrefs();
    });
}

// ---------- ⭐ 口型同步调参（v2.1） ----------
const lipControls = [
    { slider: 'durSlider',   val: 'durVal',   key: 'lipDur',     fmt: v => Math.round(v) + 'ms' },
    { slider: 'commaSlider', val: 'commaVal', key: 'commaPause', fmt: v => Math.round(v) + 'ms' },
    { slider: 'stopSlider',  val: 'stopVal',  key: 'stopPause',  fmt: v => Math.round(v) + 'ms' },
    { slider: 'ampSlider',   val: 'ampVal',   key: 'lipAmp',     fmt: v => v.toFixed(2).replace(/0$/, '') + '×' },
];
lipControls.forEach(({ slider, val, key, fmt }) => {
    const s = document.getElementById(slider);
    const v = document.getElementById(val);
    if (!s || !v) return;
    s.value = prefs[key];
    v.textContent = fmt(prefs[key]);
    s.addEventListener('input', () => {
        prefs[key] = parseFloat(s.value);
        v.textContent = fmt(prefs[key]);
        savePrefs();
    });
});

// 试听按钮：用固定例句立刻验证当前参数
const btnLipTest = document.getElementById('btnLipTest');
if (btnLipTest) {
    btnLipTest.addEventListener('click', () => {
        speakText('你好，今天天气真不错。我们一起出去走走吧！');
    });
}

// ---------- 舞台工具：截图 / 全屏 ----------
const btnShot = document.getElementById('btnShot');
if (btnShot) {
    btnShot.addEventListener('click', () => {
        // 先补一帧再导出，避免 toDataURL 拿到空白（未开 preserveDrawingBuffer）
        renderer.render(scene, camera);
        const url = renderer.domElement.toDataURL('image/png');
        const a = document.createElement('a');
        a.href = url;
        a.download = `数字人小灵-${new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-')}.png`;
        a.click();
        console.log('📷 已保存截图');
    });
}

const btnFull = document.getElementById('btnFull');
if (btnFull) {
    btnFull.addEventListener('click', () => {
        if (document.fullscreenElement) {
            document.exitFullscreen();
        } else {
            document.documentElement.requestFullscreen().catch(() => {});
        }
    });
}

// ---------- 使用指南 ----------
const guideMask = document.getElementById('guideMask');
const btnGuide = document.getElementById('btnGuide');
const GUIDE_KEY = 'dh_guide_seen';

function openGuide() {
    if (!guideMask) return;
    guideMask.classList.remove('hidden');
    if (btnGuide) btnGuide.classList.remove('glow');
}
function closeGuide() {
    if (!guideMask) return;
    guideMask.classList.add('hidden');
    try { localStorage.setItem(GUIDE_KEY, '1'); } catch (e) { /* 忽略 */ }
}

if (btnGuide && guideMask) {
    btnGuide.addEventListener('click', openGuide);
    document.getElementById('guideClose')?.addEventListener('click', closeGuide);
    document.getElementById('guideOk')?.addEventListener('click', closeGuide);
    // 点遮罩空白处关闭（点卡片内不关）
    guideMask.addEventListener('click', (e) => {
        if (e.target === guideMask) closeGuide();
    });
    // Esc 关闭
    window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !guideMask.classList.contains('hidden')) closeGuide();
    });

    // 首次访问自动弹出，? 按钮呼吸提示
    let seen = false;
    try { seen = !!localStorage.getItem(GUIDE_KEY); } catch (e) { /* 忽略 */ }
    if (!seen) {
        btnGuide.classList.add('glow');
        // 等一小会儿再弹，避免遮住刚出现的加载画面
        setTimeout(openGuide, 2500);
    }
}

// ============================================================
//  ⭐ v2.2 语音输入（ASR）：Web Speech API
// ============================================================
const btnMic = document.getElementById('btnMic');
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

let asr = null;          // recognition 实例
let asrListening = false;
let asrCancelled = false; // 点击取消时不发送
let asrBase = '';         // 开始识别时输入框已有的文字
let asrWatchdog = null;   // 保底：识别卡死时自动结束

function setMicState(on) {
    asrListening = on;
    if (btnMic) btnMic.classList.toggle('listening', on);
    const statusText = document.getElementById('statusText');
    const statusBadge = document.getElementById('statusBadge');
    if (on) {
        if (statusText) statusText.textContent = '聆听中…';
        if (statusBadge) {
            statusBadge.textContent = '录音';
            statusBadge.className = 'badge active';
        }
    } else if (!window.speechSynthesis.speaking) {
        if (statusText) statusText.textContent = '就绪';
        if (statusBadge) {
            statusBadge.textContent = '待机';
            statusBadge.className = 'badge idle';
        }
    }
}

function stopMic(cancel) {
    asrCancelled = !!cancel;
    if (asrWatchdog) { clearTimeout(asrWatchdog); asrWatchdog = null; }
    if (asr) {
        try { asr.abort(); } catch (e) { /* 忽略 */ }
    }
    setMicState(false);
}

if (btnMic) {
    if (!SR) {
        // 浏览器不支持：隐藏按钮，避免用户困惑
        btnMic.style.display = 'none';
        console.log('⚠️ 当前浏览器不支持语音识别（需 Edge / Chrome）');
    } else {
        btnMic.addEventListener('click', () => {
            if (asrListening) {
                // 再点一次 = 取消，不发送
                stopMic(true);
                appendSystemLine('已取消语音输入。');
                return;
            }
            if (chatBusy) {
                appendSystemLine('上一条还在回复中，稍等一下再说话。');
                return;
            }

            asr = new SR();
            asr.lang = 'zh-CN';
            asr.interimResults = true;   // 边说边出字
            asr.maxAlternatives = 1;
            asr.continuous = false;      // 停顿后自动结束

            asrCancelled = false;
            asrBase = textInput ? textInput.value : '';

            asr.onstart = () => {
                console.log('🎤 开始聆听…');
                setMicState(true);
            };

            asr.onresult = (event) => {
                if (!textInput) return;
                let finalText = '';
                let interim = '';
                for (let i = event.resultIndex; i < event.results.length; i++) {
                    const r = event.results[i];
                    if (r.isFinal) finalText += r[0].transcript;
                    else interim += r[0].transcript;
                }
                // 识别中的文字实时填入输入框（保留开始前已有的内容）
                textInput.value = (asrBase + finalText + interim).trimStart();
                textInput.dispatchEvent(new Event('input'));
            };

            asr.onerror = (event) => {
                const err = event.error;
                console.warn('🎤 识别错误:', err);
                if (err === 'not-allowed' || err === 'service-not-allowed') {
                    appendSystemLine('麦克风权限被拒绝。请点地址栏左侧的锁/麦克风图标，允许麦克风后重试。');
                } else if (err === 'no-speech') {
                    appendSystemLine('没听到声音，再点一次 🎤 试试（说话后稍停一拍就会发送）。');
                } else if (err === 'network') {
                    appendSystemLine('语音识别服务连不上（需要联网），请检查网络后重试。');
                } else if (err !== 'aborted') {
                    appendSystemLine('语音识别出错：' + err);
                }
            };

            asr.onend = () => {
                if (asrWatchdog) { clearTimeout(asrWatchdog); asrWatchdog = null; }
                setMicState(false);
                if (asrCancelled) return; // 手动取消：不发送

                const text = textInput ? textInput.value.trim() : '';
                const said = text.slice(asrBase.length).trim();
                if (said) {
                    console.log('🎤 识别结果:', said);
                    // 稍等一拍再发送，视觉上更从容
                    setTimeout(() => sendChat(said), 200);
                }
                // 无结果时 onerror 已给出提示，这里不再重复
            };

            try {
                asr.start();
                // 保底看门狗：60 秒没结束就自动收尾，防止识别器卡住
                if (asrWatchdog) clearTimeout(asrWatchdog);
                asrWatchdog = setTimeout(() => {
                    if (asrListening) {
                        console.log('🎤 语音识别超时，自动结束');
                        stopMic(false);
                    }
                }, 60000);
            } catch (e) {
                appendSystemLine('麦克风启动失败：' + e.message);
            }
        });
    }
}
// ============================================================
//  ⭐ v2.4 对话历史：导出 / 清空 / 刷新恢复
// ============================================================

/** 导出为 Markdown 文件 */
function exportChatHistory() {
    const list = loadHist();
    if (!list.length) {
        appendSystemLine('还没有对话记录可以导出，先聊两句吧。');
        return;
    }

    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const stamp = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;

    const lines = [
        '# 与小灵的对话记录',
        '',
        `- 导出时间：${stamp}`,
        `- 消息条数：${list.length}`,
        '',
        '---',
        '',
    ];
    for (const m of list) {
        const who = m.role === 'user' ? '我' : '小灵';
        lines.push(`**${who}** ${m.time ? '· ' + m.time : ''}`);
        lines.push('');
        lines.push(m.text);
        lines.push('');
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `小灵对话-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);

    console.log(`📥 已导出 ${list.length} 条对话`);
}

const btnExport = document.getElementById('btnExport');
if (btnExport) {
    btnExport.addEventListener('click', exportChatHistory);
}

// ---------- 清空对话（两次点击确认） ----------
const btnClearChat = document.getElementById('btnClearChat');
let clearArmed = false;
let clearTimer = null;

function disarmClear() {
    clearArmed = false;
    if (btnClearChat) btnClearChat.classList.remove('armed');
    if (clearTimer) { clearTimeout(clearTimer); clearTimer = null; }
}

if (btnClearChat) {
    btnClearChat.addEventListener('click', async () => {
        if (!clearArmed) {
            clearArmed = true;
            btnClearChat.classList.add('armed');
            appendSystemLine('再点一次 🗑 确认清空：聊天记录和她的记忆都会清掉，不可恢复。');
            clearTimer = setTimeout(disarmClear, 4000);
            return;
        }
        disarmClear();

        // 前端记录 + 本地存档
        clearChat();
        saveHist([]);

        // 服务端记忆（失败不阻塞前端清理，但要告知）
        let serverOk = true;
        try {
            const r = await resetChatMemory();
            console.log('🧹 服务端记忆已清空:', JSON.stringify(r));
        } catch (e) {
            serverOk = false;
            console.warn('服务端记忆清理失败:', e.message);
        }
        appendSystemLine(serverOk
            ? '对话记录已清空，她也忘记刚才聊过的内容了。'
            : '本地记录已清空，但服务端记忆清理失败（刷新后她可能还记得旧内容）。');
    });
}

// ---------- 刷新后恢复历史 ----------
(function restoreHistory() {
    const list = loadHist();
    if (!list.length || !chatLog) return;
    for (const m of list) {
        appendMessage(m.role === 'user' ? 'user' : 'bot', m.text, { time: m.time, noHist: true });
    }
    console.log(`♻️ 已恢复 ${list.length} 条历史对话`);
})();

// ⭐ v2.5 代码块一键复制（事件委托，后渲染出来的消息也能用）
if (chatLog) {
    chatLog.addEventListener('click', (e) => {
        const btn = e.target.closest ? e.target.closest('.code-copy') : null;
        if (!btn) return;
        const code = btn.parentElement.querySelector('pre code');
        if (!code || !navigator.clipboard) return;
        navigator.clipboard.writeText(code.textContent).then(() => {
            btn.textContent = '已复制 ✓';
            setTimeout(() => (btn.textContent = '复制'), 1200);
        }).catch(() => {});
    });
}

// 调试用：控制台可直接看渲染结果 renderMarkdown('**粗体**')
window.renderMarkdown = renderMarkdown;
