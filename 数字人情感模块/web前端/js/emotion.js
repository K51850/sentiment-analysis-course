/**
 * emotion.js — 情绪表情配置 + 规则识别 (v2.6 微表情校准版)
 *
 * v2.6：喜/怒/哀预设按「真人参照差值校准」结果修正
 * （Pexels 真人照片 × MediaPipe 52 形态键均值差分，详见 微表情校准/差值报告.md）
 *
 * 所有键名均来自 new_model.glb 实测的 52 个 ARKit 形态键，
 * 不存在拼错键名导致"按了没反应"的情况。
 *
 * 用法：
 *   import { EMOTIONS, getEmotionShape, analyzeEmotion } from './emotion.js';
 *   face.setEmotion(getEmotionShape('happy', 0.8));
 *   const r = analyzeEmotion('太棒了！'); // { emotion:'joy', intensity:0.9, ... }
 */

/**
 * 五种情绪预设。数值是"满强度"基准，实际会乘 intensity。
 * 设计原则：只用可靠的大范围形变，避免细微键叠加出怪相。
 */
export const EMOTIONS = {
    neutral: {
        label: '平静',
        shapes: {},
    },

    // 喜：礼貌微笑 —— 嘴角上扬 + 嘴角外拉 + 脸颊微提 + 眼睛睁大
    // （2026-11-18 用户要求：眼睛加大、嘴角往两边拉宽）
    happy: {
        label: '喜',
        shapes: {
            mouthSmileLeft: 0.60,
            mouthSmileRight: 0.60,
            mouthStretchLeft: 0.20,
            mouthStretchRight: 0.20,
            browInnerUp: 0.12,
            browOuterUpLeft: 0.50,
            browOuterUpRight: 0.50,
            eyeWideLeft: 0.20,
            eyeWideRight: 0.20,
        },
    },

    // 怒：皱眉 + 瞪眼 + 轻抿嘴（v2.6 按 5 张真人怒容均值校准：
    // 去掉互相打架的 browInnerUp 和戏剧化的鼻翼提起，瞪眼加强）
    angry: {
        label: '怒',
        shapes: {
            browDownLeft: 0.80,
            browDownRight: 0.80,
            noseSneerLeft: 0.10,
            noseSneerRight: 0.10,
            eyeSquintLeft: 0.50,
            eyeSquintRight: 0.50,
            mouthPressLeft: 0.15,
            mouthPressRight: 0.15,
            mouthFrownLeft: 0.15,
            mouthFrownRight: 0.15,
        },
    },

    // 哀：内眉上挑 + 嘴角下垂 + 视线下垂（v2.6 校准：模型对克制悲伤
    // 系统性低估，故收一点但不收到底，保留辨识度）
    sad: {
        label: '哀',
        shapes: {
            browInnerUp: 0.50,
            browDownLeft: 0.15,
            browDownRight: 0.15,
            eyeLookDownLeft: 0.30,
            eyeLookDownRight: 0.30,
            eyeSquintLeft: 0.18,
            eyeSquintRight: 0.18,
            mouthFrownLeft: 0.30,
            mouthFrownRight: 0.30,
            mouthShrugLower: 0.15,
        },
    },

    // 乐：已并入「喜」（v2.0），保留别名防止旧引用失效 —— 表情数据与喜完全一致
    joy: {
        label: '喜',
        shapes: {
            mouthSmileLeft: 0.60,
            mouthSmileRight: 0.60,
            mouthStretchLeft: 0.20,
            mouthStretchRight: 0.20,
            browInnerUp: 0.12,
            browOuterUpLeft: 0.50,
            browOuterUpRight: 0.50,
        },
    },
};

export const EMOTION_ORDER = ['neutral', 'happy', 'angry', 'sad'];

/**
 * 取某个情绪的形态键对象（已按 intensity 缩放）
 * @param {string} name     情绪 id
 * @param {number} intensity 0~1
 */
export function getEmotionShape(name, intensity = 1) {
    const def = EMOTIONS[name] || EMOTIONS.neutral;
    const k = Math.max(0, Math.min(1, intensity));
    const out = {};
    for (const [key, base] of Object.entries(def.shapes)) {
        out[key] = Math.min(1, base * k);
    }
    return out;
}

/**
 * 关键词规则表（v3.0 扩充）。
 * weight 越大，命中后越"强势"；同一情绪多个词命中会累加。
 * v3.0 配套改进见 analyzeEmotion：否定翻转、程度副词加权、emoji、并列取后位。
 */
export const EMOTION_RULES = [
    {
        // v2.0：原「乐」词表并入喜（哈哈/笑死等），表情统一用喜的数据
        emotion: 'happy',
        weight: 3,
        words: ['哈哈', '嘿嘿', '嘻嘻', '笑死', '好笑', '有趣', '好玩', '太逗', '笑一个', '太好笑', '乐死', '逗死'],
    },
    {
        emotion: 'happy',
        weight: 2,
        words: [
            '太好了', '太棒', '真棒', '棒极', '开心', '高兴', '喜欢', '恭喜',
            '成功', '搞定', '顺利', '优秀', '厉害', '满意', '完美', '欢迎',
            '好消息', '喜讯', '快乐', '兴奋', '惊喜', '幸福', '期待', '放心',
            '出色', '精彩', '漂亮', '了不起', '干得漂亮', '达成', '如愿',
            '感谢', '谢谢', '多谢', '爱你', '辛苦了', '好运', '幸运', '节日快乐',
        ],
    },
    {
        emotion: 'happy',
        weight: 1.5,
        words: ['不错', '赞', '可爱', '贴心', '温柔', '称心', '舒服', '绝了', '牛'],
    },
    {
        emotion: 'angry',
        weight: 2.5,
        words: [
            '生气', '愤怒', '讨厌', '可恶', '气死', '烦死', '过分', '闭嘴', '滚开',
            '滚蛋', '搞什么', '凭什么', '恼火', '火大', '发火', '忍无可忍',
            '受不了', '离谱', '气人', '来气', '添乱', '胡说', '胡扯', '瞎说',
            '敷衍', '翻脸', '见鬼', '垃圾', '差劲',
        ],
    },
    {
        emotion: 'angry',
        weight: 1.5,
        words: ['哼', '糟糕', '无语'],
    },
    {
        emotion: 'sad',
        weight: 2.5,
        words: [
            '对不起', '抱歉', '难过', '伤心', '遗憾', '可惜', '失落', '委屈',
            '没办法', '无能为力', '不能帮', '想哭', '心疼', '失败',
            '失望', '沮丧', '郁闷', '孤单', '寂寞', '心碎', '无奈', '崩溃',
            '害怕', '紧张', '焦虑', '疲惫', '难受', '担心', '不容易', '不太好受',
        ],
    },
    {
        emotion: 'sad',
        weight: 1.5,
        words: ['唉', '呜呜', '哭', '辛苦', '惋惜', '不好意思', '可怜', '惨'],
    },
];

// emoji → 情绪（v3.0：表情符号直接按固定分值计入）
const EMOJI_SCORES = [
    // 积极表情逐个列出（不能用整段区间，否则会包含怒/哀的 emoji 造成双重计分）
    [/[\u{1F600}\u{1F601}\u{1F603}\u{1F604}\u{1F605}\u{1F606}\u{1F609}\u{1F60A}\u{1F60C}\u{1F60D}\u{1F618}\u{1F389}\u{1F38A}\u{1F44D}\u{2728}\u{2764}\u{1F495}\u{1F497}\u{1F308}]/u, { happy: 1.5 }],
    [/[\u{1F602}\u{1F923}]/u, { happy: 3 }],        // 😂🤣
    [/[\u{1F622}\u{1F62D}\u{1F641}\u{1F494}\u{1F97A}]/u, { sad: 2.5 }],  // 😢😭🙁💔🥺
    [/[\u{1F621}\u{1F620}\u{1F92C}\u{1F4A2}]/u, { angry: 2.5 }],          // 😡😠🤬💢
];

// 否定词：紧跟在情绪词前面时翻转/抵消语义（v3.0 核心改进）
const NEGATORS = ['不', '别', '没', '无', '莫', '勿', '未', '非'];

// 程度副词：紧跟在情绪词前面时该次命中得分 ×1.5
const DEGREE_WORDS = ['非常', '特别', '超级', '十分', '极其', '格外', '相当', '无比', '超', '太', '真', '好', '很', '挺', '蛮', '贼', '巨'];

const PUNCT_BOOST = {
    '！': 0.15,
    '!': 0.15,
    '？': 0.05,
    '?': 0.05,
};

/**
 * 规则版情绪识别 v3.0：关键词打分 + 否定翻转 + 程度加权 + emoji。
 * 不做语义理解，保持可解释；分数并列时取「最后出现」的情绪（更贴近句尾语义）。
 * @param {string} text
 * @returns {{emotion: string, intensity: number, label: string, score: number, hits: string[]}}
 */
export function analyzeEmotion(text) {
    const src = String(text || '');
    const scores = { neutral: 0.6, happy: 0, angry: 0, sad: 0 };
    const lastPos = { happy: -1, angry: -1, sad: -1 };
    const hits = [];

    for (const rule of EMOTION_RULES) {
        for (const word of rule.words) {
            // 统计出现次数，但同一词最多算 2 次，防止"哈哈哈"刷爆分数
            let count = 0;
            let from = 0;
            while (true) {
                const i = src.indexOf(word, from);
                if (i === -1) break;
                count++;
                // ⭐ v3.0 逐次命中单独处理否定/程度（只看第一次的位置做记录）
                if (count <= 2) {
                    const before = src.slice(Math.max(0, i - 2), i);
                    // ⭐ v3.0.1 修复：「特别」结尾的「别」不是否定词（特别开心≠别开心）
                    const isNegated = before.endsWith('特别')
                        ? false
                        : NEGATORS.some((n) => before.endsWith(n));
                    const isDegree = !isNegated && DEGREE_WORDS.some((d) => before.endsWith(d));
                    let base = rule.weight * (isDegree ? 1.5 : 1);
                    if (isNegated) {
                        // 喜被否定 → 转哀（不开心/不喜欢）；怒/哀被否定 → 抵消（别生气/不难过）
                        if (rule.emotion === 'happy') {
                            scores.sad += base * 0.8;
                            lastPos.sad = i + word.length;
                            hits.push('不' + word);
                        }
                    } else {
                        scores[rule.emotion] += base;
                        lastPos[rule.emotion] = i + word.length;
                        hits.push(isDegree ? d_before(before) + word : word);
                    }
                }
                from = i + word.length;
            }
        }
    }

    // emoji 计分
    for (const [re, add] of EMOJI_SCORES) {
        const m = src.match(re);
        if (m) {
            for (const [emo, s] of Object.entries(add)) {
                scores[emo] += s;
                lastPos[emo] = src.length;
            }
            hits.push(m[0]);
        }
    }

    // 按分数取最高；并列时取位置靠后（句尾）的情绪
    let best = 'neutral';
    let bestScore = scores.neutral;
    for (const name of EMOTION_ORDER) {
        if (name === 'neutral') continue;
        if (scores[name] > bestScore) {
            bestScore = scores[name];
            best = name;
        } else if (scores[name] === bestScore && best !== 'neutral' && lastPos[name] > lastPos[best]) {
            best = name;
        }
    }

    // 强度：由命中分数映射到 0.45 ~ 1.0
    let intensity = best === 'neutral' ? 0.0 : Math.min(1, 0.45 + bestScore * 0.10);

    // 感叹号强化情绪，问号轻微削弱
    for (const [ch, boost] of Object.entries(PUNCT_BOOST)) {
        if (src.includes(ch) && best !== 'neutral') {
            intensity = Math.min(1, intensity + boost);
        }
    }

    return {
        emotion: best,
        intensity,
        label: (EMOTIONS[best] || EMOTIONS.neutral).label,
        score: bestScore,
        hits,
    };
}

// 还原程度副词用于 hits 显示（取 lookback 里命中的那个副词）
function d_before(before) {
    for (const d of DEGREE_WORDS) if (before.endsWith(d)) return d;
    return '';
}

export default { EMOTIONS, EMOTION_ORDER, getEmotionShape, analyzeEmotion, EMOTION_RULES };
