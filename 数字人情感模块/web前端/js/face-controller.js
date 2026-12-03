/**
 * face-controller.js — 分层形态键控制器 (v1.4)
 *
 * 【要解决的问题】
 * 口型和情绪抢同一批 morphTargetInfluences，后写入的会覆盖先写入的。
 * 旧版 applyBlendshape() 每次都会把 12 个嘴部键清零再写，所以情绪一露头就被口型抹掉。
 *
 * 【方案】
 * 拆成三个互不干扰的层，每层各自平滑过渡，最后叠加（clamp 到 0~1）统一写入：
 *
 *   emotion 层：眉毛 / 眼睛 / 嘴角 —— 情绪表情，变化慢（k≈7）
 *   viseme  层：下颌 / 嘴唇      —— 口型音素，变化快（k≈30）
 *   idle    层：眨眼            —— 无意识小动作（k≈45）
 *
 * 每帧只有这一个"写手"，天然不会互相打断；同一键位冲突时按权重相加，
 * 例如「喜」的 mouthSmile 0.55 和「i」的 mouthStretch 0.65 可以同时存在。
 */

// 模型实测的 52 个 ARKit 形态键（从 new_model.glb 解析得到）
export const ARKIT_KEYS = [
    'eyeBlinkLeft', 'eyeLookDownLeft', 'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft',
    'eyeSquintLeft', 'eyeWideLeft', 'eyeBlinkRight', 'eyeLookDownRight', 'eyeLookInRight',
    'eyeLookOutRight', 'eyeLookUpRight', 'eyeSquintRight', 'eyeWideRight',
    'jawForward', 'jawLeft', 'jawRight', 'jawOpen',
    'mouthClose', 'mouthFunnel', 'mouthPucker', 'mouthRight', 'mouthLeft',
    'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownRight', 'mouthFrownLeft',
    'mouthDimpleLeft', 'mouthDimpleRight', 'mouthStretchLeft', 'mouthStretchRight',
    'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
    'mouthPressLeft', 'mouthPressRight', 'mouthLowerDownLeft', 'mouthLowerDownRight',
    'mouthUpperUpLeft', 'mouthUpperUpRight',
    'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
    'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'noseSneerLeft', 'noseSneerRight',
    'tongueOut',
];

/** 上半脸键：只受情绪 / 待机控制，口型层永远不碰 */
export const UPPER_FACE_KEYS = [
    'eyeBlinkLeft', 'eyeLookDownLeft', 'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft',
    'eyeSquintLeft', 'eyeWideLeft', 'eyeBlinkRight', 'eyeLookDownRight', 'eyeLookInRight',
    'eyeLookOutRight', 'eyeLookUpRight', 'eyeSquintRight', 'eyeWideRight',
    'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
    'cheekSquintLeft', 'cheekSquintRight', 'noseSneerLeft', 'noseSneerRight',
];

/** 下半脸键：口型 + 情绪共用（靠叠加而非覆盖共存） */
export const LOWER_FACE_KEYS = ARKIT_KEYS.filter((k) => !UPPER_FACE_KEYS.includes(k));

const DEFAULT_SMOOTH = { emotion: 7, viseme: 20, idle: 45 };

/** 眼球游移的方向预设（ARKit eyeLook* 键，in=朝鼻子侧 / out=朝外侧） */
const GAZE_KEYS = [
    'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft', 'eyeLookDownLeft',
    'eyeLookInRight', 'eyeLookOutRight', 'eyeLookUpRight', 'eyeLookDownRight',
];

const GAZE_DIRS = [
    { eyeLookOutLeft: 0.45, eyeLookInRight: 0.45 },   // 看向自己的左边
    { eyeLookInLeft: 0.45, eyeLookOutRight: 0.45 },   // 看向自己的右边
    { eyeLookUpLeft: 0.3, eyeLookUpRight: 0.3 },      // 抬眼向上瞟
    { eyeLookDownLeft: 0.35, eyeLookDownRight: 0.35 },// 低头想事情
];

function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
}

export class FaceController {
    /**
     * @param {Array} faceMeshes 带 morphTargetDictionary 的网格（model-loader 已筛好）
     */
    constructor(faceMeshes, options = {}) {
        this.smooth = Object.assign({}, DEFAULT_SMOOTH, options.smooth);
        this.enabled = true;

        // key -> [{ inf, idx }]，预先算好，避免每帧查字典
        this.binding = new Map();
        for (const mesh of faceMeshes) {
            const dict = mesh.morphTargetDictionary;
            const inf = mesh.morphTargetInfluences;
            if (!dict || !inf) continue;
            for (const key in dict) {
                const idx = dict[key];
                if (!this.binding.has(key)) this.binding.set(key, []);
                this.binding.get(key).push({ inf, idx });
            }
        }
        this.keys = Array.from(this.binding.keys());

        // 每层：target 是目标值，value 是当前显示值（用于平滑）
        this.layerTarget = { emotion: {}, viseme: {}, idle: {} };
        this.layerValue = { emotion: {}, viseme: {}, idle: {} };

        this._out = {};
        for (const k of this.keys) this._out[k] = 0;

        // 眨眼状态机
        this.blink = {
            enabled: options.blink !== false,
            wait: 1.5 + Math.random() * 2.0, // 距下次眨眼
            elapsed: -1,                     // <0 表示没在眨
            duration: 0.18,                  // 一次眨眼的时长
            amount: options.blinkAmount || 1,
        };

        // 眼球扫视状态机：每隔一两秒随机瞟一眼，像真人一样眼神不呆滞
        this.gaze = {
            enabled: options.gaze !== false,
            dir: null,                        // 当前注视方向（null = 看向前方）
            wait: 1.2 + Math.random() * 2.0,  // 距下一次扫视
        };

        // ⭐ v3.1.7 静息唇位：基础网格唇缝天生微张（宽约 1.5~2 单位），用微量
        //    mouthClose 贴合。说话时 main.js 会把它置 0，避免口型被压住。
        //    渲染扫描标定：0.12 留细缝 / 0.15 轻触留唇线 / 0.18+ 全闭
        this.restMouthClose = options.restMouthClose !== undefined ? options.restMouthClose : 0.15;

        // ⭐ v3.1.45 呼吸感：情绪层微幅低频起伏，让静态表情"活"起来。
        //   period≈4.2s、幅度±6%；每个形态键相位不同（由 hash 派生）避免同步机械起伏。
        //   只乘在 emotion 层非零键上，不改 layerValue（避免平滑累积误差）。
        this.breath = {
            enabled: options.breath !== false,
            period: 4.2,
            amount: options.breathAmount || 0.06,
        };
        this._breathPhase = {};
        for (const k of this.keys) {
            let h = 0;
            for (let i = 0; i < k.length; i++) h = (h * 31 + k.charCodeAt(i)) | 0;
            this._breathPhase[k] = (Math.abs(h) % 628) / 100; // 0~6.28 弧度
        }

        this.time = 0;
        // 首次直接把所有键清零，避免模型自带的初始姿态残留
        this.writeAll({});
    }

    /** 设置某一层的目标形态；未出现在 shape 里的旧键自动归零 */
    setLayer(name, shape = {}) {
        if (!this.layerTarget[name]) this.layerTarget[name] = {};
        const target = this.layerTarget[name];

        for (const k of Object.keys(target)) {
            if (!(k in shape)) target[k] = 0;
        }
        for (const [k, v] of Object.entries(shape)) {
            target[k] = clamp01(Number(v) || 0);
        }
        return this;
    }

    /** 口型层（TTS 每字调用） */
    setViseme(shape) {
        this.setLayer('viseme', shape);
        return this;
    }

    /** 情绪层（按钮或自动识别调用） */
    setEmotion(shape) {
        this.setLayer('emotion', shape);
        return this;
    }

    /** 立即把三层清空并写入，用于 stop / reset */
    clear() {
        for (const name of Object.keys(this.layerTarget)) {
            this.layerTarget[name] = {};
            this.layerValue[name] = {};
        }
        this.writeAll({});
        return this;
    }

    /** 直接把最终值写进所有网格（绕过平滑，仅用于清零） */
    writeAll(shape) {
        for (const [key, list] of this.binding) {
            const v = clamp01(shape[key] || 0);
            for (const t of list) t.inf[t.idx] = v;
        }
    }

    /** 取得某个键当前的实际值（调试用） */
    getValue(key) {
        return this._out[key] || 0;
    }

    _tickBlink(dt) {
        const b = this.blink;
        if (!b.enabled) {
            this.layerTarget.idle.eyeBlinkLeft = 0;
            this.layerTarget.idle.eyeBlinkRight = 0;
            return;
        }

        if (b.elapsed >= 0) {
            b.elapsed += dt;
            const p = b.elapsed / b.duration;
            if (p >= 1) {
                b.elapsed = -1;
                b.wait = 2.2 + Math.random() * 3.0;
                this.layerTarget.idle.eyeBlinkLeft = 0;
                this.layerTarget.idle.eyeBlinkRight = 0;
            } else {
                // sin 曲线：0 → 1 → 0，比线性更像真眨眼
                const v = Math.sin(Math.PI * p) * b.amount;
                this.layerTarget.idle.eyeBlinkLeft = v;
                this.layerTarget.idle.eyeBlinkRight = v;
            }
        } else {
            b.wait -= dt;
            if (b.wait <= 0) b.elapsed = 0;
        }
    }

    _tickGaze(dt) {
        const g = this.gaze;
        if (!g.enabled) return;

        if (g.dir) {
            // 持续看向当前方向（idle 层 k=45，过渡极快，接近真人扫视的“跳变”）
            for (const [k, v] of Object.entries(g.dir)) {
                this.layerTarget.idle[k] = v;
            }
        } else {
            // 回正：清掉所有注视键
            for (const k of GAZE_KEYS) this.layerTarget.idle[k] = 0;
        }

        g.wait -= dt;
        if (g.wait <= 0) {
            // 40% 概率看回前方，其余随机换方向；间隔 0.8~3.2s
            if (Math.random() < 0.4) {
                g.dir = null;
                g.wait = 0.8 + Math.random() * 1.4;
            } else {
                g.dir = GAZE_DIRS[(Math.random() * GAZE_DIRS.length) | 0];
                g.wait = 1.2 + Math.random() * 2.0;
            }
        }
    }

    /**
     * 每帧调用一次（在 render 之前）
     * @param {number} dt 距上一帧的秒数
     */
    update(dt) {
        if (!this.enabled) return;
        const step = Math.min(dt || 0.016, 0.1);
        this.time += step;

        this._tickBlink(step);
        this._tickGaze(step);

        // ⭐ 静息唇位写入 idle 层（说话时 restMouthClose 被 main.js 置 0）
        // ⭐ v3.1.15 笑容时不再叠加：喜的形态键里已烘焙 mouthClose≈0.15 的闭合量，
        //    运行时再叠 0.15 会双重闭嘴，把下唇唇珠顶穿上唇（正面看唇线向上拱）。
        //    按 smile 强度线性衰减静息闭嘴，笑容满强时完全交给形态键。
        const smileAmt = Math.max(
            this.layerTarget.emotion.mouthSmileLeft || 0,
            this.layerTarget.emotion.mouthSmileRight || 0
        );
        const smileFade = 1 - Math.min(1, smileAmt / 0.3);
        this.layerTarget.idle.mouthClose = (this.restMouthClose || 0) * smileFade;

        const out = this._out;
        for (const k of this.keys) out[k] = 0;

        // ⭐ v3.1.45 呼吸因子：低频正弦，周期 4.2s。只在显示值上乘，不污染平滑状态。
        const br = this.breath;
        const breathT = br.enabled ? (this.time * Math.PI * 2 / br.period) : 0;

        for (const name of Object.keys(this.layerTarget)) {
            const k = this.smooth[name] || 20;
            const alpha = 1 - Math.exp(-k * step); // 帧率无关的指数平滑
            const target = this.layerTarget[name];
            const value = this.layerValue[name];
            const isEmotion = (name === 'emotion');

            for (const key in target) {
                const t = target[key];
                const cur = value[key] === undefined ? t : value[key] + (t - value[key]) * alpha;
                value[key] = cur;
                // 呼吸感：emotion 层非零键乘微幅起伏（ki 相位错开），值保持在 0~1
                let add = cur;
                if (isEmotion && br.enabled && cur > 0.01) {
                    const wave = Math.sin(breathT + (this._breathPhase[key] || 0));
                    add = cur * (1 + wave * br.amount);
                    if (add < 0) add = 0;
                    else if (add > 1) add = 1;
                }
                if (out[key] !== undefined) out[key] += add; // 多层叠加
                else out[key] = add;
            }
        }

        for (const [key, list] of this.binding) {
            const v = clamp01(out[key] || 0);
            for (const t of list) t.inf[t.idx] = v;
        }
    }
}

export default FaceController;
