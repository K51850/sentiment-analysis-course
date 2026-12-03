// emotion.js v3.0 识别引擎回归测试
import { analyzeEmotion } from 'file:///D:/apache-tomcat-9.0.89/apache-tomcat-9.0.89/webapps/ROOT/js/emotion.js';

const cases = [
    // [文本, 期望情绪, 说明]
    ['哈哈太好笑了', 'happy', '喜 w3'],
    ['太棒了！', 'happy', '喜+标点'],
    ['你真厉害，谢谢', 'happy', '喜累加'],
    ['闭嘴！烦死了', 'angry', '怒'],
    ['对不起，我很难过', 'sad', '哀'],
    ['今天星期几？', 'neutral', '无命中'],
    ['不开心', 'sad', '⭐否定翻转：喜→哀'],
    ['我不喜欢这个', 'sad', '⭐否定翻转：不喜欢'],
    ['特别开心', 'happy', '⭐回归修复：「特别」的「别」不是否定'],
    ['我特别开心呀，能陪你聊天就舒服。这么好的天气打算出门逛逛吗?', 'happy', '⭐回归修复：小灵真实回复原句'],
    ['特别不开心', 'sad', '否定仍生效：特别+不开心→哀'],
    ['别生气了', 'neutral', '「别」作真否定仍生效'],
    ['不难过啦', 'neutral', '⭐否定抵消：不难过'],
    ['非常开心！', 'happy', '⭐程度加权（强度应更高）'],
    ['有点开心', 'happy', '普通命中'],
    ['😡', 'angry', '⭐emoji怒'],
    ['😭', 'sad', '⭐emoji哀'],
    ['😂🤣', 'happy', '⭐emoji笑哭'],
    ['😊 谢谢你', 'happy', 'emoji+词'],
    ['出错了帮我看看', 'neutral', '「错误」已移出怒表→不误判'],
    ['这样不行哦，换个方法', 'neutral', '「不行」已移出怒表→不误判'],
    ['你辛苦了！', 'happy', '辛苦了→喜（原误判哀）'],
    ['你太辛苦了', 'happy', '辛苦了=感谢语按喜（歧义句，取「辛苦了」感谢义）；纯同情义场景可后补规则'],
    ['我失败了', 'sad', '失败'],
    ['求你别胡说', 'neutral', '⭐否定抵消：别胡说'],
    ['太糟糕了', 'angry', '糟糕 w1.5 + 程度1.5 = 2.25'],
    ['谢谢你，不过我有点失望', 'sad', '并列取后位：句尾失望'],
    ['天气真不错', 'happy', '不错 w1.5'],
    ['我好累', 'neutral', '累/累死了不在词表（疲劳是互动不是文本）'],
];

let pass = 0, fail = 0;
for (const [text, expect, note] of cases) {
    const r = analyzeEmotion(text);
    const ok = r.emotion === expect;
    ok ? pass++ : fail++;
    console.log(`${ok ? '✓' : '✗ FAIL'} [${text}] → ${r.emotion}(${r.score.toFixed(2)}, 强度${r.intensity.toFixed(2)}) 期望 ${expect} ｜ ${note}${ok ? '' : ' hits=' + r.hits.join(',')}`);
}
console.log(`\n${pass}/${pass + fail} 通过`);
process.exit(fail ? 1 : 0);
