"""Create openly AI-authored review candidates and original-label holdout samples.
Candidates never enter training or official evaluation without human review.
"""
import csv
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    '通知': ['今天下午三点在三楼会议室开会，请准时参加。', '图书馆本周六开放时间为上午九点至下午五点。',
             '请在周五之前提交报名表。', '列车将于十分钟后开始检票。', '系统维护期间暂停账号注册。',
             '本次活动在体育馆二层举行。', '请参加培训的人员携带笔记本电脑。', '会议地点由一楼调整为四楼。'],
    '说明': ['按住电源键三秒可以开启设备。', '将文件拖入上传区域后点击确认。', '每个账户可以设置两个备用邮箱。',
             '这张表包含编号、日期和数量三列。', '输入验证码后进入下一步。', '蓝色指示灯亮起表示连接已建立。',
             '在设置页面中可以修改语言。', '把两份材料按照页码顺序装订。'],
    '普通问句': ['请问附近的公交站在哪里？', '这份文件需要打印几份？', '明天的会议几点开始？', '这个词的英文怎么写？',
                 '报名是否需要提供照片？', '图书馆周末开放吗？', '可以告诉我订单编号吗？', '这台设备的尺寸是多少？'],
    '新闻陈述': ['本次展会将持续三天，设有六个展区。', '当地气象台发布了未来三天的天气预报。', '新建公交线路连接火车站和工业园区。',
                 '本届会议共有二十个主题报告。', '研究团队公布了实验方法和数据。', '有关部门发布了本季度交通运输统计。',
                 '城市博物馆新增了一个常设展厅。', '该赛事将于下周在体育中心举行。'],
    '情感词引用': ['请将“开心”翻译成英文。', '“失望”这个词一共有几个字？', '文中出现了三次“愤怒”一词。', '请用“满意”造一个句子。',
                   '这份词表收录了“喜欢”和“讨厌”。', '标题中的“幸福”需要加引号吗？', '请解释“悲伤”与“难过”的词义区别。',
                   '“太糟糕了”在这段对话中是哪位角色说的？'],
}

def main():
    folder = ROOT / 'data/annotation'; folder.mkdir(parents=True, exist_ok=True)
    tests = ROOT / 'test'; tests.mkdir(exist_ok=True)
    with (folder / 'neutral_candidates_review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'suggested_label', 'category', 'reviewed_label', 'reviewer', 'status', 'source'])
        for category, texts in EXAMPLES.items():
            writer.writerows([t, '中性', category, '', '', 'pending', 'assistant_authored'] for t in texts)
    (tests / '07_中性专项候选_无人工标签.txt').write_text('\n'.join(t for texts in EXAMPLES.values() for t in texts) + '\n', encoding='utf-8-sig')
    df = pd.read_csv(ROOT / 'data/processed/ternary/dataset.csv')
    sample = pd.concat([g.sample(10, random_state=42) for _, g in df[df.split == 'test'].groupby('label')])
    sample[['text', 'label']].to_csv(tests / '08_三分类真实标注测试集_30条.csv', index=False, encoding='utf-8-sig')
    print('Created 40 review candidates and 30 original-label holdout samples.')

if __name__ == '__main__':
    main()
