"""Strict versioned API for genuine three-class models."""
import csv
import io
import secrets
import threading
import time
import pandas as pd
from flask import Blueprint, jsonify, request, send_file, Response
from ternary import DATA, REPORTS, ROOT, LABELS, MODELS, MAX_LEN, Engine, normalize, meaningful, votes
bp=Blueprint('ternary',__name__)
_engine=None
_lock=threading.Lock()
_exports={}
_exports_lock=threading.Lock()

@bp.post('/api/v2/export')
def create_export():
    data=request.get_json(silent=True)
    rows=data.get('rows') if isinstance(data,dict) else None
    if not isinstance(rows,list) or not 1<=len(rows)<=2001:
        return jsonify(error='导出需要表头及最多 2000 条记录'),400
    if any(not isinstance(row,list) or not 1<=len(row)<=40 for row in rows):
        return jsonify(error='导出列数不合法'),400
    if any(not isinstance(v,(str,int,float,bool,type(None))) for row in rows for v in row):
        return jsonify(error='导出单元格必须是文本或数值'),400
    if sum(len(str(v)) for row in rows for v in row)>2000000:
        return jsonify(error='导出内容过大，请拆分'),400
    out=io.StringIO(); writer=csv.writer(out)
    for row in rows:
        cells=[]
        for value in row:
            value='' if value is None else str(value)
            if value.startswith(('=','+','-','@','\t','\r')): value="'"+value
            cells.append(value)
        writer.writerow(cells)
    token=secrets.token_urlsafe(24)
    with _exports_lock:
        now=time.time()
        for key in list(_exports):
            if _exports[key][0]<now: del _exports[key]
        while len(_exports)>=10: del _exports[next(iter(_exports))]
        _exports[token]=(now+600,'\ufeff'+out.getvalue())
    return jsonify(url='/api/v2/export/'+token)

@bp.get('/api/v2/export/<token>')
def download_export(token):
    with _exports_lock:
        item=_exports.get(token)
        if item is None or item[0]<time.time():
            return jsonify(error='下载链接已过期，请重新导出'),404
        contents=item[1]
    return Response(contents,mimetype='text/csv',headers={
        'Content-Disposition':'attachment; filename="sentiment_3class.csv"',
        'Cache-Control':'no-store'})

def engine():
    global _engine
    with _lock:
        if _engine is None: _engine=Engine()
    return _engine

def parse_label(value):
    mapping={'0':0,'1':1,'2':2,'负面':0,'正面':1,'中性':2,'negative':0,'positive':1,'neutral':2}
    if isinstance(value,bool) or str(value).strip().lower() not in mapping:
        raise ValueError('标签仅支持 0/负面、1/正面、2/中性')
    return mapping[str(value).strip().lower()]

def validate_payload(data):
    if not isinstance(data,dict): raise ValueError('请求必须是对象')
    texts=data.get('texts')
    if not isinstance(texts,list) or not 1<=len(texts)<=2000: raise ValueError('每批需要 1–2000 条文本')
    if any(not isinstance(t,str) or not t.strip() for t in texts): raise ValueError('文本必须是非空字符串；不静默删除行，避免标签错位')
    if any(len(t)>20000 for t in texts) or sum(map(len,texts))>500000: raise ValueError('单条最多 20,000 字符，每批最多 500,000 字符，请拆分输入')
    labels=data.get('labels')
    if labels is not None:
        if not isinstance(labels,list) or len(labels)!=len(texts): raise ValueError('标签数量必须与文本相同')
        labels=[parse_label(v) for v in labels]
    return [t.strip() for t in texts],labels

@bp.get('/ternary')
def page(): return send_file(ROOT/'web/ternary.html')

@bp.get('/ternary.js')
def javascript(): return send_file(ROOT/'web/ternary.js')

@bp.get('/api/v2/metrics')
def metrics():
    if not (REPORTS/'metrics.json').exists(): return jsonify(error='三分类训练尚未完成'),503
    return send_file(REPORTS/'metrics.json')

@bp.get('/api/v2/demo')
def demo():
    frame=pd.read_csv(DATA/'dataset.csv')
    sample=pd.concat([g.sample(min(10,len(g)),random_state=42) for _,g in frame[frame.split=='test'].groupby('label')])
    return jsonify(texts=sample.text.tolist(),labels=sample.label.tolist(),source='独立测试集分层抽样 30 条；沿用原数据集标注')

@bp.get('/api/v2/template')
def template():
    out=io.StringIO();w=csv.writer(out);w.writerow(['text','label'])
    w.writerows([['今天下午三点开会。','中性'],['我对这次结果非常满意。','正面'],['服务态度恶劣，让人失望。','负面']])
    return Response('\ufeff'+out.getvalue(),mimetype='text/csv',headers={'Content-Disposition':'attachment; filename="ternary_template.csv"'})

@bp.post('/api/v2/analyze')
def analyze():
    try: texts,labels=validate_payload(request.get_json(silent=True))
    except ValueError as exc: return jsonify(error=str(exc)),400
    valid=[i for i,t in enumerate(texts) if meaningful(normalize(t))];started=time.perf_counter()
    try:
        model=engine()
        with _lock: scores=model.probabilities([texts[i] for i in valid]) if valid else {}
    except FileNotFoundError: return jsonify(error='三分类模型尚未训练完成，请运行 train_ternary.py'),503
    positions={original:j for j,original in enumerate(valid)};items=[]
    for i,text in enumerate(texts):
        actual=labels[i] if labels is not None else None
        item={'text':text,'actual':actual,'status':'ok','results':{},'label':None,'votes':[0,0,0],'agreement':0,
              'chunks':max(1,(len(normalize(text))+MAX_LEN-1)//MAX_LEN)}
        if i not in positions: item.update(status='invalid',display='无有效文本',correct=None)
        else:
            pos=positions[i]
            for kind in MODELS:
                values=scores[kind][pos];pred=int(values.argmax())
                item['results'][kind]={'label':pred,'scores':values.tolist(),'correct':None if actual is None else pred==actual}
            pred,counts=votes([r['label'] for r in item['results'].values()])
            item.update(label=pred,votes=counts,agreement=max(counts),display=LABELS[pred] if pred is not None else '票数并列，待复核',correct=None if actual is None else pred==actual)
            if pred is None: item['status']='tie'
        items.append(item)
    eligible=[x for x in items if x['status']!='invalid'];stats={}
    for kind in MODELS:
        rows=[x['results'][kind] for x in eligible]
        errors=sum(not r['correct'] for r in rows) if labels is not None else None
        stats[kind]={'n':len(rows),'errors':errors,'accuracy':1-errors/len(rows) if rows and errors is not None else None}
    return jsonify(version=model.version,labels=LABELS,models=MODELS,items=items,labeled=labels is not None,n=len(items),evaluated_n=len(eligible),per_model=stats,
        counts=[sum(x['label']==i for x in eligible) for i in range(3)],invalid=len(items)-len(eligible),ties=sum(x['status']=='tie' for x in items),
        accuracy=sum(x['correct'] is True for x in eligible)/len(eligible) if labels is not None and eligible else None,
        elapsed_ms=round((time.perf_counter()-started)*1000,1))
