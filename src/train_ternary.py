"""Train five three-class models; select only on validation Macro-F1."""
import argparse
import copy
import hashlib
import json
import os
import random
import time
from collections import Counter
os.environ.setdefault('KMP_BLOCKTIME', '0')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset
from ternary import ARTIFACTS, DATA, REPORTS, LABELS, MODELS, MAX_LEN, build_model, encode

def metrics(labels, predictions):
    return {'accuracy': float(accuracy_score(labels, predictions)),
        'macro_f1': float(f1_score(labels, predictions, labels=[0,1,2], average='macro', zero_division=0)),
        'classes': classification_report(labels, predictions, labels=[0,1,2], target_names=LABELS, output_dict=True, zero_division=0),
        'confusion': confusion_matrix(labels, predictions, labels=[0,1,2]).tolist()}

@torch.inference_mode()
def predict(model, loader):
    model.eval()
    return np.concatenate([torch.softmax(model(x, lens), 1).numpy() for x, lens, _ in loader])

def main(epochs):
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(4)
    ARTIFACTS.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / 'dataset.csv').fillna('')
    splits = {s: df[df.split == s].reset_index(drop=True) for s in ['train','valid','test']}
    for a,b in [('train','valid'),('train','test'),('valid','test')]:
        assert not set(splits[a].text) & set(splits[b].text), 'Split leakage'
    tr,va,te = [splits[s] for s in ['train','valid','test']]
    chars = Counter(''.join(tr.text)); vocab = {'<PAD>':0,'<UNK>':1}
    vocab.update({char:i+2 for i,(char,_) in enumerate(chars.most_common(12000))})
    (ARTIFACTS/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf-8')
    loaders = {}
    for name,frame in splits.items():
        x,lens=encode(frame.text.tolist(),vocab)
        loaders[name]=DataLoader(TensorDataset(x,lens,torch.tensor(frame.label.to_numpy(),dtype=torch.long)),batch_size=128,shuffle=name=='train')
    weights=len(tr)/(3*np.bincount(tr.label,minlength=3))
    loss_fn=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    results={}; t0=time.perf_counter()
    base=Pipeline([('tfidf',TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=80000,sublinear_tf=True)),
                   ('svm',LinearSVC(C=1,class_weight='balanced',random_state=42))])
    svm=CalibratedClassifierCV(base,method='sigmoid',cv=3,ensemble=False)
    svm.fit(tr.text,tr.label); joblib.dump(svm,ARTIFACTS/'char_svm.joblib')
    # Retain the same pre-DL prediction calls and seeded training order as the recorded run.
    svm.predict_proba(te.text)
    results['char_svm']={'valid':metrics(va.label,svm.predict(va.text)),'train_seconds':time.perf_counter()-t0,'history':[]}
    print('SVM trained',results['char_svm']['valid']['macro_f1'],flush=True)
    for kind in MODELS[1:]:
        torch.manual_seed(42); model=build_model(kind,len(vocab))
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        best,state,stale,history=-1,None,0,[];t0=time.perf_counter()
        for epoch in range(1,epochs+1):
            model.train();total=0
            for x,lens,labels in loaders['train']:
                opt.zero_grad();loss=loss_fn(model(x,lens),labels);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step();total+=loss.item()*len(labels)
            valid=metrics(va.label,predict(model,loaders['valid']).argmax(1))
            history.append({'epoch':epoch,'loss':total/len(tr),'valid_macro_f1':valid['macro_f1']})
            print(kind,history[-1],flush=True)
            if valid['macro_f1']>best: best=valid['macro_f1'];state=copy.deepcopy(model.state_dict());stale=0
            else:
                stale+=1
                if stale>=2: break
        model.load_state_dict(state);torch.save(state,ARTIFACTS/f'{kind}.pt')
        results[kind]={'valid':metrics(va.label,predict(model,loaders['valid']).argmax(1)),
                       'train_seconds':time.perf_counter()-t0,'history':history}
    data_manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    manifest={'version':'ternary-v1','labels':LABELS,'models':MODELS,'max_len':MAX_LEN,
        'data_sha256':data_manifest['dataset_sha256'],'seed':42,
        'selection':'validation Macro-F1; early stopping patience 2; no test tuning',
        'train_input':'first 192 normalized characters',
        'inference':'length-weighted chunks of 192 characters; SVM reads full text',
        'model_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ARTIFACTS.iterdir() if p.suffix in ['.pt','.joblib']}}
    (ARTIFACTS/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    from ternary import Engine,votes
    probabilities=Engine().probabilities(te.text.tolist())
    for kind in MODELS:
        p=probabilities[kind];pred=p.argmax(1);results[kind]['test']=metrics(te.label,pred)
        results[kind]['by_source']={source:metrics(group.label,pred[group.index]) for source,group in te.groupby('source')}
        rows=[{'text':text,'label':int(label),'pred':int(guess),'scores':score.tolist(),'source':source}
              for text,label,guess,score,source in zip(te.text,te.label,pred,p,te.source)]
        (REPORTS/f'preds_{kind}.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
        print(kind,'TEST',results[kind]['test']['accuracy'],results[kind]['test']['macro_f1'],flush=True)
    voted=[votes([int(probabilities[m][i].argmax()) for m in MODELS])[0] for i in range(len(te))]
    ensemble={'accuracy':sum(p==y for p,y in zip(voted,te.label))/len(te),'ties':sum(p is None for p in voted),'n':len(te)}
    (REPORTS/'metrics.json').write_text(json.dumps({'manifest':manifest,'data':data_manifest,'models':results,'ensemble':ensemble},ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=5);main(ap.parse_args().epochs)
