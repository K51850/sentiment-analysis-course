"""Run: .venv/Scripts/python -m unittest discover -s test -p test_ternary.py"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from flask import Flask

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ternary import LABELS, MODELS, DATA, ARTIFACTS, Engine, votes
import ternary_api as api

class ContractTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__); app.register_blueprint(api.bp)
        self.client = app.test_client()

    def test_labels_and_validation(self):
        self.assertEqual([api.parse_label(x) for x in ['负面', '正面', '中性', 'neutral']], [0,1,2,2])
        for payload in [None, [], {'texts': []}, {'texts': ['a'], 'labels': []},
                        {'texts': ['a'], 'labels': [True]}, {'texts': ['a'], 'labels': [3]},
                        {'texts': ['a',' '], 'labels': [0,2]}, {'texts': ['a'] * 2001}]:
            with self.assertRaises(ValueError): api.validate_payload(payload)
        self.assertEqual(self.client.post('/api/v2/analyze',json={'texts':['测试'],'labels':[3]}).status_code,400)

    def test_ties_are_not_neutral(self):
        self.assertIsNone(votes([0,0,1,1,2])[0])
        self.assertEqual(votes([2,2,2,0,1])[0],2)
        class Fake:
            version='test'
            def probabilities(self, texts):
                return {m: np.tile(np.eye(3)[p], (len(texts),1)) for m,p in zip(MODELS,[0,0,1,1,2])}
        with patch.object(api,'engine',return_value=Fake()):
            d=self.client.post('/api/v2/analyze',json={'texts':['需要复核','！！！'],'labels':[2,2]}).get_json()
        self.assertEqual(d['ties'],1); self.assertEqual(d['invalid'],1)
        self.assertEqual(d['evaluated_n'],1); self.assertEqual(d['accuracy'],0)
        self.assertIsNone(d['items'][0]['label']); self.assertEqual(d['counts'],[0,0,0])

    def test_export(self):
        import csv, io
        response=self.client.post('/api/v2/export',json={'rows':[['text','label'],['带逗号,与换行\n内容','中性'],['=1+1','正面']]})
        self.assertEqual(response.status_code,200)
        downloaded=self.client.get(response.get_json()['url'])
        self.assertIn('attachment',downloaded.headers['Content-Disposition'])
        rows=list(csv.reader(io.StringIO(downloaded.data.decode('utf-8-sig'))))
        self.assertEqual(rows[1],['带逗号,与换行\n内容','中性'])
        self.assertEqual(rows[2][0],"'=1+1")
        self.assertEqual(self.client.get('/api/v2/export/unknown').status_code,404)

class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=Engine()

    def test_three_class_outputs_and_chunking(self):
        inputs=['今天下午三点开会。','很开心，谢谢大家。','这次体验太差了。','会议安排。'*100]
        scores=self.engine.probabilities(inputs)
        self.assertEqual(set(scores),set(MODELS))
        for values in scores.values():
            self.assertEqual(values.shape,(4,3));self.assertTrue(np.isfinite(values).all())
            np.testing.assert_allclose(values.sum(1),np.ones(4),rtol=1e-5)
        solo=self.engine.probabilities(inputs[:1])
        for model in MODELS:np.testing.assert_allclose(scores[model][:1],solo[model],atol=1e-6)

    def test_split_integrity_and_saved_report(self):
        import hashlib
        df=pd.read_csv(DATA/'dataset.csv')
        for a,b in [('train','valid'),('train','test'),('valid','test')]:
            self.assertFalse(set(df[df.split==a].text)&set(df[df.split==b].text))
        self.assertEqual(set(df.label),{0,1,2})
        manifest=json.loads((ARTIFACTS/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['data_sha256'],hashlib.sha256((DATA/'dataset.csv').read_bytes()).hexdigest())
        for name,digest in manifest['model_sha256'].items():
            self.assertEqual(digest,hashlib.sha256((ARTIFACTS/name).read_bytes()).hexdigest())
        report=json.loads((ROOT/'results/ternary/metrics.json').read_text(encoding='utf-8'))
        for result in report['models'].values():
            self.assertEqual(sum(map(sum,result['test']['confusion'])),len(df[df.split=='test']))
            self.assertGreater(result['test']['classes']['中性']['support'],0)

if __name__=='__main__':unittest.main()
