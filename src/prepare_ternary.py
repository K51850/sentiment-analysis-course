"""Prepare original CPED annotations, preserving official partitions."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd
from ternary import DATA, LABELS, ROOT, normalize, meaningful

PINNED_SHA256 = {'train_split.csv': 'a58bcec943fe1f6c0c529405cf15fb8a0b63d7dd0b908f84ac3916bf7fff17bd', 'valid_split.csv': 'f434a04d21640bb38c849f3e9598c2b7b2fbdb49be6a7365b2ae016019bd389b', 'test_split.csv': 'f5b3e5aa7061ec68d7bbe203af7b1941a09c77abcfa7b95846532e331ffb4914'}

def prepare(cped):
    DATA.mkdir(parents=True, exist_ok=True)
    binary = pd.read_csv(ROOT / 'data/processed/dataset.csv')
    frames = [binary[['text', 'label', 'split']].assign(source='ChnSentiCorp', annotation='original_dataset')]
    hashes = {}; mapping = {'negative': 0, 'positive': 1, 'neutral': 2}
    for split in ['train', 'valid', 'test']:
        path = cped / f'{split}_split.csv'
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[path.name] != PINNED_SHA256[path.name]:
            raise ValueError('CPED source differs from pinned release; audit before updating source metadata')
        df = pd.read_csv(path).rename(columns={'Utterance': 'text', 'Sentiment': 'sentiment'})
        if not {'text', 'sentiment'}.issubset(df.columns): raise ValueError('Unknown CPED schema')
        df['label'] = df.sentiment.str.lower().map(mapping)
        if df.label.isna().any(): raise ValueError('Unknown CPED sentiment label')
        frames.append(df[['text', 'label']].assign(split=split, source='CPED', annotation='original_dataset'))
    df = pd.concat(frames, ignore_index=True)
    df['text'] = df.text.fillna('').map(normalize)
    df = df[df.text.map(meaningful) & (df.text.str.len() >= 4)].copy()
    conflicts = df.groupby('text').label.nunique(); bad = set(conflicts[conflicts > 1].index)
    df = df[~df.text.isin(bad)].copy()
    df['rank'] = df.split.map({'train': 0, 'valid': 1, 'test': 2}); before = len(df)
    df = df.sort_values('rank', kind='stable').drop_duplicates('text').drop(columns='rank')
    duplicate_count = before - len(df)
    parts = [df[df.source == 'ChnSentiCorp']]; caps = {'train': 3000, 'valid': 400, 'test': 800}
    for (split, label), group in df[df.source == 'CPED'].groupby(['split', 'label']):
        parts.append(group.sample(min(caps[split], len(group)), random_state=42))
    df = pd.concat(parts, ignore_index=True); df['label'] = df.label.astype(int)
    df.to_csv(DATA / 'dataset.csv', index=False, encoding='utf-8-sig')
    manifest = {'labels': LABELS, 'label_ids': {'negative': 0, 'positive': 1, 'neutral': 2},
        'source_url': 'https://github.com/scutcyr/CPED', 'source_commit': '1e4b81c28a123f22387e06664f37e5dc9322380f',
        'source_sha256': hashes, 'seed': 42, 'cped_cap_per_class': caps,
        'annotation': 'Original CPED annotations; no generated examples in training or reported evaluation.',
        'limitations': 'CPED labels use audiovisual/dialogue context; text-only predictions are not general-domain guarantees. Neutral labels are from CPED, so source/style confounding remains.',
        'conflicting_texts_removed': len(bad), 'duplicates_removed': duplicate_count,
        'counts': df.groupby(['source', 'split', 'label']).size().reset_index(name='n').to_dict('records'),
        'dataset_sha256': hashlib.sha256((DATA / 'dataset.csv').read_bytes()).hexdigest()}
    (DATA / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    for name in ['LICENSE', 'README.md']:
        path = cped.parents[1] / name
        if path.exists(): shutil.copyfile(path, DATA / ('CPED_' + name))
    print(df.groupby(['split', 'label']).size().to_string(), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cped', default=ROOT / 'data/raw/cped/data/CPED', type=Path)
    prepare(ap.parse_args().cped)
