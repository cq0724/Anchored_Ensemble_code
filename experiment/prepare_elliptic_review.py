"""Prepare publisher-release Elliptic local features; never use neighbor aggregates."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    folder=args.data_dir
    if folder is None:
        folder=ROOT/'data/.kaggle_cache/datasets/ellipticco/elliptic-data-set/versions/1'
    if not folder.is_dir() and args.download:
        import os,kagglehub
        os.environ['KAGGLEHUB_CACHE']=str(ROOT/'data/.kaggle_cache')
        folder=Path(kagglehub.dataset_download('ellipticco/elliptic-data-set/versions/1'))
    found=list(folder.rglob('elliptic_txs_features.csv'))
    labels=list(folder.rglob('elliptic_txs_classes.csv'))
    if len(found)!=1 or len(labels)!=1:
        parser.error('Need official elliptic_txs_features.csv and elliptic_txs_classes.csv; use --download.')
    features=pd.read_csv(found[0],header=None)
    classes=pd.read_csv(labels[0],dtype={'class':str})
    if features.shape!=(203769,167) or len(classes)!=203769 or not {'txId','class'}.issubset(classes):
        raise ValueError('Official version1 column schema differs.')
    if features[0].duplicated().any() or classes.txId.duplicated().any():
        raise ValueError('Transaction identifiers must be unique.')
    local=features.loc[:,list(range(95))].copy()
    local.columns=['txId','time_step']+[f'local_{i:02d}' for i in range(1,94)]
    merged=local.merge(classes,on='txId',how='left',validate='one_to_one')
    if merged['class'].isna().any() or not set(merged['class']).issubset({'1','2','unknown'}):
        raise ValueError('Unknown label encoding or missing labels.')
    known=merged[merged['class'].isin(['1','2'])].copy()
    known['label']=(known['class']=='1').astype(int)
    if len(known)!=46564 or int(known.label.sum())!=4545:
        raise ValueError('Expected official version1 labeled counts; refuse altered/resampled input.')
    known=known.drop(columns=['class']).sort_values(['time_step','txId'],kind='stable')
    if not known.time_step.between(1,49).all():raise ValueError('Unexpected source steps.')
    output=ROOT/'data/elliptic_review_v1';output.mkdir(parents=True,exist_ok=True)
    file=output/'elliptic_local_labeled.csv';known.to_csv(file,index=False)
    counts=known.assign(period=(known.time_step-1)//7).groupby('period').label.agg(['size','sum'])
    counts.to_csv(output/'period_counts.csv')
    manifest=dict(source_url='https://www.kaggle.com/datasets/ellipticco/elliptic-data-set',version=1,
        paper='https://arxiv.org/abs/1908.02591',n_source=len(merged),n_labeled=len(known),
        n_illicit=int(known.label.sum()),unknown_labels_excluded=int((merged['class']=='unknown').sum()),
        predictors=93,excluded=['txId','time_step','72 neighbor aggregate features','graph edges'],
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in found+labels},
        prepared_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        period_rule='floor((provided time_step-1)/7); index units, not seconds',
        selection='published labeled subset; no claim of complete population verification',
        scope='illicit transaction screening; supplied local-feature availability not independently reconstructed',
        protocol_sha256=hashlib.sha256((ROOT/'research_v2/protocol_review_round3.md').read_bytes()).hexdigest())
    (output/'preparation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2));print(counts.to_string());print('PREPARED',str(file),flush=True)


if __name__=='__main__':main()
