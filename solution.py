"""Reproduce the CPU price-extraction cascade and make the Stepik CSV."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from avito_price_baseline import NONE, VERTICALS, read_csv, write_answer
from candidates import collect, options_by_occurrence, structured_budget


def tfidf(analyzer, grams, cap, min_df=3):
    return TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=min_df,
                           max_features=cap, sublinear_tf=True, dtype=np.float32)


def logistic(intercept=True):
    return LogisticRegression(solver='liblinear', C=2.0, max_iter=500, fit_intercept=intercept)


def flatten(batches, selected):
    return [candidate for index in selected for candidate in batches[index]]


def by_chat(candidates):
    groups = defaultdict(list)
    for i,c in enumerate(candidates):
        groups[c.chat].append(i)
    return groups


def sparse_features(training, assessed):
    train_context = list(zip(*(c.context for c in training), strict=True))
    assessed_context = list(zip(*(c.context for c in assessed), strict=True))
    specs = [(0,'char',(2,5),100_000,1), (0,'word',(1,2),50_000,1),
             (1,'char',(2,4),25_000,0.6), (2,'char',(2,4),25_000,0.6)]
    tr_blocks, out_blocks = [], []
    for side,analyzer,grams,cap,weight in specs:
        vec = tfidf(analyzer, grams, cap)
        x,y = vec.fit_transform(train_context[side]), vec.transform(assessed_context[side])
        tr_blocks.append(x if weight == 1 else weight*x)
        out_blocks.append(y if weight == 1 else weight*y)
    for field in ('features','range_fields'):
        vec = DictVectorizer(dtype=np.float32)
        tr_blocks.append(vec.fit_transform([getattr(c,field) for c in training]))
        out_blocks.append(vec.transform([getattr(c,field) for c in assessed]))
    return hstack(tr_blocks,format='csr'), hstack(out_blocks,format='csr')


def pairwise_fit(matrix, candidates, labels):
    positive,negative = [],[]
    for ids in by_chat(candidates).values():
        neg = [i for i in ids if not labels[i]]
        for i in ids:
            if labels[i]:
                positive.extend([i]*len(neg))
                negative.extend(neg)
    difference = matrix[positive] - matrix[negative]
    return logistic(False).fit(vstack([difference,-difference],format='csr'),
                               np.repeat([1,0],difference.shape[0]))


def compact_features(x,y,training,assessed):
    vec = DictVectorizer(dtype=np.float32,sparse=False)
    fields = vec.fit_transform([{**c.features,**c.range_fields} for c in training])
    assessed_fields = vec.transform([{**c.features,**c.range_fields} for c in assessed])
    reduction = TruncatedSVD(n_components=64,n_iter=5,random_state=42)
    a = normalize(reduction.fit_transform(x))
    b = normalize(reduction.transform(y))
    return (np.ascontiguousarray(np.hstack([a,0.5*fields]),dtype=np.float64),
            np.ascontiguousarray(np.hstack([b,0.5*assessed_fields]),dtype=np.float64))


class BoundaryModel:
    def __init__(self):
        self.fields = DictVectorizer(dtype=np.float32)
        self.text = tfidf('char',(2,4),25_000,min_df=2)

    def design(self, options, fitting=False):
        fields = [o.features() for o in options]
        text = [f'{o.left} начало_цены {o.text} конец_цены {o.right}'.casefold() for o in options]
        if fitting:
            return hstack([self.fields.fit_transform(fields),self.text.fit_transform(text)],format='csr')
        return hstack([self.fields.transform(fields),self.text.transform(text)],format='csr')

    def fit(self, examples, labels):
        self.classifier = logistic().fit(self.design(examples,fitting=True),labels)
        return self

    def choose(self, options):
        if len(options) == 1:
            return options[0].text
        return options[int(np.argmax(self.classifier.decision_function(self.design(options))))].text


def fit_boundary(rows, options, selected):
    examples,labels = [],[]
    for i in selected:
        target = rows[i]['target']
        if target == NONE:
            continue
        for group in options[i].values():
            exact = [o.text == target for o in group]
            if any(exact) and not all(exact):
                examples.extend(group)
                labels.extend(exact)
    return BoundaryModel().fit(examples,labels)


def stage(training, assessed, boundary, rows, batches, options, selected):
    x,y = sparse_features(training,assessed)
    labels = np.asarray([c.exact for c in training])
    main_points = logistic().fit(x,labels).predict_proba(y)[:,1]
    main_ranks = pairwise_fit(x,training,labels).decision_function(y)
    a,b = compact_features(x,y,training,assessed)
    rescue_ranks = SVC(C=2.0,kernel='rbf',gamma='scale',cache_size=512).fit(a,labels).decision_function(b)
    groups = by_chat(assessed)
    records = {}
    for i in selected:
        if i not in groups:
            records[i] = None
            continue
        ids = groups[i]
        main = max(ids,key=lambda j:main_ranks[j])
        rescue = max(ids,key=lambda j:rescue_ranks[j])
        limits = structured_budget(rows[i])
        picked = []
        for j in (main,rescue):
            candidate = assessed[j]
            if limits and candidate.surface in limits:
                lo,hi = limits
                text = hi if candidate.surface == lo and any(c.surface == hi for c in batches[i]) else candidate.surface
            else:
                text = boundary.choose(options[i][candidate.occurrence])
            picked.append(text)
        records[i] = (float(main_points[main]),assessed[main].surface,picked[0],
                      float(rescue_ranks[rescue]),picked[1])
    return records


def stats(rows,predictions):
    result = {}
    for vertical in VERTICALS:
        pairs = [(r['target'],p) for r,p in zip(rows,predictions,strict=True) if r['vertical'] == vertical]
        c = sum(t == p != NONE for t,p in pairs)
        p = sum(p != NONE for _,p in pairs)
        t = sum(t != NONE for t,_ in pairs)
        result[vertical] = {'f1':2*c/(p+t) if p+t else 0.0, 'exact':c, 'predicted_price':p, 'gold_price':t}
    return {'macro_f1':sum(v['f1'] for v in result.values())/len(VERTICALS),'verticals':result}


def main_thresholds(rows, records):
    result = {}
    for vertical in VERTICALS:
        total = sum(r['vertical'] == vertical and r['target'] != NONE for r in rows)
        histogram = {}
        for i,row in enumerate(rows):
            rec = records[i]
            if row['vertical'] == vertical and rec is not None:
                histogram.setdefault(rec[0],Counter()).update(predicted=1,correct=int(rec[1] == row['target']))
        p=c=0
        best,threshold=0.0,None
        for score,counts in sorted(histogram.items(),reverse=True):
            p += counts['predicted']
            c += counts['correct']
            f1 = 2*c/(total+p)
            if f1 > best:
                best,threshold=f1,score
        result[vertical]=threshold
    return result


def primary(rows,records,thresholds):
    result = []
    for i,row in enumerate(rows):
        rec,threshold = records[i],thresholds[row['vertical']]
        result.append(rec[2] if rec and threshold is not None and rec[0] >= threshold else NONE)
    return result


def rescue_thresholds(rows,baseline,records):
    result = {}
    for vertical in VERTICALS:
        ids = [i for i,r in enumerate(rows) if r['vertical'] == vertical]
        p = sum(baseline[i] != NONE for i in ids)
        t = sum(rows[i]['target'] != NONE for i in ids)
        c = sum(baseline[i] == rows[i]['target'] != NONE for i in ids)
        best = 2*c/(p+t) if p+t else 0.0
        threshold = None
        bins = defaultdict(list)
        for i in ids:
            rec = records[i]
            if baseline[i] == NONE and rec:
                bins[rec[3]].append(rec[4] == rows[i]['target'])
        for score,group in sorted(bins.items(),reverse=True):
            p += len(group)
            c += sum(group)
            if 2*c/(p+t) > best:
                best,threshold = 2*c/(p+t),score
        result[vertical]=threshold
    return result


def rescue(rows,baseline,records,thresholds):
    result = baseline.copy()
    for i,row in enumerate(rows):
        rec,threshold = records[i],thresholds[row['vertical']]
        if result[i] == NONE and rec and threshold is not None and rec[3] >= threshold:
            result[i] = rec[4]
    return result


def fit_and_predict(train,val,test):
    train_candidates,val_candidates,test_candidates = map(collect,(train,val,test))
    train_options = options_by_occurrence(train,train_candidates)
    indices = np.arange(len(train))
    strata = [f"{r['vertical']}/{r['target'] != NONE}" for r in train]
    groups = [r['chat_id'] for r in train]
    folds = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    oof = {}
    for n,(tr,held) in enumerate(folds.split(train,strata,groups),start=1):
        start = perf_counter()
        assert {groups[i] for i in tr}.isdisjoint(groups[i] for i in held)
        boundary = fit_boundary(train,train_options,tr)
        scored = stage(flatten(train_candidates,tr),flatten(train_candidates,held),boundary,
                       train,train_candidates,train_options,held)
        assert not oof.keys() & scored.keys()
        oof.update(scored)
        print(f"Калибровка {n}/5 · {perf_counter()-start:.1f} с",flush=True)
    assert len(oof) == len(train)
    main = main_thresholds(train,oof)
    second = rescue_thresholds(train,primary(train,oof,main),oof)
    print("Пороги первого и второго проходов",main,second,flush=True)

    # Assess val and test in one fit while keeping their chat positions distinct.
    rows = val+test
    test_offset = len(val)
    for batch in test_candidates:
        for candidate in batch:
            candidate.chat += test_offset
    batches = val_candidates+test_candidates
    ids = range(len(rows))
    records = stage(flatten(train_candidates,indices),flatten(batches,ids),
                    fit_boundary(train,train_options,indices),rows,batches,
                    options_by_occurrence(rows,batches),ids)
    baseline = primary(rows,records,main)
    predictions = rescue(rows,baseline,records,second)
    report = {'first_pass':stats(val,baseline[:test_offset]),'cascade':stats(val,predictions[:test_offset]),
              'thresholds':{'first_pass':main,'rbf':second},'sizes':{'train':len(train),'val':len(val),'test':len(test)}}
    return predictions[test_offset:], report


def run(data_dir, output_dir):
    csv.field_size_limit(sys.maxsize)
    train = read_csv(data_dir/'train.csv',True,unique_ids=False)
    val = read_csv(data_dir/'val.csv',True)
    test = read_csv(data_dir/'test.csv',False)
    id_sets = [{r['chat_id'] for r in rows} for rows in (train,val,test)]
    if not id_sets[0].isdisjoint(id_sets[1]|id_sets[2]) or not id_sets[1].isdisjoint(id_sets[2]):
        raise ValueError('Пересечение chat_id между обучением, валидацией и тестом.')
    output_dir.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        preds,report = fit_and_predict(train,val,test)
    write_answer(output_dir/'answer.csv',test,preds)
    (output_dir/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f"Macro-F1: {report['cascade']['macro_f1']:.6f}",flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('output'))
    args = parser.parse_args()
    run(args.data_dir,args.output_dir)
