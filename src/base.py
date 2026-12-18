from pathlib import Path
import csv, json, os, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
DATA = Path(os.environ.get('MH_ROOT', ROOT / 'data'))
TASKS = ['lift','can','square']
LEVELS = ['worse','okay','better']
X = ['delta1','delta3','amplitude','low','frequency']
SEEDS = range(5)

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify():
    for line in (ROOT/'freeze.sha256').read_text().splitlines():
        sha,name = line.split()
        check(digest(ROOT/name)==sha, name+' differs from freeze')

def read(name, folder=OUT):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def save(name,rows):
    check(len(rows)>0,name+' empty')
    path=OUT/(name+'.csv')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def index(rows):
    d={(r['task'],r['demo']):r for r in rows}
    check(len(d)==len(rows),'duplicate key')
    return d

def labels():
    return index(read('train_labels'))

def features(task):
    rows=read('features')
    check(len(index(rows))==810,'unexpected sample size')
    return [r for r in rows if r['task']==task]

def arrays(rows):
    return np.array([[float(r[k]) for k in X] for r in rows]),np.log([float(r['T']) for r in rows])

def identities(rows):
    ref=labels()
    records=[ref[r['task'],r['demo']] for r in rows]
    return (np.array([LEVELS.index(r['level']) for r in records]),
            np.array([int(r['operator'][-1]) for r in records]))

def stats(x):
    return float(np.mean(x)),float(np.std(x,ddof=1))
