"""Standard-library integrity and subset helpers for the existing Colab bundle."""
import csv, hashlib, json
from pathlib import Path

BACKBONE = 'vit_so400m_patch16_siglip_384.v2_webli'
REVISION = '5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'
URL = 'https://rndml-team-xr.obs.ru-moscow-1.hc.sbercloud.ru/mazurov/AIC_data.tar'

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def verify_bundle(root):
    root=Path(root); m=json.loads((root/'bundle_manifest.json').read_text())
    if (m['training_folds'], m['validation_fold'], m['training_rows'], m['validation_rows'], m['full_refit']) != ([1,2],0,5961,3003,False):
        raise ValueError('Unexpected original experiment split')
    for name, sha in m['sha256'].items():
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()) or digest(path)!=sha:
            raise ValueError('Bundle hash mismatch: '+name)
    return m

def select_subset(root, count=2, expected=(8964,5961,3003)):
    root=Path(root)
    with (root/'data/AIC_data/train.csv').open() as f: rows=list(csv.DictReader(f))
    with (root/'models/folds.csv').open() as f: folds=list(csv.DictReader(f))
    ids=[r['item_id'] for r in rows]; fmap={r['item_id']:int(r['fold']) for r in folds}
    if len(ids)!=len(set(ids)) or len(fmap)!=len(folds) or set(ids)!=set(fmap):
        raise ValueError('Duplicate/missing split IDs')
    if not set(fmap.values()) <= {0,1,2}: raise ValueError('Invalid fold')
    train=[i for i in ids if fmap[i]!=0]; valid=[i for i in ids if fmap[i]==0]
    if (len(ids),len(train),len(valid))!=expected or not 1<=count<=len(train):
        raise ValueError('Unexpected row counts')
    entries=json.loads((root/'png_ranges.json').read_text()); byid={r['id']:r for r in entries}
    if len(byid)!=len(entries) or set(byid)!=set(ids):raise ValueError('PNG manifest IDs mismatch')
    for r in entries:
        if len(r['sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['sha256']) or r['size']<=0 or r['offset']<0:
            raise ValueError('Invalid PNG range/hash')
    chosen=train[:count]
    assert not set(chosen)&set(valid)
    return chosen, entries

def claim(root):
    """Exclusive durable claim; stale claims also require human inspection."""
    return (Path(root)/'job.pid').open('x')
