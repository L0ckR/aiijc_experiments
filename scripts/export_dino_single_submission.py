"""Export cached DINO fold1 predictions using the checkpoint's own calibration."""
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.metrics import enforce_quality_consistency
from src.paths import build_file_index,resolve_split_dir

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    out=Path('experiments/dino/reports/20260907_dino_only_submission_r01')
    config=json.loads((out/'config.json').read_text())
    dest=out/'submission_dino_only.csv'
    if dest.exists():raise FileExistsError(dest)
    checkpoint=config['checkpoint']; saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    source=config['probabilities']; recorded=json.loads(Path(config['inference_result']).read_text())
    assert saved['fold']==1
    assert sha(checkpoint)==next(r['checkpoint_sha256'] for r in recorded['held_preflight'] if r['fold']==1)
    assert sha(source)==recorded['output_sha256'][Path(source).name]
    frame=pd.read_csv(source,dtype={'item_id':str})
    assert frame.columns.tolist()==['item_id']+['p_'+c for c in TARGET_COLUMNS]
    expected=set(build_file_index(resolve_split_dir(Path('data/AIC_data'),'test'),'.png'))
    assert frame.item_id.is_unique and set(frame.item_id)==expected and len(frame)==669
    p=frame[['p_'+c for c in TARGET_COLUMNS]].to_numpy(np.float32)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    thresholds=np.asarray(saved['thresholds']); assert thresholds.shape==(11,)
    adjusted=enforce_quality_consistency(p,float(saved['quality_alpha']),saved['quality_rule'])
    binary=(adjusted>=thresholds).astype(np.int8)
    submission=pd.DataFrame(binary,columns=SUBMISSION_COLUMNS);submission.insert(0,'item_id',frame.item_id)
    submission.to_csv(dest,index=False)
    result={'rows':len(frame),'fold':1,'checkpoint':checkpoint,'checkpoint_sha256':sha(checkpoint),'probabilities_sha256':sha(source),'submission_sha256':sha(dest),'quality_alpha':float(saved['quality_alpha']),'quality_rule':saved['quality_rule'],'thresholds':thresholds.tolist(),'calibration':'unchanged saved DINO fold1 calibration; no SigLIP or external CatBoost predictions','local_score_claim':None,'leaderboard_score':None,'finished_at':datetime.now(timezone.utc).isoformat()}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    card=json.loads((out/'experiment.json').read_text());card.update(state='historical',execution_status='completed',updated_at=result['finished_at'],decision='Requested DINO-only CSV exported; hashes/schema/test IDs validated')
    card['artifacts']={'config':str(out/'config.json'),'command':str(out/'command.txt'),'results':str(out/'results.json'),'submission':str(dest)}
    (out/'experiment.json').write_text(json.dumps(card,indent=2)+'\n')
    print(str(dest),flush=True)

if __name__=='__main__':main()
