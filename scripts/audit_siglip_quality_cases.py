"""Review confident quality errors of one completed model, never relabel data."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from src.config import TARGET_COLUMNS
from src.data import split_six_views
from src.paths import build_file_index,resolve_split_dir
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.evaluate_image_candidate import calibration_splits,load_predictions


def main():
    root=Path('data/AIC_data')
    labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id')['fold']
    ids=labels.index[folds.loc[labels.index]==0];y=labels.loc[ids,TARGET_COLUMNS].to_numpy()
    raw=load_predictions('models_siglip2_finetune/oof_image_fold_0.csv',ids)
    p=np.zeros_like(raw);thresholds=np.zeros_like(raw)
    for fit,valid in calibration_splits(y,None):
        a,r,t,_=optimize_quality_blend(y[fit],raw[fit])
        p[valid]=enforce_quality_consistency(raw[valid],a,r);thresholds[valid]=t
    pred=p>=thresholds;selected=[]
    for predicted in [1,0]:
        candidates=np.flatnonzero((pred[:,-1]!=y[:,-1])&(pred[:,-1]==predicted))
        rank=np.argsort(-np.abs(p[candidates,-1]-thresholds[candidates,-1]),kind='stable')
        selected.extend(candidates[rank[:3]])
    index=build_file_index(resolve_split_dir(root,'train'),'.png')
    fig,axes=plt.subplots(len(selected),6,figsize=(15,3*len(selected)),squeeze=False)
    records=[]
    for row,i in enumerate(selected):
        item=ids[i]
        truth=[c.removeprefix('OUTPUT:') for j,c in enumerate(TARGET_COLUMNS[:-1]) if y[i,j]]
        guessed=[c.removeprefix('OUTPUT:') for j,c in enumerate(TARGET_COLUMNS[:-1]) if pred[i,j]]
        with Image.open(index[item]) as image:views=split_six_views(image.convert('RGB'))
        for ax,view in zip(axes[row],views):ax.imshow(view);ax.axis('off')
        axes[row,0].set_title(f'{row+1}: quality {y[i,-1]} -> {int(pred[i,-1])}',fontsize=9)
        axes[row,2].set_title('Truth: '+(', '.join(truth) or 'good'),fontsize=9)
        axes[row,4].set_title('Pred: '+(', '.join(guessed) or 'good'),fontsize=9)
        records.append({'row':row+1,'item_id':item,'quality_true':int(y[i,-1]),
            'quality_pred':int(pred[i,-1]),'defects_true':truth,'defects_pred':guessed,
            'probability':float(p[i,-1]),'threshold':float(thresholds[i,-1])})
    fig.suptitle('Single SigLIP2: 3 highest-margin false-good and false-low validation cases')
    fig.tight_layout(rect=(0,0,1,.98));fig.savefig('reports/siglip_quality_cases.png',dpi=110);plt.close(fig)
    report={'score':competition_score(y,pred),'cases':records,
        'note':'Selected development-fold errors, not a prevalence estimate or independent validation. Labels unchanged.'}
    Path('reports/siglip_quality_cases.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
