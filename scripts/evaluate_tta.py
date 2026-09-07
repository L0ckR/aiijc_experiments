"""Paired TTA ablation on one saved model's validation fold."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.config import TARGET_COLUMNS
from src.data import MultiViewDataset
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from src.model import MultiViewNet
from src.paths import build_file_index, resolve_data_root, resolve_split_dir
from scripts.predict import infer
from scripts.experiment_paths import model_default, model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',default='data/AIC_data')
    parser.add_argument('--models',default=model_default('models_runB'))
    parser.add_argument('--fold',type=int,default=0)
    args=parser.parse_args()
    root,models=resolve_data_root(args.data),model_path(args.models)
    labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv(models/'folds.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold']
    valid=folds.eq(args.fold)
    frame=labels.loc[valid].reset_index()
    saved=torch.load(models/f'fold_{args.fold}.pt',map_location='cpu',weights_only=False)
    geometry=pd.read_csv(root/'train_features.csv',dtype={'item_id':str})[['item_id',*saved['feature_names']]]
    dataset=MultiViewDataset(frame,build_file_index(resolve_split_dir(root,'train'),'.png'),geometry,saved['image_size'],False)
    dataset.geometry=(dataset.geometry-saved['geometry_mean'])/saved['geometry_std']
    loader=DataLoader(dataset,batch_size=4,num_workers=2,pin_memory=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=MultiViewNet(len(saved['feature_names']),len(TARGET_COLUMNS),saved['backbone'],pretrained=False).to(device,memory_format=torch.channels_last)
    model.load_state_dict(saved['model']);model.eval()
    print(f'Inferring {len(frame)} validation objects, fold {args.fold}, without TTA',flush=True)
    probability=infer(model,loader,device,tta=False)
    output=pd.DataFrame(probability,columns=[f'p_{c}' for c in TARGET_COLUMNS])
    output.insert(0,'item_id',frame.item_id)
    output.to_csv(models/f'oof_no_tta_fold_{args.fold}.csv',index=False)
    old=pd.read_csv(models/'oof_image.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index]
    columns=[f'p_{c}' for c in TARGET_COLUMNS]
    y=labels[TARGET_COLUMNS].to_numpy()
    alpha,rule,threshold,_=optimize_quality_blend(y[~valid],old.loc[~valid,columns].to_numpy())
    result={'fold':args.fold,'rows':len(frame),'note':'One-fold ablation, checkpoint selected on this fold. Not an independent generalization estimate.'}
    for name,p in [('tta',old.loc[valid,columns].to_numpy()),('no_tta',probability)]:
        _,_,_,fitted=optimize_quality_blend(y[valid],p)
        fixed=competition_score(y[valid],enforce_quality_consistency(p,alpha,rule)>=threshold)
        result[name]={'fold_fitted_calibration':fitted,'other_folds_tta_calibration':fixed}
    path=models/f'tta_ablation_fold_{args.fold}.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
