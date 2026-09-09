"""Apply the frozen full-data stack7 meta model to seven full-refit test sources."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import SUBMISSION_COLUMNS
from src.nested_seven_contract import SOURCES
from scripts.build_refit_seven_meta import load_source_package, predict_meta

def digest(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config", required=True, type=Path); a=ap.parse_args()
    c=json.loads(a.config.read_text()); out=Path(c["output"])
    if out.exists(): raise FileExistsError(out)
    for p,h in c["input_sha256"].items():
        if digest(p)!=h: raise ValueError("pinned input changed: "+p)
    if c.get("sources") != list(SOURCES): raise ValueError("source order differs from validated stack")
    template=Path(c["template"]); t=pd.read_csv(template,dtype={"item_id":str})
    if t.columns.tolist()!=["item_id",*SUBMISSION_COLUMNS] or t.item_id.duplicated().any(): raise ValueError("template contract mismatch")
    ids=t.item_id.tolist(); spec=c["test_package"]
    parts=load_source_package(spec["path"],spec["ids_key"],spec["source_keys"],ids)
    artifact=joblib.load(c["meta"])
    if artifact.get("schema")!="stack7_same_label_meta_v1" or artifact.get("sources")!=list(SOURCES): raise ValueError("meta contract mismatch")
    raw=predict_meta(artifact["models"],parts)
    binary=apply_block_calibration_v2(raw,raw[:,:10],artifact["calibration"])
    frame=pd.DataFrame(binary,columns=SUBMISSION_COLUMNS); frame.insert(0,"item_id",ids)
    out.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(out,index=False)
    check=pd.read_csv(out,dtype={"item_id":str})
    if check.item_id.tolist()!=ids or not np.array_equal(check[SUBMISSION_COLUMNS].to_numpy(),binary): raise ValueError("CSV replay failed")
    raw_path=Path(c["raw_output"]); np.savez_compressed(raw_path,test_item_id=np.asarray(ids,dtype=str),source_probabilities=parts,test_raw=raw,test_binary=binary)
    metadata=Path(c["export_metadata"])
    metadata.write_text(json.dumps({"rows":len(ids),"submission_sha256":digest(out),"raw_sha256":digest(raw_path),
                                    "meta_sha256":digest(c["meta"]),"test_package_sha256":digest(spec["path"]),
                                    "calibration":artifact["calibration"]},indent=2)+"\n")
if __name__=="__main__": main()
