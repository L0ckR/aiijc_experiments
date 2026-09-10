from scripts.diagnose_dino_quality_wholecohort import confusion

def test_counts_and_denominators():
    r=confusion([1,1,1,0,0],[1,1,0,1,0])
    assert r==dict(tp=2,fp=1,fn=1,tn=1,precision=2/3,recall=2/3)
def test_no_positive_predictions_precision_unavailable():
    r=confusion([1,0],[0,0]);assert r['precision'] is None and r['recall']==0 and r['fn']==1 and r['tn']==1
