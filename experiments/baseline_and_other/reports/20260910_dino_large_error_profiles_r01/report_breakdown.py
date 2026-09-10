"""Build report-only tables from the completed read-only results; does not recompute predictions."""
import json
from pathlib import Path
from src.config import TARGET_COLUMNS
ROOT=Path('experiments/baseline_and_other/reports/20260910_dino_large_error_profiles_r01')
def main():
 r=json.loads((ROOT/'output/results.json').read_text()); out={'source_results':'output/results.json','pairs':{}}
 for pair,x in r['pairs'].items():
  transition=x['good_quality_fn_transition']; qfp=x['quality_fp_by_cardinality']; old_fp=sum(v['old_quality_fp'] for v in qfp);new_fp=sum(v['large_quality_fp'] for v in qfp)
  old_tp=transition['both_correct']+transition['lost_good_fn'];new_tp=transition['both_correct']+transition['rescued_good_fn'];good=transition['good_support']
  profile={v['defect_profile_bits']:v for v in x['exact_true_defect_profiles']}; single={}
  for j,name in enumerate(TARGET_COLUMNS[:10]):
   bits=['0']*10;bits[j]='1';v=profile.get(''.join(bits),{'support':0,'old_quality_fp':0,'large_quality_fp':0})
   single[name]={'support':v['support'],'old_quality_fp':v['old_quality_fp'],'large_quality_fp':v['large_quality_fp']}
  out['pairs'][pair]={'quality':{'support_good':good,'old_tp':old_tp,'new_tp':new_tp,'old_fp':old_fp,'new_fp':new_fp,'old_precision':old_tp/(old_tp+old_fp),'new_precision':new_tp/(new_tp+new_fp),'old_recall':old_tp/good,'new_recall':new_tp/good},'singleton_quality_fp_by_defect':single}
 (ROOT/'report_breakdown.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
