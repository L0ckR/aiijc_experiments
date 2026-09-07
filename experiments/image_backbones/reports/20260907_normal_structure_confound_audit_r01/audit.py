"""Descriptive occupancy sensitivity audit; no classification or feature selection."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).parent
SOURCE = Path('experiments/image_backbones/reports/20260907_normal_structure_diagnostic_r01/features.csv')
d = pd.read_csv(SOURCE)
existing = ['render_gradient1_mean','render_gradient2_mean','render_gradient4_mean',
            'local_k8_roughness_mean','local_k24_roughness_mean','local_k64_roughness_mean']
occupancy = ['normal_s4_foreground_fraction_mean6','normal_s4_foreground_fraction_std6']
features = [c for c in d if c.startswith('normal_')]
assert len(features) == 66 and d.item_id.is_unique
cases = json.loads(Path('experiments/image_backbones/reports/20260907_normal_structure_diagnostic_r01/config.json').read_text())['case_ids']

def smd(a,b):
    scale=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
    return float((a.mean()-b.mean())/scale) if scale>1e-12 else 0.

records=[]
for subset, frame in [('all100',d),('exclude_four_targeted',d[~d.item_id.isin(cases)])]:
    for control, cols in [('existing6',existing),('existing6_plus_occupancy2',existing+occupancy)]:
        x=frame[cols].to_numpy(float)
        x=(x-x.mean(0))/np.maximum(x.std(0),1e-12)
        x=np.column_stack([np.ones(len(x)),x])
        y=frame[features].to_numpy(float)
        residual=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        for j,name in enumerate(features):
            row={'subset':subset,'rows':len(frame),'controls':control,'feature':name}
            for first,second in [('noisy','other'),('quality','lowpoly')]:
                a=residual[frame.stratum.to_numpy()==first,j]
                b=residual[frame.stratum.to_numpy()==second,j]
                row[f'{first}_vs_{second}_residual_smd']=smd(a,b)
            records.append(row)
result={'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'density_foreground_correlation':float(d[['normal_s4_high_residual_density_mean6',occupancy[0]]].corr().iloc[0,1]),
        'records':records,'limitations':'Same-sample descriptive residuals, not cross-validated utility; targeted-case removal is a sensitivity analysis, not independent validation. All66 features retained. No model or F1.'}
(OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
pd.DataFrame(records).to_csv(OUT/'all_features.csv',index=False)
print(pd.DataFrame(records).query("subset == 'all100' and feature in ['normal_s4_high_residual_density_mean6','normal_s4_residual_lag1_coherence_mean6','normal_s4_high_residual_largest_component_mean6']").to_string(index=False))
