from pathlib import Path
import tempfile
import unittest
import numpy as np

from scripts.finetune_dinov2_v2 import execution_epochs,final_epoch_metadata,require_fresh_output,optimize_quality_blend


class FineTuneV2Contract(unittest.TestCase):
    def test_final_epoch_metadata_overrides_source_modes_and_records_seed(self):
        value=final_epoch_metadata(43,True,3,3)
        self.assertEqual(value['seed'],43);self.assertEqual(value['actual_training_seed'],43)
        self.assertEqual(value['train_normal_flip_mode'],'foreground')
        self.assertEqual(value['normal_flip_mode'],'foreground')
        self.assertEqual(value['oof_tta_mode'],'none');self.assertEqual(value['image_tta_mode'],'none')
        self.assertEqual(value['threshold_optimizer'],'float64_v2')
        self.assertEqual(value['checkpoint_selection'],'fixed_declared_final_epoch')

    def test_development_role_does_not_claim_oof_lineage(self):
        value=final_epoch_metadata(42,False,3,3)
        self.assertEqual(value['prediction_role'],'development_fold_requires_source_head_lineage')
        self.assertEqual(value['metrics_kind'],'same_fold_tuned_calibration')
        self.assertIs(value['source_head_lineage_validated'],False)

    def test_execution_horizon_and_existing_output_fail_closed(self):
        self.assertEqual(execution_epochs(3),3);self.assertEqual(execution_epochs(3,1),1)
        with tempfile.TemporaryDirectory() as directory:
            existing=Path(directory)/'run';existing.mkdir();(existing/'fold_0.pt').write_bytes(b'old')
            with self.assertRaises(FileExistsError):require_fresh_output(existing)
            require_fresh_output(Path(directory)/'new')

    def test_runner_uses_unclipped_float64_calibration(self):
        y=np.zeros((2,11),dtype=np.int8);y[1,-1]=1
        p=np.zeros((2,11),dtype=np.float64);p[:,0]=[.0006,.0004];p[:,-1]=[.9994,.9996]
        _,_,thresholds,_=optimize_quality_blend(y,p)
        self.assertEqual(thresholds.dtype,np.float64)
        self.assertGreater(thresholds[-1],.999)
        self.assertEqual((p[:,-1]>=thresholds[-1]).tolist(),[False,True])


if __name__=='__main__':unittest.main()
