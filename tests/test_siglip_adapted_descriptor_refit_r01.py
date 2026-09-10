import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.train_siglip_adapted_descriptor_refit_r01 import (
    check_stage, loadadapt, sha, validate_audit, validate_original_kd,
    verify_bound_artifacts,
)
from src.nested_seven_contract import ids_sha256
from src.precision_contract import training_precision_contract


def save(path, value):
    path.write_text(json.dumps(value))
    return str(path)


class RefitContracts(unittest.TestCase):
    def audit_fixture(self, root):
        runs = [dict(arm=a, seed=s, checkpoint=f'{a}_{s}.pt', checkpoint_sha256=f'{a}_{s}')
                for s in (42, 43) for a in ('head', 'last4')]
        producer = root / 'producer.json'
        save(producer, dict(status='completed', fits=4, config_sha256='pc',
                            source_sha256='ps', training_runs=runs))
        audit = root / 'audit.json'
        save(audit, dict(status='passed', all_four_full_raw_exact=True, all_four_binary_exact=True))
        ac = root / 'audit_config.json'
        save(ac, dict(producer_results_sha256=sha(producer), producer_config_sha256='pc',
                      producer_source_sha256='ps', checkpoint_sha256={
                          f'o0_{r["arm"]}_seed{r["seed"]}': r['checkpoint_sha256'] for r in runs}))
        return dict(gpu_independent_audit_results=str(audit), gpu_independent_audit_config=str(ac),
                    gpu_continuation_results=str(producer),
                    last4_checkpoints={str(s): f'last4_{s}.pt' for s in (42, 43)},
                    last4_checkpoint_sha256={str(s): f'last4_{s}' for s in (42, 43)})

    def test_actual_audit_schema_accepts_no_fits_field(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.audit_fixture(Path(d))
            validate_audit(cfg)
            save(Path(cfg['gpu_independent_audit_results']), dict(status='passed', all_four_full_raw_exact=False, all_four_binary_exact=True))
            with self.assertRaisesRegex(ValueError, 'GPU audit completion'):
                validate_audit(cfg)

    def test_swapped_seed_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.audit_fixture(Path(d))
            cfg['last4_checkpoint_sha256']['42'] = 'last4_43'
            with self.assertRaisesRegex(ValueError, 'same-seed'):
                validate_audit(cfg)

    def test_changed_producer_breaks_audit_binding(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.audit_fixture(Path(d))
            p = Path(cfg['gpu_continuation_results'])
            p.write_text(p.read_text() + ' ')
            with self.assertRaisesRegex(ValueError, 'audit producer binding'):
                validate_audit(cfg)

    def test_completion_requires_exact_extraction_config(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.audit_fixture(root)
            cfg.update(adapted_cache_completion={}, adapted_caches={}, adapted_ids={}, extraction_configs={})
            for seed in ('42', '43'):
                out = root / seed
                out.mkdir()
                desc, ids = out / 'descriptors.npy', out / 'ids.csv'
                desc.write_bytes(b'fixture payload: shape is checked separately by loader')
                ids.write_text('fixture IDs')
                xp = root / f'extract_{seed}.json'
                save(xp, dict(seed=int(seed), output=str(out), checkpoint_sha256=f'last4_{seed}',
                              parent_config_sha256='pc', independent_audit_results_sha256=sha(cfg['gpu_independent_audit_results']),
                              independent_audit_config_sha256=sha(cfg['gpu_independent_audit_config'])))
                cp = out / 'complete.json'
                save(cp, dict(status='completed', rows=8964, shape=[8964, 6, 2304], dtype='float16',
                              seed=int(seed), checkpoint_sha256=f'last4_{seed}', config_sha256=sha(xp),
                              precision_contract=training_precision_contract(), descriptors_sha256=sha(desc), ids_sha256=sha(ids)))
                cfg['adapted_cache_completion'][seed] = dict(path=str(cp), sha256=sha(cp))
                cfg['adapted_caches'][seed], cfg['adapted_ids'][seed] = str(desc), str(ids)
                cfg['extraction_configs'][seed] = str(xp)
            verify_bound_artifacts(cfg)
            xp = Path(cfg['extraction_configs']['42'])
            xp.write_text(xp.read_text() + ' ')
            with self.assertRaisesRegex(ValueError, 'extraction config/precision'):
                verify_bound_artifacts(cfg)

    def test_original_kd_accepts_actual_lineage_and_rejects_wrong_init(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p, init, order = [root / x for x in ('checkpoint', 'init', 'order')]
            for path in (p, init, order):
                path.write_text(path.name)
            dev, cal, held = ['a', 'b'], ['c'], ['d']
            meta = dict(outer=0, seed=42, arm='stack7_kd', updates=40,
                        training_ids_sha256=ids_sha256(dev), calibration_ids_sha256=ids_sha256(cal),
                        held_ids_sha256=ids_sha256(held), geometry_fit_ids_sha256=ids_sha256(dev),
                        initial_sha256=sha(init), orders_sha256=sha(order))
            ck = dict(meta, epochs=40, training_ids=dev, calibration_ids=cal, held_ids=held,
                      config_sha256='c', teacher_inputs_sha256='t', teacher_meta_in_sample_on_dev=True)
            rec = dict(meta, checkpoint=str(p), checkpoint_sha256=sha(p))
            cfg = dict(old_config_sha256='c', teacher_sha256='t', parent_sha256={'42': sha(p)},
                       initial={'o0_seed42': str(init)}, orders={'o0_seed42': str(order)})
            validate_original_kd(rec, ck, p, dev, cal, held, 42, cfg)
            init.write_text('another initialization')
            with self.assertRaisesRegex(ValueError, 'actual original init/order'):
                validate_original_kd(rec, ck, p, dev, cal, held, 42, cfg)

    def test_loader_rejects_duplicate_ids_before_indexing(self):
        with tempfile.TemporaryDirectory() as d:
            ids = Path(d) / 'ids.csv'
            ids.write_text('item_id\n' + '\n'.join(['x'] * 8964) + '\n')
            # Broadcast view avoids allocating a 248MB fixture; invalid IDs must fail before rows are read.
            array = np.broadcast_to(np.zeros((1, 6, 2304), np.float16), (8964, 6, 2304))
            with patch('scripts.train_siglip_adapted_descriptor_refit_r01.np.load', return_value=array):
                with self.assertRaisesRegex(ValueError, 'adapted cache contract'):
                    loadadapt('unused.npy', ids, ['x'], ['x'] * 8964)

    def test_frozen_stage_detects_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'model'
            p.write_text('before')
            pins = {str(p): sha(p)}
            check_stage(pins)
            p.write_text('after')
            with self.assertRaisesRegex(ValueError, 'staged artifact changed'):
                check_stage(pins)


if __name__ == '__main__':
    unittest.main()
