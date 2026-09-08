import unittest
from scripts.nested_seven_gpu_producer_v2 import validate_runtime_recipe


class NestedGPUV2Contract(unittest.TestCase):
    def test_runtime_budget_and_modes_fail_closed(self):
        good={'epochs':8,'batch_size':4,'accumulation':2,'warm_epochs':0,'tta':'foreground','normal_flip':'foreground'}
        validate_runtime_recipe(good)
        for key,value in [('epochs',0),('batch_size',0),('accumulation',0),('warm_epochs',-1),('tta','mystery'),('normal_flip',True)]:
            bad=dict(good);bad[key]=value
            with self.assertRaises(ValueError):validate_runtime_recipe(bad)


if __name__=='__main__':unittest.main()
