import unittest
import numpy as np
import pandas as pd
from src.config import SUBMISSION_COLUMNS
from scripts.export_full_refit_pair import validate_submission


class FullRefitSubmissionTest(unittest.TestCase):
    def test_required_abstract_binary_and_coverage(self):
        frame=pd.DataFrame(np.zeros((2,11),dtype=int),columns=SUBMISSION_COLUMNS)
        frame.insert(0,'item_id',['a','b']);validate_submission(frame,['a','b'])
        with self.assertRaises(ValueError):validate_submission(frame.drop(columns='abstract'),['a','b'])
        with self.assertRaises(ValueError):validate_submission(frame,['a','c'])
        frame['quality']=frame['quality'].astype(float)
        frame.loc[0,'quality']=.5
        with self.assertRaises(ValueError):validate_submission(frame,['a','b'])
