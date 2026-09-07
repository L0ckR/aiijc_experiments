"""Run the existing frozen-head screen with a strict two-thread CPU cap."""
import os
import runpy
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

original_set_num_threads = torch.set_num_threads
torch.set_num_threads = lambda count: original_set_num_threads(min(count, 2))
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
runpy.run_path(str(Path(__file__).with_name("screen_feature_ideas.py")), run_name="__main__")
