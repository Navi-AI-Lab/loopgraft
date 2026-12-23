"""Run on CPU, against this checkout rather than an installed loopgraft."""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

torch.set_num_threads(4)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
