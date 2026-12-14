"""CPU-only acceptance setup; never initialize or enumerate CUDA devices."""
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / 'udmot/MOTIP', ROOT / 'udmot/MOTIP/models/ops'):
    sys.path.insert(0, str(path))
import torch

torch.set_num_threads(2)
