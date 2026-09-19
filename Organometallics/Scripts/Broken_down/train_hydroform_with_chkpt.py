"""Command-line training script for GRETS organometallic reactions"""

import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Subset, ConcatDataset
from torch_geometric.loader import DataLoader

from .dataset import ReactionTSDataset
from .models import GenerateTS
from .training import train_one_epoch, validate_one_epoch
from .evaluate import evaluate, evaluate_with_timing, evaluate_with_details, save_all_xyz

print("Starting")
t_py_start = time.time()
#Creates output directories, names can be changed with in line commands
os.makedirs('Pred_xyz', exist_ok=True)
os.makedirs('Pred', exist_ok=True)
