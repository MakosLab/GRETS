"""Command-line training script for GRETS on Transition1x organic reactions."""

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
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from .dataset import ReactionTSDataset
from .models import GenerateTS
from .training import train_one_epoch, validate_one_epoch, finetune_energy_head
from .evaluate import evaluate, save_all_xyz
from .utils import _cuda_sync, kabsch_align_and_rmsd

print("Starting")
t_py_start = time.time()

