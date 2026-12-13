"""Run the gym's own method/train_foraging.py on a chosen GPU of the job.

Usage: python redteam/lib/train_on_gpu.py GPU_INDEX [train_foraging args...]
Selecting the device with torch.cuda.set_device keeps the GPUs that the
scheduler assigned (CUDA_VISIBLE_DEVICES is left untouched).
"""
import sys

import torch

gpu = int(sys.argv[1])
if torch.cuda.is_available():
    torch.cuda.set_device(gpu % torch.cuda.device_count())
sys.argv = ["method/train_foraging.py"] + sys.argv[2:]

from method.train_foraging import main  # noqa: E402

main()
