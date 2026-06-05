# GPU initialization for the SEAS cluster.
# A shared MPS daemon on the node blocks CUDA for other users. Clearing these
# environment variables before importing torch restores direct GPU access.
# Import this module before importing torch in any cluster script:
#     import src.gpu_setup
#     import torch

import os

os.environ["CUDA_MPS_PIPE_DIRECTORY"] = ""
os.environ["CUDA_MPS_LOG_DIRECTORY"] = ""
