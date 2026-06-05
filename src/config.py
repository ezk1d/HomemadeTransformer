import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D_MODEL = 512
NHEAD = 8
NUM_LAYERS = 6
MAX_SEQ_LEN = 512
D_FF = 2048
DROPOUT = 0.15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
BATCH_SIZE = 32
EPOCHS = 20