import os
import numpy as np

from board import encode_planes, NUM_PLANES, BOARD_SIZE

WEIGHTS_PATH = os.getenv("NET_WEIGHTS", "net_weights.pt")
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except Exception:
    TORCH_OK = False


if TORCH_OK:

    class PolicyNet(nn.Module):
        def __init__(self, planes=NUM_PLANES, ch=32):
            super().__init__()
            self.conv1 = nn.Conv2d(planes, ch, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
            self.policy = nn.Conv2d(ch, 1, kernel_size=1)
            self.act = nn.ReLU()

        def forward(self, x):
            x = self.act(self.conv1(x))
            x = self.act(self.conv2(x))
            x = self.act(self.conv3(x))
            x = self.policy(x)
            return x.view(x.size(0), NUM_CELLS)


def cell_index(x, y):
    return x * BOARD_SIZE + y


class NeuralPolicy:
    def __init__(self, path=WEIGHTS_PATH):
        self.available = False
        self.model = None
        if TORCH_OK and os.path.exists(path):
            self.model = PolicyNet()
            self.model.load_state_dict(torch.load(path, map_location="cpu"))
            self.model.eval()
            self.available = True

    def logits(self, board, my_color, stones_required):
        planes = encode_planes(board, my_color, stones_required)
        with torch.no_grad():
            t = torch.from_numpy(planes).unsqueeze(0)
            out = self.model(t)[0].numpy()
        return out

    def policy(self, board, my_color, cand, stones_required=2):
        # softmax sobre las candidatas legales
        logits = self.logits(board, my_color, stones_required)
        idx = [cell_index(x, y) for (x, y) in cand]
        sub = logits[idx]
        sub = sub - sub.max()
        w = np.exp(sub)
        s = w.sum()
        if s <= 0:
            return [1.0 / len(cand)] * len(cand)
        return (w / s).tolist()
