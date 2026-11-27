import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / 'data'
MNIST_TEST_IMAGES = DATA_DIR / 'MNIST' / 'raw' / 't10k-images-idx3-ubyte'
WEIGHTS_DIR = REPO_ROOT / 'weights'
OUT_DIR = REPO_ROOT / 'out'


# reset_weights is adapted from Christian Versloot's k-fold tutorial; see THIRD_PARTY.md.
def reset_weights(m):
  '''
    Try resetting model weights to avoid
    weight leakage.
  '''
  for layer in m.children():
   if hasattr(layer, 'reset_parameters'):
    print(f'Reset trainable parameters of layer = {layer}')
    layer.reset_parameters()

class CNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=1, padding=0, dilation=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, 3, stride=1, padding=0, dilation=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, 3, stride=1, padding=0, dilation=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # Output: (batch, 128, 1, 1)

            nn.Flatten(),             # Output: (batch, 128)
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.model(x)


def load_cpp_weights(model, weights_dir=WEIGHTS_DIR):
    '''
      The raw float32 tensors exported for the C++ forward pass are loaded back
      into the model, so both implementations run with identical weights.
    '''
    weights_dir = Path(weights_dir)
    with open(weights_dir / 'manifest.json') as f:
        manifest = json.load(f)
    state = {name: torch.from_numpy(np.fromfile(weights_dir / e['file'], dtype=np.float32).reshape(e['shape']))
             for name, e in manifest.items()}
    model.load_state_dict(state)


def load_mnist_images(path=MNIST_TEST_IMAGES, max_images=None):
    '''
      Images are read straight from the IDX file and scaled to [0, 1], exactly
      as the C++ loader does. Returns a (N, 1, H, W) float32 tensor.
    '''
    with open(path, 'rb') as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if max_images is not None:
            num = min(max_images, num)
        image_data = np.frombuffer(f.read(num * rows * cols), dtype=np.uint8)
    return torch.tensor(image_data, dtype=torch.float32).view(num, 1, rows, cols) / 255.0
