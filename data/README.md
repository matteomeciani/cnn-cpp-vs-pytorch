# Data

MNIST is not included in this repository. The code expects the original IDX files here:

```
data/MNIST/raw/
├── train-images-idx3-ubyte   60,000 × 28 × 28 uint8   (train.py only)
├── train-labels-idx1-ubyte   60,000 uint8 labels      (train.py only)
├── t10k-images-idx3-ubyte    10,000 × 28 × 28 uint8   (C++ driver, verify.py, benchmark.py)
└── t10k-labels-idx1-ubyte    10,000 uint8 labels      (train.py only)
```

Each IDX file starts with a big-endian header: a magic number, the item count, and for image files the row and column counts (28, 28), followed by the raw bytes. Both the C++ and the Python loaders divide pixel values by 255 and apply no other preprocessing.

torchvision downloads exactly this layout (it also keeps the `.gz` archives, which are not used):

```bash
python -c "from torchvision.datasets import MNIST; MNIST('data', download=True); MNIST('data', train=False, download=True)"
```

MNIST was created by Yann LeCun, Corinna Cortes and Christopher J. C. Burges.
