import json
import sys

import numpy as np
import torch
from model import CNN, OUT_DIR, load_cpp_weights, load_mnist_images

ATOL = 1e-4

# 1. The model is initialized and the exported binary weights are loaded back
#    in, to guarantee the same state as the C++ forward pass.
model = CNN(in_channels=1, num_classes=10)
model.eval()
load_cpp_weights(model)

# 2. The full MNIST test split is loaded directly from the IDX file.
image_tensor = load_mnist_images()
num = image_tensor.shape[0]

# 3. The PyTorch forward pass is executed over all images.
with torch.no_grad():
    torch_logits = model(image_tensor).numpy()  # (num, 10)
torch_pred = torch_logits.argmax(axis=1)


# 4. Discover which C++ implementations were verified, via the manifest
#    benchmark.cpp writes in `verify` mode
with open(OUT_DIR / 'cpp_verify_manifest.json') as f:
    implementations = json.load(f)

print(f"Comparing {len(implementations)} C++ implementation(s) against PyTorch "
      f"over {num} images (atol={ATOL:g}).\n")

all_passed = True
summary = []

for impl in implementations:
    name = impl['name']
    cpp_logits = np.fromfile(OUT_DIR / impl['file'], dtype=np.float32).reshape(num, 10)

    max_abs_diff = np.max(np.abs(torch_logits - cpp_logits))
    cpp_pred = cpp_logits.argmax(axis=1)
    pred_mismatches = int(np.sum(torch_pred != cpp_pred))
    passed = bool(np.allclose(torch_logits, cpp_logits, atol=ATOL) and pred_mismatches == 0)
    all_passed &= passed
    summary.append((name, max_abs_diff, pred_mismatches, passed))

    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"    Max absolute logit difference: {max_abs_diff:.5e}")
    print(f"    Prediction mismatches:         {pred_mismatches} / {num}\n")

print("=== Summary ===")
print(f"{'Implementation':<42} | {'Status':<6} | {'Max |diff|':<12} | Mismatches")
print("-" * 80)
for name, diff, mism, passed in summary:
    print(f"{name:<42} | {'PASS' if passed else 'FAIL':<6} | {diff:<12.3e} | {mism}/{num}")

# Non-zero exit on failure, so `make verify` and the Slurm job actually fail
# instead of reporting success.
if not all_passed:
    failed = [name for name, _, _, passed in summary if not passed]
    print(f"\n{len(failed)} implementation(s) FAILED: {', '.join(failed)}")
    sys.exit(1)

print(f"\nAll {len(summary)} implementation(s) match PyTorch within atol={ATOL:g}.")


