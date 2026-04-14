import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Subset, DataLoader
import matplotlib.pyplot as plt

# ==========================================
# WARNING: The EMNIST Transpose Trap
# ==========================================
# The raw EMNIST binary data is rotated 90 degrees counter-clockwise and mirrored horizontally.
# If you don't correct this, trained weights will have 0% accuracy on a real camera feed.
# A rotation and flip MUST be applied in the transform pipeline.

transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    # Fix EMNIST's built-in axis inversion bug
    transforms.Lambda(lambda x: x.transpose(1, 2)), 
    # Hardware-level binarization (simulates 1-bit output from your FPGA camera)
    transforms.Lambda(lambda x: (x > 0.5).float())
])

# 1. Auto-download and load EMNIST (byclass split: digits + upper/lowercase letters, 62 classes total)
print("Downloading and Loading EMNIST into memory...")
full_dataset = torchvision.datasets.EMNIST(
    root='./data', 
    split='byclass', 
    train=True, 
    download=True, 
    transform=transform_pipeline
)

# 2. Hexadecimal Slicing
# Label mapping in the byclass split:
# 0-9 -> labels 0-9
# A-Z -> labels 10-35
# We only need 0-9 (labels 0-9) and A-F (labels 10-15)
valid_hex_classes = set(range(16))

print("Extracting 0-9 and A-F targets...")
# Find indices of all samples whose label falls in range 0-15
hex_indices = [i for i, label in enumerate(full_dataset.targets) if label.item() in valid_hex_classes]

# Build the hex-only subset
hex_dataset = Subset(full_dataset, hex_indices)
print(f"Extraction Complete. Your Hex Dataset has {len(hex_dataset)} physical samples.")

# 4. Save hex dataset to disk as .pt files
out_dir = './data/hex'
os.makedirs(out_dir, exist_ok=True)

def save_split(dataset, out_dir, prefix):
    loader = DataLoader(dataset, batch_size=1024, num_workers=0)
    all_images, all_labels = [], []
    for imgs, labels in loader:
        all_images.append(imgs)
        all_labels.append(labels)
    all_images = torch.cat(all_images)  # shape: (N, 1, 28, 28)
    all_labels = torch.cat(all_labels)  # shape: (N,)
    torch.save(all_images, os.path.join(out_dir, f'{prefix}_images.pt'))
    torch.save(all_labels, os.path.join(out_dir, f'{prefix}_labels.pt'))
    print(f"  {prefix}: images {tuple(all_images.shape)}, labels {tuple(all_labels.shape)}")

print("Saving hex dataset to disk...")
save_split(hex_dataset, out_dir, 'train')

# Load and save the official test split
test_dataset = torchvision.datasets.EMNIST(
    root='./data',
    split='byclass',
    train=False,
    download=True,
    transform=transform_pipeline
)
test_indices = [i for i, label in enumerate(test_dataset.targets) if label.item() in valid_hex_classes]
hex_test_dataset = Subset(test_dataset, test_indices)
print(f"Test split: {len(hex_test_dataset)} samples extracted.")
save_split(hex_test_dataset, out_dir, 'test')

print(f"\nAll files saved to {out_dir}/")

# 3. Visual Testbench
# Display the first 5 extracted samples to verify binarization and rotation are correct
fig, axes = plt.subplots(1, 5, figsize=(12, 3))
for i in range(5):
    img, label = hex_dataset[i]
    # Squeeze tensor to 2D for matplotlib display
    axes[i].imshow(img.squeeze(), cmap='gray')
    axes[i].set_title(f"Hex Class: {label}")
    axes[i].axis('off')

plt.show()