import torch
import torch.nn as nn

NUM_CLASSES = 16  # 0-9 and A-F


class HexCNN(nn.Module):
    """
    Convolutional Neural Network for hex character recognition.
    Input:  (batch, 1, 28, 28)  — 1-bit binarized grayscale
    Output: (batch, 16)         — raw logits for classes 0-15
    """

    def __init__(self):
        super().__init__()

        # --- Feature extractor ---
        # Two convolutional blocks: each learns increasingly abstract visual features.
        # Block 1: detects low-level features (edges, strokes)
        # Block 2: detects higher-level features (curves, corners)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),   # 28x28 -> 14x14

            # Block 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),   # 14x14 -> 7x7
        )

        # --- Classifier ---
        # Flatten the feature maps and pass through fully connected layers.
        # Dropout randomly disables 50% of neurons during training to prevent overfitting.
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # (batch, 64, 7, 7) -> (batch, 3136)
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    model = HexCNN()
    print(model)

    # Sanity check: feed a random batch and verify output shape
    dummy = torch.zeros(8, 1, 28, 28)
    out = model(dummy)
    print(f"\nInput shape:  {tuple(dummy.shape)}")
    print(f"Output shape: {tuple(out.shape)}  (expected: (8, 16))")
