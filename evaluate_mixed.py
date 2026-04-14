import os
import torch
from torch.utils.data import TensorDataset, DataLoader
from model import HexCNN

# Configurations
BATCH_SIZE = 1024
DATA_DIR = './data/hex_mixed'
MODEL_PATH = 'hex_model_mixed.pth'
NUM_CLASSES = 16

def main():
    print("1. Loading UPPER+LOWER test data (the final exam)...")
    images = torch.load(os.path.join(DATA_DIR, 'test_images.pt'))
    labels = torch.load(os.path.join(DATA_DIR, 'test_labels.pt'))
    
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"   Loaded {len(dataset)} mixed test samples.")

    print("\n2. Waking up the trained mixed model...")
    model = HexCNN()
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Could not find {MODEL_PATH}.")
        return

    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    print("\n3. Taking the exam...")
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_images, batch_labels in dataloader:
            outputs = model(batch_images)
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

    final_accuracy = 100 * correct / total
    print(f"\n==========================================")
    print(f"FINAL EXAM RESULTS (MIXED DATASET)")
    print(f"Accuracy on unseen mixed data: {final_accuracy:.2f}%")
    print(f"({correct} correct out of {total} total)")
    print(f"==========================================")

if __name__ == '__main__':
    main()