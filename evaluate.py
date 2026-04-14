import os
import torch
from torch.utils.data import TensorDataset, DataLoader
from model import HexCNN

# Configurations
BATCH_SIZE = 1024
DATA_DIR = './data/hex'
MODEL_PATH = 'hex_model.pth'
NUM_CLASSES = 16

def main():
    print("1. Loading test data (the final exam)...")
    images = torch.load(os.path.join(DATA_DIR, 'test_images.pt'))
    labels = torch.load(os.path.join(DATA_DIR, 'test_labels.pt'))
    
    dataset = TensorDataset(images, labels)
    # We don't need to shuffle the exam questions
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"   Loaded {len(dataset)} test samples.")

    print("\n2. Waking up the trained model...")
    model = HexCNN()
    
    # Check if the brain file exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Could not find {MODEL_PATH}. Has the training finished?")
        return

    # Load the learned weights (memories) into the model network
    model.load_state_dict(torch.load(MODEL_PATH))
    
    # Set the model to evaluation mode (turns off Dropout so the full brain works)
    model.eval()
    print("   Model loaded and ready for testing.")

    print("\n3. Taking the exam...")
    correct = 0
    total = 0
    
    # We don't need to learn (calculate gradients) during a test, 
    # so we turn off the backward pass to save memory and time
    with torch.no_grad():
        for batch_images, batch_labels in dataloader:
            outputs = model(batch_images)
            
            # Find the index with the highest score (the model's guess)
            _, predicted = torch.max(outputs.data, 1)
            
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

    # Calculate final grade
    final_accuracy = 100 * correct / total
    print(f"\n==========================================")
    print(f"FINAL EXAM RESULTS")
    print(f"Accuracy on unseen data: {final_accuracy:.2f}%")
    print(f"({correct} correct out of {total} total)")
    print(f"==========================================")

if __name__ == '__main__':
    main()
