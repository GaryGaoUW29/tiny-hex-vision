import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from model import HexCNN

# Hyperparameters
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 8
DATA_DIR = './data/hex_mixed'
MODEL_PATH = 'hex_model_mixed.pth'

def main():
    print("1. Loading UPPER+LOWER training data...")
    images = torch.load(os.path.join(DATA_DIR, 'train_images.pt'))
    labels = torch.load(os.path.join(DATA_DIR, 'train_labels.pt'))
    
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"   Loaded {len(dataset)} samples. Grouped into batches of {BATCH_SIZE}.")

    print("\n2. Initializing model, loss function, and optimizer...")
    # WE REUSE THE EXACT SAME NETWORK STRUCTURE (16 classes)
    model = HexCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n3. Starting training loop...")
    for epoch in range(EPOCHS):
        model.train()  
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_images, batch_labels in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
            
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

    print("\n4. Saving trained mixed model...")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"   Model weights saved to {MODEL_PATH}")

if __name__ == '__main__':
    main()
