import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from model import HexCNN

# Hyperparameters
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 5
DATA_DIR = './data/hex'
MODEL_PATH = 'hex_model.pth'

def main():
    print("1. Loading training data...")
    # Load the pre-processed tensors we generated earlier
    images = torch.load(os.path.join(DATA_DIR, 'train_images.pt'))
    labels = torch.load(os.path.join(DATA_DIR, 'train_labels.pt'))
    
    # Bundle images and labels together, then create a data loader
    # shuffle=True ensures the model doesn't just memorize the order of the images
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"   Loaded {len(dataset)} samples. Grouped into batches of {BATCH_SIZE}.")

    print("\n2. Initializing model, loss function, and optimizer...")
    model = HexCNN()
    
    # CrossEntropyLoss is the standard grading rubric for classification tasks
    criterion = nn.CrossEntropyLoss()
    
    # Adam optimizer is the "smart tutor" that updates the model's weights
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n3. Starting training loop...")
    for epoch in range(EPOCHS):
        model.train()  # Set model to training mode (enables Dropout)
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Go through the dataset one batch at a time
        for batch_images, batch_labels in dataloader:
            # Step A: Clear old gradients (forget previous mistakes)
            optimizer.zero_grad()
            
            # Step B: Forward pass (student takes the quiz)
            outputs = model(batch_images)
            
            # Step C: Calculate loss (teacher grades the quiz)
            loss = criterion(outputs, batch_labels)
            
            # Step D: Backward pass (teacher explains what went wrong)
            loss.backward()
            
            # Step E: Update weights (student corrects their understanding)
            optimizer.step()
            
            # Track statistics for reporting
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
            
        # Calculate average loss and accuracy for this epoch
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

    print("\n4. Saving trained model...")
    # Save only the learned weights (state_dict), not the whole Python class
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"   Model weights saved to {MODEL_PATH}")

if __name__ == '__main__':
    main()
