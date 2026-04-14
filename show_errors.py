import torch
import random
import matplotlib.pyplot as plt
from model import HexCNN

def get_char(label):
    # Convert numbers 0-15 to characters '0'-'9' and 'A'-'F'
    return str(label) if label < 10 else chr(label - 10 + ord('A'))

def main():
    print("Loading model and test data...")
    images = torch.load('./data/hex/test_images.pt')
    labels = torch.load('./data/hex/test_labels.pt')

    model = HexCNN()
    model.load_state_dict(torch.load('hex_model.pth'))
    model.eval()

    print("Grading the exams to find mistakes...")
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

    # Find all test indices where the AI guessed wrong
    error_indices = (predicted != labels).nonzero(as_tuple=True)[0].tolist()
    print(f"Total mistakes found: {len(error_indices)}")

    # Pick 5 random mistakes to display
    samples = random.sample(error_indices, min(5, len(error_indices)))
    
    fig, axes = plt.subplots(1, len(samples), figsize=(12, 3))
    for i, idx in enumerate(samples):
        img = images[idx].squeeze()
        true_char = get_char(labels[idx].item())
        pred_char = get_char(predicted[idx].item())
        
        axes[i].imshow(img, cmap='gray')
        # Show what it actually is vs what the AI thought it was
        axes[i].set_title(f"True: {true_char} | AI: {pred_char}")
        axes[i].axis('off')

    plt.show()

if __name__ == '__main__':
    main()
