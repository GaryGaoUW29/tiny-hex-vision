import torch
import random
import matplotlib.pyplot as plt
from model import HexCNN

def get_char(label):
    # Here, 10-15 represents both uppercase A-F and lowercase a-f
    return str(label) if label < 10 else chr(label - 10 + ord('A'))

def main():
    print("Loading MIXED model and test data...")
    images = torch.load('./data/hex_mixed/test_images.pt')
    labels = torch.load('./data/hex_mixed/test_labels.pt')

    model = HexCNN()
    model.load_state_dict(torch.load('hex_model_mixed.pth'))
    model.eval()

    print("Grading the exams to find mistakes...")
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

    # Find all test indices
    error_indices = (predicted != labels).nonzero(as_tuple=True)[0].tolist()
    correct_indices = (predicted == labels).nonzero(as_tuple=True)[0].tolist()
    print(f"Total mistakes: {len(error_indices)} | Total correct: {len(correct_indices)}")

    # Pick 20 random mistakes and 20 random correct ones
    num_err = min(20, len(error_indices))
    num_ok = min(20, len(correct_indices))
    err_samples = random.sample(error_indices, num_err)
    ok_samples = random.sample(correct_indices, num_ok)
    
    samples = err_samples + ok_samples
    
    rows, cols = 4, 10
    fig, axes = plt.subplots(rows, cols, figsize=(15, 7))
    axes = axes.flatten() 

    for i, idx in enumerate(samples):
        img = images[idx].squeeze()
        true_char = get_char(labels[idx].item())
        pred_char = get_char(predicted[idx].item())
        
        axes[i].imshow(img, cmap='gray')
        if i < num_err:
            # First 20 are errors: label in red
            axes[i].set_title(f"ERR\nT:{true_char}|P:{pred_char}", color='red', fontsize=10)
        else:
            # Last 20 are correct ones: label in green
            axes[i].set_title(f"OK\nT:{true_char}|P:{pred_char}", color='green', fontsize=10)
        axes[i].axis('off')
        
    # Hide any unused subplots
    for i in range(len(samples), len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
