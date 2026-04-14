import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

# ==========================================
# WARNING: The EMNIST Transpose Trap
# ==========================================
transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.transpose(1, 2)), 
    transforms.Lambda(lambda x: (x > 0.5).float())
])

class MixedHexDataset(Dataset):
    """
    A custom wrapper to filter EMNIST byclass for:
    - 0-9 (labels 0-9)
    - A-F (labels 10-15)
    - a-f (labels 36-41) -> remapped to 10-15
    """
    def __init__(self, source_dataset):
        self.indices = []
        self.labels = []
        
        for i, label in enumerate(source_dataset.targets):
            val = label.item()
            if 0 <= val <= 15:
                # 0-9 and A-F
                self.indices.append(i)
                self.labels.append(val)
            elif 36 <= val <= 41:
                # a-f -> map 36-41 down to 10-15
                self.indices.append(i)
                self.labels.append(val - 26)
                
        self.source = source_dataset

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img, _ = self.source[real_idx]
        return img, torch.tensor(self.labels[idx], dtype=torch.long)

def main():
    print("Loading EMNIST byclass...")
    full_train = torchvision.datasets.EMNIST(root='./data', split='byclass', train=True, download=True, transform=transform_pipeline)
    full_test = torchvision.datasets.EMNIST(root='./data', split='byclass', train=False, download=True, transform=transform_pipeline)

    print("Filtering and remapping labels (uppercase + lowercase)...")
    train_mixed = MixedHexDataset(full_train)
    test_mixed = MixedHexDataset(full_test)
    
    out_dir = './data/hex_mixed'
    os.makedirs(out_dir, exist_ok=True)

    def save_split(dataset, prefix):
        loader = DataLoader(dataset, batch_size=1024, num_workers=0)
        all_images, list_labels = [], []
        for imgs, labels in loader:
            all_images.append(imgs)
            list_labels.append(labels)
            
        all_images = torch.cat(all_images)
        all_labels = torch.cat(list_labels)
        
        torch.save(all_images, os.path.join(out_dir, f'{prefix}_images.pt'))
        torch.save(all_labels, os.path.join(out_dir, f'{prefix}_labels.pt'))
        print(f"  {prefix}: images {tuple(all_images.shape)}, labels {tuple(all_labels.shape)}")

    print(f"Saving explicitly to {out_dir} ...")
    save_split(train_mixed, 'train')
    save_split(test_mixed, 'test')
    print("Done!")

if __name__ == '__main__':
    main()