# data_loader.py
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(train_dir, test_dir, img_size, batch_size):
    transform = transforms.Compose([
        transforms.Grayscale(),  # in case images are RGB
        transforms.Resize(img_size),
        transforms.ToTensor()
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=transform)
    test_ds = datasets.ImageFolder(test_dir, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, train_ds.classes
