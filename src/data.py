"""Dataset / DataLoader утилиты для AI-vs-Human."""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImageDataset(Dataset):
    """В CSV пути могут указывать на префикс train_data/, тогда как реальные
    файлы в папке Test_* лежат в test_data/. Поэтому ищем файл сначала
    по указанному пути, а при отсутствии — по basename в подпапке датасета.
    """

    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.transform = transform
        candidates = [p for p in self.root_dir.iterdir() if p.is_dir()]
        self.image_dir = candidates[0] if candidates else self.root_dir

    def __len__(self):
        return len(self.data)

    def _resolve(self, rel_path):
        p = self.root_dir / rel_path
        if p.exists():
            return p
        return self.image_dir / Path(rel_path).name

    def __getitem__(self, idx):
        rel = self.data.iloc[idx]['file_name']
        img_path = self._resolve(rel)
        image = Image.open(img_path).convert('RGB')
        label = int(self.data.iloc[idx]['label'])
        if self.transform:
            image = self.transform(image)
        return image, label


def build_transforms(image_size: int = 224, train: bool = True):
    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        norm,
    ])


def build_loaders(train_csv, train_root, test_csv, test_root,
                  batch_size=32, image_size=224, num_workers=4):
    train_ds = ImageDataset(train_csv, train_root, build_transforms(image_size, True))
    test_ds = ImageDataset(test_csv, test_root, build_transforms(image_size, False))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_ds, test_ds, train_loader, test_loader
