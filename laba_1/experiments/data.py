from dataclasses import dataclass
from typing import Tuple, Dict
import os
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ImageFolderWithPaths(Dataset):
	def __init__(self, samples, transform=None):
		self.samples = samples  # list of (path, class_idx)
		self.transform = transform

	def __len__(self):
		return len(self.samples)

	def __getitem__(self, idx):
		path, target = self.samples[idx]
		image = Image.open(path).convert("RGB")
		if self.transform is not None:
			image = self.transform(image)
		return image, target


def build_transforms(image_size: int, mean, std, augment: bool) -> Tuple[transforms.Compose, transforms.Compose]:
	if augment:
		train_tf = transforms.Compose([
			transforms.Resize((image_size, image_size)),
			transforms.RandomHorizontalFlip(),
			transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
			transforms.RandomRotation(10),
			transforms.ToTensor(),
			transforms.Normalize(mean=mean, std=std),
		])
	else:
		train_tf = transforms.Compose([
			transforms.Resize((image_size, image_size)),
			transforms.ToTensor(),
			transforms.Normalize(mean=mean, std=std),
		])
	val_tf = transforms.Compose([
		transforms.Resize((image_size, image_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean=mean, std=std),
	])
	return train_tf, val_tf


def discover_classes(data_dir: str) -> Dict[str, int]:
	class_names = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
	class_names = sorted(class_names)
	return {name: idx for idx, name in enumerate(class_names)}


def collect_samples(data_dir: str, class_to_idx: Dict[str, int]):
    samples = []
    for cls, idx in class_to_idx.items():
        class_dir = os.path.join(data_dir, cls)
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                path = os.path.join(class_dir, fname)
                # Валидация файла изображения: пропускаем битые/нечитаемые
                try:
                    with Image.open(path) as im:
                        im.verify()
                except Exception:
                    print(f"[warn] skip unreadable image: {path}")
                    continue
                samples.append((path, idx))
    return samples


def _make_split_samples(split_dir: str):
	class_to_idx = discover_classes(split_dir)
	samples = collect_samples(split_dir, class_to_idx)
	idx_to_class = {v: k for k, v in class_to_idx.items()}
	return samples, idx_to_class


def make_dataloaders(
		data_dir: str,
		image_size: int,
		mean,
		std,
		augment: bool,
		batch_size: int,
		num_workers: int,
		val_split: float,
		random_seed: int,
):
	# Если передан корень с подкаталогами train/val — используем их как есть
	train_root = os.path.join(data_dir, 'train')
	val_root = os.path.join(data_dir, 'val')
	if os.path.isdir(train_root) and os.path.isdir(val_root):
		train_samples, idx_to_class_train = _make_split_samples(train_root)
		val_samples, idx_to_class_val = _make_split_samples(val_root)
		# проверяем согласованность классов
		if idx_to_class_train != idx_to_class_val:
			raise RuntimeError("Class mappings differ between train and val splits")
		idx_to_class = idx_to_class_train
	else:
		# Иначе делаем стратифицированное разделение из одной папки
		class_to_idx = discover_classes(data_dir)
		samples = collect_samples(data_dir, class_to_idx)
		if len(samples) == 0:
			raise RuntimeError(f"No images found in {data_dir}")
		# build targets for stratified split
		y = [t for _, t in samples]
		sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=random_seed)
		train_idx, val_idx = next(sss.split(range(len(samples)), y))
		train_samples = [samples[i] for i in train_idx]
		val_samples = [samples[i] for i in val_idx]
		idx_to_class = {v: k for k, v in class_to_idx.items()}

	train_tf, val_tf = build_transforms(image_size, mean, std, augment)
	train_ds = ImageFolderWithPaths(train_samples, transform=train_tf)
	val_ds = ImageFolderWithPaths(val_samples, transform=val_tf)

	train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
	val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

	return train_loader, val_loader, idx_to_class
