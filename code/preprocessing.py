"""
preprocessing.py – Pipeline tiền xử lý chung
Dự án: CNN Plant Disease Classification
Tác giả: Võ Thành Nhân (Trưởng nhóm)
Lưu ý: KHÔNG tự ý thay đổi transforms nếu chưa thống nhất cả nhóm
"""

import os, json, random
import numpy as np
from PIL import Image
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ──────────────────────── SEED ────────────────────────────────
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ──────────────────── TRANSFORMS ──────────────────────────────
# ImageNet mean/std – phù hợp ảnh RGB lá cây
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
INPUT_SIZE    = 224

train_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),          # thêm vì lá cây đối xứng
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3,
                           contrast=0.3,
                           saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_test_transform = transforms.Compose([           # KHÔNG augment val/test
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ──────────────────── DATASET CLASS ───────────────────────────
class PlantDiseaseDataset(Dataset):
    """
    Đọc ảnh từ cấu trúc thư mục:
        root/
          train/<class_name>/<img>.jpg
          valid/<class_name>/<img>.jpg
          test/<class_name>/<img>.jpg

    Hoặc dùng file danh sách: list_file (train_list.txt / valid_list.txt / test_list.txt)
    """
    def __init__(self, root, split, label_mapping_path, transform=None, list_file=None):
        self.root      = Path(root)
        self.split     = split          # 'train' | 'valid' | 'test'
        self.transform = transform

        # Load label mapping
        with open(label_mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        self.label_to_idx = mapping["label_to_idx"]   # {"Apple___Black_rot": 0, ...}
        self.idx_to_label = {int(k): v for k, v in mapping["idx_to_label"].items()}
        self.num_classes  = len(self.label_to_idx)

        # Bảng tra cứu chuẩn hóa: lowercase + bỏ dấu _ thừa ở đầu/cuối
        # → chịu được sai lệch tên folder giữa các phiên bản dataset
        self._normalized_lookup = {
            k.lower().strip("_"): v
            for k, v in self.label_to_idx.items()
        }

        # Dùng file list nếu có (ưu tiên) → đảm bảo 4 người dùng cùng split
        if list_file and os.path.exists(list_file):
            with open(list_file, encoding="utf-8") as f:
                paths = [l.strip() for l in f if l.strip()]
            self.samples = []
            # Mapping từ key chuẩn trong label_mapping sang tên thư mục thực tế trên ổ đĩa
            split_dir = self.root / split
            actual_folders = {}
            if split_dir.exists():
                for d in os.listdir(split_dir):
                    if (split_dir / d).is_dir():
                        actual_folders[d.lower().strip("_")] = d

            for p in paths:
                rel_path = Path(p)
                folder = rel_path.parent.name
                idx = self._resolve_label(folder)
                if idx is None:
                    raise KeyError(
                        f"Không tìm thấy lớp '{folder}' trong label_mapping.json.\n"
                        f"Các lớp hợp lệ: {list(self.label_to_idx.keys())}"
                    )
                full_path = self.root / rel_path
                # Fix lỗi Linux/Colab phân biệt hoa-thường: Corn_(Maize) vs Corn_(maize)
                if not full_path.exists():
                    norm_key = folder.lower().strip("_")
                    if norm_key in actual_folders:
                        full_path = self.root / rel_path.parent.parent / actual_folders[norm_key] / rel_path.name
                self.samples.append((full_path, idx))
        else:
            # Fallback: tự quét thư mục
            split_dir = self.root / split
            self.samples = []
            for class_name in sorted(os.listdir(split_dir)):
                class_dir = split_dir / class_name
                if not class_dir.is_dir(): continue
                label_idx = self._resolve_label(class_name)
                if label_idx is None: continue
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.samples.append((class_dir / img_name, label_idx))

        print(f"[{split.upper()}] {len(self.samples)} ảnh | {self.num_classes} lớp")

    def _resolve_label(self, folder_name: str):
        """
        Tra cứu label index từ tên folder.
        Thử theo thứ tự:
          1. Khớp chính xác
          2. Khớp sau khi lowercase + strip('_')  ← xử lý sai lệch tên folder
        Trả về None nếu không tìm thấy.
        """
        if folder_name in self.label_to_idx:
            return self.label_to_idx[folder_name]
        normalized = folder_name.lower().strip("_")
        return self._normalized_lookup.get(normalized)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ──────────────────── DATALOADER FACTORY ──────────────────────
def get_dataloaders(data_root, label_mapping_path,
                    batch_size=32, num_workers=2, seed=42):
    """
    Trả về dict: {'train': DataLoader, 'valid': DataLoader, 'test': DataLoader}
    """
    set_seed(seed)

    split_configs = {
        "train": (train_transform,
                  os.path.join(data_root, "train_list.txt")),
        "valid": (val_test_transform,
                  os.path.join(data_root, "valid_list.txt")),
        "test":  (val_test_transform,
                  os.path.join(data_root, "test_list.txt")),
    }

    loaders = {}
    for split, (tfm, list_file) in split_configs.items():
        ds = PlantDiseaseDataset(
            root=data_root,
            split=split,
            label_mapping_path=label_mapping_path,
            transform=tfm,
            list_file=list_file,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
    return loaders


# ──────────────────── QUICK SANITY CHECK ──────────────────────
if __name__ == "__main__":
    DATA_ROOT    = "/content/drive/MyDrive/CNN_PlantDisease_Project/data"
    LABEL_MAP    = "/content/drive/MyDrive/CNN_PlantDisease_Project/data/label_mapping.json"

    loaders = get_dataloaders(DATA_ROOT, LABEL_MAP, batch_size=32)

    for split, loader in loaders.items():
        imgs, labels = next(iter(loader))
        print(f"[{split}] batch shape: {imgs.shape} | labels: {labels[:8].tolist()}")

    print("\n✅ preprocessing.py hoạt động bình thường!")