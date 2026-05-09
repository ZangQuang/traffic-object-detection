"""
Dataset & DataLoader cho bai toan Object Detection giao thong
==============================================================
Doc anh + label YOLO format, chuyen sang format ma Faster R-CNN can.

YOLO label format (moi dong trong file .txt):
    class_id  center_x  center_y  width  height
    (tat ca normalized ve [0, 1])

Faster R-CNN can:
    boxes:  tensor [[x1, y1, x2, y2], ...]  (toa do tuyet doi, pixel)
    labels: tensor [class_id, ...]           (class 0 = background, 1-6 = doi tuong)
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as F
import random

from model import IMAGE_SIZE


class TrafficDataset(Dataset):
    """
    Dataset doc anh giao thong va label YOLO format.

    Thu muc du lieu can co cau truc:
        data/
        ├── images/
        │   ├── train/
        │   │   ├── img001.jpg
        │   │   ├── img002.jpg
        │   │   └── ...
        │   └── val/
        │       └── ...
        └── labels/
            ├── train/
            │   ├── img001.txt    ← cung ten voi anh
            │   ├── img002.txt
            │   └── ...
            └── val/
                └── ...
    """

    def __init__(self, img_dir, label_dir, train=False):
        """
        Args:
            img_dir:   Duong dan thu muc chua anh (vd: 'data/images/train')
            label_dir: Duong dan thu muc chua label (vd: 'data/labels/train')
            train:     True = ap dung augmentation, False = khong
        """
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.train = train

        # Co dieu khien augmentation manh (Mosaic, CutOut)
        # Tat o 10 epochs cuoi de fine-tune tren anh sach
        # Giong YOLO: tat mosaic o cuoi giup model hoc chinh xac hon
        self.use_strong_aug = True

        # Loc cac file anh hop le
        valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
        self.images = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith(valid_ext)
        ])

        if len(self.images) == 0:
            raise FileNotFoundError(f"Khong tim thay anh nao trong: {img_dir}")

        print(f"Dataset: {len(self.images)} anh tu '{img_dir}'")

    def set_strong_aug(self, enabled):
        """Bat/tat augmentation manh (Mosaic, CutOut).
        Goi train_dataset.set_strong_aug(False) o 10 epochs cuoi."""
        self.use_strong_aug = enabled

    def __len__(self):
        return len(self.images)

    def _load_image_and_target(self, idx, target_size=IMAGE_SIZE):
        """Hàm phụ trợ để đọc 1 ảnh và target tương ứng"""
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        # Resize anh luon ve 512x512 de tranh loi Tensor stack khong cung size
        image = image.resize((target_size, target_size), Image.Resampling.LANCZOS)
        w, h = target_size, target_size

        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(self.label_dir, label_name)

        boxes = []
        labels = []

        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue

                    cls_id = int(parts[0])
                    cx, cy, bw, bh = float(parts[1]), float(parts[2]), \
                                     float(parts[3]), float(parts[4])

                    x1 = (cx - bw / 2) * w
                    y1 = (cy - bh / 2) * h
                    x2 = (cx + bw / 2) * w
                    y2 = (cy + bh / 2) * h

                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls_id + 1)  # +1 vi Faster R-CNN: 0 = background

        if len(boxes) > 0:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            'boxes': boxes_tensor,
            'labels': labels_tensor,
            'image_id': torch.tensor([idx]),
        }
        return image, target

    def _load_mosaic(self, idx, mosaic_size=IMAGE_SIZE):
        """Ghép 4 ảnh lại thành 1 ảnh Mosaic kích thước mosaic_size x mosaic_size"""
        indices = [idx] + [random.randint(0, len(self.images) - 1) for _ in range(3)]
        
        xc, yc = random.randint(int(mosaic_size * 0.25), int(mosaic_size * 0.75)), \
                 random.randint(int(mosaic_size * 0.25), int(mosaic_size * 0.75))

        mosaic_img = Image.new('RGB', (mosaic_size, mosaic_size), (114, 114, 114))
        mosaic_boxes = []
        mosaic_labels = []

        for i, index in enumerate(indices):
            img, target = self._load_image_and_target(index)
            boxes = target['boxes']
            labels = target['labels']
            
            w, h = img.size
            scale = min((mosaic_size / 2) / w, (mosaic_size / 2) / h)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            new_w, new_h = img.size

            if i == 0:  # top left
                x1a, y1a, x2a, y2a = max(xc - new_w, 0), max(yc - new_h, 0), xc, yc
                x1b, y1b, x2b, y2b = new_w - (x2a - x1a), new_h - (y2a - y1a), new_w, new_h
            elif i == 1:  # top right
                x1a, y1a, x2a, y2a = xc, max(yc - new_h, 0), min(xc + new_w, mosaic_size), yc
                x1b, y1b, x2b, y2b = 0, new_h - (y2a - y1a), min(new_w, x2a - x1a), new_h
            elif i == 2:  # bottom left
                x1a, y1a, x2a, y2a = max(xc - new_w, 0), yc, xc, min(mosaic_size, yc + new_h)
                x1b, y1b, x2b, y2b = new_w - (x2a - x1a), 0, new_w, min(y2a - y1a, new_h)
            elif i == 3:  # bottom right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + new_w, mosaic_size), min(mosaic_size, yc + new_h)
                x1b, y1b, x2b, y2b = 0, 0, min(new_w, x2a - x1a), min(y2a - y1a, new_h)

            padw = x1a - x1b
            padh = y1a - y1b
            mosaic_img.paste(img.crop((x1b, y1b, x2b, y2b)), (x1a, y1a))

            if len(boxes) > 0:
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + padw
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + padh
                
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, mosaic_size)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, mosaic_size)

                valid_mask = (boxes[:, 2] - boxes[:, 0] > 2) & (boxes[:, 3] - boxes[:, 1] > 2)
                mosaic_boxes.append(boxes[valid_mask])
                mosaic_labels.append(labels[valid_mask])

        final_boxes = torch.cat(mosaic_boxes, 0) if len(mosaic_boxes) > 0 else torch.zeros((0, 4), dtype=torch.float32)
        final_labels = torch.cat(mosaic_labels, 0) if len(mosaic_labels) > 0 else torch.zeros((0,), dtype=torch.int64)

        target = {'boxes': final_boxes, 'labels': final_labels, 'image_id': torch.tensor([idx])}
        return mosaic_img, target

    def __getitem__(self, idx):
        # Mosaic: chi dung khi training VA strong_aug = True
        if self.train and self.use_strong_aug and random.random() > 0.5:
            image, target = self._load_mosaic(idx, mosaic_size=IMAGE_SIZE)
        else:
            image, target = self._load_image_and_target(idx)

        # ---- Augmentation (chi khi training) ----
        if self.train:
            image, target = self._augment(image, target)

        # ---- Chuyen PIL Image -> Tensor [0, 1] ----
        image_tensor = F.to_tensor(image)

        return image_tensor, target

    def _augment(self, image, target):
        """
        Data augmentation cho training.

        2 che do:
          STRONG (epochs dau): Mosaic + Flip + Color Jitter manh + CutOut
            -> Tao do da dang toi da, model hoc tong quat
          LIGHT (10 epochs cuoi): chi Flip + Color Jitter nhe
            -> Fine-tune tren anh sach, model hoc chinh xac hon
            -> Giong YOLO: tat mosaic cuoi cung de tang mAP 1-2%
        """
        # 1. Lat ngang ngau nhien (50%) - LUON BAT
        if random.random() > 0.5:
            image = F.hflip(image)
            w, _ = image.size
            boxes = target['boxes']
            if len(boxes) > 0:
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target['boxes'] = boxes

        if self.use_strong_aug:
            # === CHE DO STRONG: augmentation manh ===
            # 2a. Color Jitter manh
            if random.random() > 0.5:
                image = F.adjust_brightness(image, random.uniform(0.5, 1.5))
            if random.random() > 0.5:
                image = F.adjust_contrast(image, random.uniform(0.5, 1.5))
            if random.random() > 0.5:
                image = F.adjust_saturation(image, random.uniform(0.5, 1.5))
            if random.random() > 0.3:
                image = F.adjust_hue(image, random.uniform(-0.1, 0.1))

            # 3. CutOut (50%): che 1 vung ngau nhien
            if random.random() > 0.5:
                image = self._cutout(image)
        else:
            # === CHE DO LIGHT: chi color jitter nhe ===
            # Model fine-tune tren anh sach, khong bi nhieu boi CutOut/Mosaic
            if random.random() > 0.5:
                image = F.adjust_brightness(image, random.uniform(0.8, 1.2))
            if random.random() > 0.5:
                image = F.adjust_contrast(image, random.uniform(0.8, 1.2))

        return image, target

    def _cutout(self, image, max_ratio=0.2):
        """
        CutOut: cat 1 vung vuong ngau nhien thanh mau xam (114, 114, 114).

        max_ratio: kich thuoc vung cat toi da = 20% anh
        Vi du: anh 512x512 -> vung cat toi da 102x102 pixels

        Tai sao hieu qua:
          - Truong hop 1: vung cat KHONG trung vat the -> anh nhu binh thuong
          - Truong hop 2: vung cat CHE 1 PHAN vat the -> model phai dung
            cac features khac de nhan dien (VD: thay nua than xe thay vi ca xe)
          - Truong hop 3: vung cat CHE TOAN BO vat the nho -> model hoc
            rang khong phai luc nao cung detect duoc -> giam false positive
        """
        from PIL import ImageDraw as ID
        w, h = image.size
        cut_w = random.randint(1, int(w * max_ratio))
        cut_h = random.randint(1, int(h * max_ratio))
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        draw = ID.Draw(image)
        draw.rectangle([x1, y1, x2, y2], fill=(114, 114, 114))
        return image



def collate_fn(batch):
    """
    Custom collate function cho DataLoader.
    Faster R-CNN can list cua images va list cua targets,
    KHONG phai batched tensor (vi anh co kich thuoc khac nhau).
    """
    return tuple(zip(*batch))


def create_dataloaders(data_dir, batch_size=4, num_workers=2):
    """
    Tao train va val DataLoader tu thu muc data.

    Args:
        data_dir: Thu muc goc chua data (vd: 'data/')
                  Ben trong can co: images/train, images/val, labels/train, labels/val
        batch_size: So anh moi batch
        num_workers: So worker load data song song

    Returns:
        train_loader, val_loader
    """
    train_dataset = TrafficDataset(
        img_dir=os.path.join(data_dir, 'images', 'train'),
        label_dir=os.path.join(data_dir, 'labels', 'train'),
        train=True
    )

    val_dataset = TrafficDataset(
        img_dir=os.path.join(data_dir, 'images', 'val'),
        label_dir=os.path.join(data_dir, 'labels', 'val'),
        train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader
