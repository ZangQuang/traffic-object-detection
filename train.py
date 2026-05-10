"""
Training Script - Huan luyen detector tu dau
=============================================
Cach chay:
    python train.py --data data/ --epochs 50 --batch 4
"""

import os
import csv
import time
import argparse
import torch
from torch.amp import GradScaler, autocast  # 1. AMP: import GradScaler va autocast
from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision  # 2. mAP: import MeanAveragePrecision

from model import SimpleDetector, NUM_CLASSES, CLASS_NAMES, IMAGE_SIZE
from dataset import TrafficDataset, collate_fn, create_dataloaders
from anchors import generate_anchors, match_anchors, post_process  # 2. mAP: them post_process
from loss import DetectionLoss


def train_one_epoch(model, loader, criterion, optimizer, anchors, device, scaler):
    """Train 1 epoch."""
    model.train()
    total_loss = 0
    total_cls = 0
    total_reg = 0
    n_batches = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, targets in pbar:
        images = torch.stack([img.to(device) for img in images])

        B = images.shape[0]
        all_cls_targets = []
        all_reg_targets = []

        for b in range(B):
            gt_boxes = targets[b]['boxes'].to(device)
            gt_labels = targets[b]['labels'].to(device)
            ct, rt = match_anchors(anchors, gt_boxes, gt_labels)
            all_cls_targets.append(ct)
            all_reg_targets.append(rt)

        cls_targets = torch.stack(all_cls_targets).to(device)
        reg_targets = torch.stack(all_reg_targets).to(device)

        # 1. AMP: Tính toán Loss với Mixed Precision
        with autocast(device_type='cuda'):
            # Forward
            cls_logits, reg_offsets = model(images)
            
            # Loss
            loss, cls_loss, reg_loss = criterion(
                cls_logits, reg_offsets, cls_targets, reg_targets,
                anchors=anchors
            )

        # 1. AMP: Dùng Scaler để backward và bước optimizer
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # Unscale trước khi dùng clip_grad_norm
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_cls += cls_loss.item()
        total_reg += reg_loss.item()
        n_batches += 1
        
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'cls': f"{cls_loss.item():.4f}",
            'reg': f"{reg_loss.item():.4f}"
        })

    n = max(n_batches, 1)
    return total_loss / n, total_cls / n, total_reg / n



@torch.no_grad()
def validate_one_epoch(model, loader, criterion, anchors, device):
    """Validate 1 epoch."""
    model.eval()
    total_loss = 0
    total_cls = 0
    total_reg = 0
    n_batches = 0
    
    # 2. mAP: Khởi tạo bộ tính mAP (class_metrics=True để tính AP từng lớp)
    metric = MeanAveragePrecision(
        box_format='xyxy', iou_type='bbox', class_metrics=True
    ).to(device)

    pbar = tqdm(loader, desc="Validating", leave=False)
    for images, targets in pbar:
        images = torch.stack([img.to(device) for img in images])

        # Forward
        cls_logits, reg_offsets = model(images)

        # Match anchors voi GT
        B = images.shape[0]
        all_cls_targets = []
        all_reg_targets = []
        
        preds_list = []
        targets_list = []

        for b in range(B):
            gt_boxes = targets[b]['boxes'].to(device)
            gt_labels = targets[b]['labels'].to(device)
            ct, rt = match_anchors(anchors, gt_boxes, gt_labels)
            all_cls_targets.append(ct)
            all_reg_targets.append(rt)
            
            # 2. mAP: Chạy NMS (post_process) cho từng ảnh
            pred_boxes, pred_labels, pred_scores = post_process(
                cls_logits[b], reg_offsets[b], anchors,
                conf_thresh=0.05, nms_thresh=0.5 # conf thấp để tính mAP chính xác
            )
            preds_list.append({
                "boxes": pred_boxes.cpu(),
                "scores": pred_scores.cpu(),
                "labels": pred_labels.cpu()
            })
            targets_list.append({
                "boxes": gt_boxes.cpu(),
                "labels": gt_labels.cpu()
            })

        # 2. mAP: Đẩy kết quả vào bộ đếm
        metric.update(preds_list, targets_list)

        cls_targets = torch.stack(all_cls_targets).to(device)
        reg_targets = torch.stack(all_reg_targets).to(device)

        # Loss
        loss, cls_loss, reg_loss = criterion(
            cls_logits, reg_offsets, cls_targets, reg_targets,
            anchors=anchors
        )

        total_loss += loss.item()
        total_cls += cls_loss.item()
        total_reg += reg_loss.item()
        n_batches += 1
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    n = max(n_batches, 1)
    
    # 2. mAP: Tính toán kết quả mAP đầy đủ (bao gồm per-class)
    map_dict = metric.compute()
    map_50 = map_dict['map_50'].item()
    
    return total_loss / n, total_cls / n, total_reg / n, map_50, map_dict


def init_metrics_csv(csv_path, class_names):
    """Tạo file CSV với header đầy đủ cho tất cả chỉ số."""
    header = [
        'epoch', 'time_s', 'lr',
        # Train losses
        'train_loss', 'train_cls_loss', 'train_reg_loss',
        # Val losses
        'val_loss', 'val_cls_loss', 'val_reg_loss',
        # Overall mAP metrics
        'mAP', 'mAP_50', 'mAP_75',
        'mAP_small', 'mAP_medium', 'mAP_large',
        # Overall mAR metrics
        'mAR_1', 'mAR_10', 'mAR_100',
        'mAR_small', 'mAR_medium', 'mAR_large',
    ]
    # Per-class AP@50
    for name in class_names:
        header.append(f'AP50_{name}')
    # Per-class AR@100
    for name in class_names:
        header.append(f'AR100_{name}')

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
    return header


def append_metrics_csv(csv_path, row_dict, header):
    """Ghi thêm 1 dòng metrics vào file CSV."""
    row = [row_dict.get(col, '') for col in header]
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--save-dir', type=str, default='checkpoints/')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping: dung neu mAP khong tang sau N epochs')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Data
    train_loader, val_loader = create_dataloaders(
        args.data, batch_size=args.batch, num_workers=args.workers
    )

    # Model
    model = SimpleDetector(num_classes=NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")

    # Anchors (tao 1 lan, dung lai moi batch)
    anchors = generate_anchors(image_size=IMAGE_SIZE).to(device)
    print(f"Anchors: {anchors.shape[0]:,}")

    # Loss & Optimizer
    criterion = DetectionLoss(num_classes=NUM_CLASSES)

    # 6. Sử dụng AdamW thay cho Adam để sửa lỗi weight decay
    # Áp dụng Learning Rate phân tầng (Differential Learning Rate):
    # - Backbone: Dùng LR nhỏ (args.lr / 10) để không làm hỏng features đã pre-train.
    # - FPN & Head: Dùng LR bình thường (args.lr) để học nhanh từ đầu.
    trainable_backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': trainable_backbone_params, 'lr': args.lr * 0.1},
        {'params': model.fpn.parameters(), 'lr': args.lr},
        {'params': model.head.parameters(), 'lr': args.lr}
    ], weight_decay=1e-4)
    
    # 7. Cosine Annealing LR: thay StepLR
    # StepLR giam LR dot ngot (0.001 -> 0.0005 tai epoch 20) -> model bi "soc"
    # Cosine giam tu tu theo duong cong cosine -> chuyen tiep muot, converge tot hon
    #   LR = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(epoch/T_max * pi))
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=5)
    main_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - 5, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[5])

    # 1. AMP: Khởi tạo GradScaler để scale gradient (tránh underflow của FP16)
    scaler = GradScaler(device='cuda')

    os.makedirs(args.save_dir, exist_ok=True)

    # 4. CSV Metrics: Khởi tạo file CSV để ghi chỉ số chi tiết
    csv_path = os.path.join(args.save_dir, 'training_metrics.csv')
    csv_header = init_metrics_csv(csv_path, CLASS_NAMES)
    print(f"Metrics CSV: {csv_path}")

    # 2. mAP: Theo dõi model best bằng mAP thay vì Val Loss
    best_map = 0.0
    no_improve = 0  # 5. Early Stopping: đếm số epoch không cải thiện

    # Training loop
    print(f"\nTraining {args.epochs} epochs (early stopping patience={args.patience})...")
    close_epochs = 10  # Tat augmentation manh o 10 epochs cuoi
    warmup_epochs = 10 # Số epoch đầu tiên đóng băng backbone

    for epoch in range(args.epochs):
        t0 = time.time()

        # 9. Đóng băng Backbone trong giai đoạn đầu (Warm-up)
        if epoch == 0:
            print(f"  >> [Warm-up] Đóng băng Backbone trong {warmup_epochs} epoch đầu.")
            for param in trainable_backbone_params:
                param.requires_grad = False
        elif epoch == warmup_epochs:
            print(f"  >> [Fine-tune] Mở khóa Backbone từ epoch {epoch+1}.")
            for param in trainable_backbone_params:
                param.requires_grad = True

        # 8. Tat Mosaic + CutOut o 10 epochs cuoi de fine-tune tren anh sach
        # Giong YOLO: giai doan cuoi model can hoc chinh xac tren anh that
        # thay vi anh da bi bien doi manh (mosaic, cutout)
        remaining = args.epochs - epoch
        if remaining == close_epochs:
            train_loader.dataset.set_strong_aug(False)
            print(f"  >> Tat Mosaic + CutOut cho {close_epochs} epochs cuoi (fine-tune)")

        # Train (truyền scaler vào)
        train_loss, train_cls_l, train_reg_l = train_one_epoch(
            model, train_loader, criterion, optimizer, anchors, device, scaler
        )
        
        # Validate (nhận thêm kết quả mAP đầy đủ)
        val_loss, val_cls_l, val_reg_l, map_50, map_dict = validate_one_epoch(
            model, val_loader, criterion, anchors, device
        )
        
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0

        # -- Trích xuất chỉ số tổng --
        map_val   = map_dict['map'].item()
        map_75    = map_dict['map_75'].item()
        map_small = map_dict['map_small'].item()  if map_dict['map_small'].numel() > 0 else -1
        map_med   = map_dict['map_medium'].item() if map_dict['map_medium'].numel() > 0 else -1
        map_large = map_dict['map_large'].item()  if map_dict['map_large'].numel() > 0 else -1
        mar_1     = map_dict['mar_1'].item()
        mar_10    = map_dict['mar_10'].item()
        mar_100   = map_dict['mar_100'].item()
        mar_small = map_dict['mar_small'].item()  if map_dict['mar_small'].numel() > 0 else -1
        mar_med   = map_dict['mar_medium'].item() if map_dict['mar_medium'].numel() > 0 else -1
        mar_large = map_dict['mar_large'].item()  if map_dict['mar_large'].numel() > 0 else -1

        print(f"Epoch [{epoch+1}/{args.epochs}] Time: {dt:.1f}s LR: {lr:.6f}")
        print(f"  Train Loss: {train_loss:.4f} (cls: {train_cls_l:.4f}, reg: {train_reg_l:.4f})")
        print(f"  Val Loss:   {val_loss:.4f} (cls: {val_cls_l:.4f}, reg: {val_reg_l:.4f})")
        print(f"  mAP: {map_val:.4f} | mAP@50: {map_50:.4f} | mAP@75: {map_75:.4f}")
        print(f"  mAR@1: {mar_1:.4f} | mAR@10: {mar_10:.4f} | mAR@100: {mar_100:.4f}")

        # -- Trích xuất AP/AR per-class --
        per_class_ap50 = {}
        per_class_ar100 = {}
        if 'map_per_class' in map_dict and map_dict['map_per_class'].numel() > 0:
            ap_per = map_dict['map_per_class']
            for i, name in enumerate(CLASS_NAMES):
                if i < len(ap_per):
                    per_class_ap50[name] = ap_per[i].item()
                    print(f"    AP50 {name:>12s}: {ap_per[i].item():.4f}")
        if 'mar_100_per_class' in map_dict and map_dict['mar_100_per_class'].numel() > 0:
            ar_per = map_dict['mar_100_per_class']
            for i, name in enumerate(CLASS_NAMES):
                if i < len(ar_per):
                    per_class_ar100[name] = ar_per[i].item()
                    print(f"    AR100 {name:>11s}: {ar_per[i].item():.4f}")

        # -- Ghi vào CSV --
        row = {
            'epoch': epoch + 1, 'time_s': f"{dt:.1f}", 'lr': f"{lr:.6f}",
            'train_loss': f"{train_loss:.6f}",
            'train_cls_loss': f"{train_cls_l:.6f}",
            'train_reg_loss': f"{train_reg_l:.6f}",
            'val_loss': f"{val_loss:.6f}",
            'val_cls_loss': f"{val_cls_l:.6f}",
            'val_reg_loss': f"{val_reg_l:.6f}",
            'mAP': f"{map_val:.6f}", 'mAP_50': f"{map_50:.6f}", 'mAP_75': f"{map_75:.6f}",
            'mAP_small': f"{map_small:.6f}",
            'mAP_medium': f"{map_med:.6f}",
            'mAP_large': f"{map_large:.6f}",
            'mAR_1': f"{mar_1:.6f}", 'mAR_10': f"{mar_10:.6f}", 'mAR_100': f"{mar_100:.6f}",
            'mAR_small': f"{mar_small:.6f}",
            'mAR_medium': f"{mar_med:.6f}",
            'mAR_large': f"{mar_large:.6f}",
        }
        for name in CLASS_NAMES:
            row[f'AP50_{name}'] = f"{per_class_ap50.get(name, -1):.6f}"
            row[f'AR100_{name}'] = f"{per_class_ar100.get(name, -1):.6f}"
        append_metrics_csv(csv_path, row, csv_header)

        # Save latest
        latest_path = os.path.join(args.save_dir, 'model_latest.pth')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'map_50': map_50
        }, latest_path)

        # Save best + Early Stopping
        if map_50 > best_map:
            best_map = map_50
            no_improve = 0
            best_path = os.path.join(args.save_dir, 'model_best.pth')
            torch.save(model.state_dict(), best_path)
            print(f"  --> Saved NEW best model (mAP@0.5: {best_map:.4f})")
        else:
            no_improve += 1
            print(f"  No improvement for {no_improve}/{args.patience} epochs")
            if no_improve >= args.patience:
                print(f"\n*** Early Stopping at epoch {epoch+1}! ***")
                print(f"*** Best mAP@0.5: {best_map:.4f} ***")
                break

    print(f"\nDone! Best model saved at: {os.path.join(args.save_dir, 'model_best.pth')}")
    print(f"All metrics exported to: {csv_path}")


if __name__ == '__main__':
    main()


