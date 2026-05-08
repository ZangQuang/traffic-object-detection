"""
Training Script - Huan luyen detector tu dau
=============================================
Cach chay:
    python train.py --data data/ --epochs 50 --batch 4
"""

import os
import time
import argparse
import torch
from torch.amp import GradScaler, autocast  # 1. AMP: import GradScaler va autocast
from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision  # 2. mAP: import MeanAveragePrecision

from model import SimpleDetector, NUM_CLASSES, CLASS_NAMES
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
    
    # 2. mAP: Khởi tạo bộ tính mAP
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox').to(device)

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
            preds_list.append({"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels})
            targets_list.append({"boxes": gt_boxes, "labels": gt_labels})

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
    
    # 2. mAP: Tính toán kết quả mAP@0.5 tổng
    map_dict = metric.compute()
    map_50 = map_dict['map_50'].item()
    
    return total_loss / n, total_cls / n, total_reg / n, map_50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--save-dir', type=str, default='checkpoints/')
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
    anchors = generate_anchors(image_size=512).to(device)
    print(f"Anchors: {anchors.shape[0]:,}")

    # Loss & Optimizer
    criterion = DetectionLoss(num_classes=NUM_CLASSES)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # 3. Warmup LR: Tăng LR từ từ trong 3 epoch đầu, sau đó giảm dần
    from torch.optim.lr_scheduler import LinearLR, StepLR, SequentialLR
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=3)
    main_scheduler = StepLR(optimizer, step_size=20, gamma=0.5)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[3])

    # 1. AMP: Khởi tạo GradScaler để scale gradient (tránh underflow của FP16)
    scaler = GradScaler(device='cuda')

    os.makedirs(args.save_dir, exist_ok=True)

    # 2. mAP: Theo dõi model best bằng mAP thay vì Val Loss
    best_map = 0.0

    # Training loop
    print(f"\nTraining {args.epochs} epochs...")
    for epoch in range(args.epochs):
        t0 = time.time()
        
        # Train (truyền scaler vào)
        train_loss, train_cls_l, train_reg_l = train_one_epoch(
            model, train_loader, criterion, optimizer, anchors, device, scaler
        )
        
        # Validate (nhận thêm kết quả mAP)
        val_loss, val_cls_l, val_reg_l, map_50 = validate_one_epoch(
            model, val_loader, criterion, anchors, device
        )
        
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0

        print(f"Epoch [{epoch+1}/{args.epochs}] Time: {dt:.1f}s LR: {lr:.6f}")
        print(f"  Train Loss: {train_loss:.4f} (cls: {train_cls_l:.4f}, reg: {train_reg_l:.4f})")
        print(f"  Val Loss:   {val_loss:.4f} (cls: {val_cls_l:.4f}, reg: {val_reg_l:.4f})")
        print(f"  mAP@0.5:    {map_50:.4f}")

        # Save latest
        latest_path = os.path.join(args.save_dir, 'model_latest.pth')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'map_50': map_50
        }, latest_path)

        # Save best: Lưu nếu mAP cao hơn kỷ lục cũ
        if map_50 > best_map:
            best_map = map_50
            best_path = os.path.join(args.save_dir, 'model_best.pth')
            torch.save(model.state_dict(), best_path)
            print(f"  --> Saved NEW best model (mAP@0.5: {best_map:.4f})")

    print(f"\nDone! Best model saved at: {os.path.join(args.save_dir, 'model_best.pth')}")


if __name__ == '__main__':
    main()
