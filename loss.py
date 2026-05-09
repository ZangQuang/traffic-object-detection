"""
Detection Loss - Tu viet tu dau (v2: Vectorized + GIoU)
=======================================================
Focal Loss (classification) + GIoU Loss (bbox regression)

Nang cap so voi v1:
  1. Vectorized: Bo vong lap for, tinh toan tren toan batch cung luc
  2. GIoU Loss: Toi uu truc tiep dien tich giao thay vi tung toa do doc lap
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss cho classification.
    Giai quyet van de mat can bang giua positive/negative anchors.

    Trong 75600 anchors, chi co ~10-50 la positive (chua vat the),
    con lai la negative (background). Focal Loss giam loss cho
    cac mau de (background ro rang) va tap trung vao mau kho.

    FL(p) = -alpha * (1-p)^gamma * log(p)
    """

    def __init__(self, alpha=0.25, gamma=2.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        """
        Args:
            logits:  (N, C) raw predictions
            targets: (N, C) one-hot targets
        Returns:
            loss: scalar
        """
        p = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')

        # Focal weight: giam loss cho mau de
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        loss = alpha_t * focal_weight * ce
        return loss.sum()

    def forward_per_sample(self, logits, targets):
        """Tra ve loss tung sample (khong sum), dung cho Hard Negative Mining.
        Output: (N,) loss cua tung sample."""
        p = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * focal_weight * ce
        return loss.sum(dim=1)  # (N,) - sum theo C classes, giu nguyen N samples


def ciou_loss(pred_offsets, target_offsets, anchors):
    """
    Complete IoU Loss - Nang cap tu GIoU.

    CIoU = IoU - (distance^2 / diagonal^2) - alpha * v

    So voi GIoU, CIoU them 2 thanh phan:
    ─────────────────────────────────────
    1. DISTANCE PENALTY: (khoang cach tam)^2 / (duong cheo enclosing box)^2
       -> Phat khi tam predicted box xa tam GT box
       -> Huong dan model dich chuyen box ve dung vi tri

    2. ASPECT RATIO PENALTY: alpha * v
       v = (4/pi^2) * (arctan(gt_w/gt_h) - arctan(pred_w/pred_h))^2
       -> Phat khi ti le chieu dai/rong cua predicted box khac GT
       -> Huong dan model chinh hinh dang box cho dung

    Vi du truc quan:
      GIoU:  2 box cung IoU=0.5 nhung lech ngang vs lech doc -> cung loss
      CIoU:  Box lech xa tam -> phat nhieu hon, box sai ti le -> phat them
             -> Model duoc huong dan chinh xac hon ve CA vi tri LAN hinh dang

    Args:
        pred_offsets:   (M, 4) predicted offsets [dx, dy, dw, dh]
        target_offsets: (M, 4) target offsets [dx, dy, dw, dh]
        anchors:        (M, 4) anchor boxes [x1, y1, x2, y2]

    Returns:
        loss: scalar CIoU loss
    """
    import math

    # ---- Buoc 1: Decode offsets thanh toa do tuyet doi ----
    # Anchor center + size
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2
    a_w = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-6)
    a_h = (anchors[:, 3] - anchors[:, 1]).clamp(min=1e-6)

    # Decode predicted box
    pred_cx = pred_offsets[:, 0] * a_w + a_cx
    pred_cy = pred_offsets[:, 1] * a_h + a_cy
    pred_w = torch.exp(pred_offsets[:, 2].clamp(max=4.0)) * a_w
    pred_h = torch.exp(pred_offsets[:, 3].clamp(max=4.0)) * a_h

    pred_x1 = pred_cx - pred_w / 2
    pred_y1 = pred_cy - pred_h / 2
    pred_x2 = pred_cx + pred_w / 2
    pred_y2 = pred_cy + pred_h / 2

    # Decode target box
    gt_cx = target_offsets[:, 0] * a_w + a_cx
    gt_cy = target_offsets[:, 1] * a_h + a_cy
    gt_w = torch.exp(target_offsets[:, 2].clamp(max=4.0)) * a_w
    gt_h = torch.exp(target_offsets[:, 3].clamp(max=4.0)) * a_h

    gt_x1 = gt_cx - gt_w / 2
    gt_y1 = gt_cy - gt_h / 2
    gt_x2 = gt_cx + gt_w / 2
    gt_y2 = gt_cy + gt_h / 2

    # ---- Buoc 2: Tinh IoU ----
    inter_x1 = torch.max(pred_x1, gt_x1)
    inter_y1 = torch.max(pred_y1, gt_y1)
    inter_x2 = torch.min(pred_x2, gt_x2)
    inter_y2 = torch.min(pred_y2, gt_y2)

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * \
                 (inter_y2 - inter_y1).clamp(min=0)

    pred_area = pred_w * pred_h
    gt_area = gt_w * gt_h
    union_area = pred_area + gt_area - inter_area + 1e-7

    iou = inter_area / union_area

    # ---- Buoc 3: Distance Penalty ----
    # Khoang cach binh phuong giua tam 2 box
    center_dist = (pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2

    # Duong cheo binh phuong cua enclosing box (hop nho nhat chua ca 2 box)
    encl_x1 = torch.min(pred_x1, gt_x1)
    encl_y1 = torch.min(pred_y1, gt_y1)
    encl_x2 = torch.max(pred_x2, gt_x2)
    encl_y2 = torch.max(pred_y2, gt_y2)
    encl_diagonal = (encl_x2 - encl_x1) ** 2 + (encl_y2 - encl_y1) ** 2 + 1e-7

    # distance_penalty = d^2 / c^2 (nho la tot, 0 khi 2 tam trung nhau)
    distance_penalty = center_dist / encl_diagonal

    # ---- Buoc 4: Aspect Ratio Penalty ----
    # v = do khac biet ve ti le w/h giua predicted va GT
    # Dung arctan de so sanh goc nghieng cua 2 box
    v = (4 / (math.pi ** 2)) * (
        torch.atan(gt_w / (gt_h + 1e-7)) - torch.atan(pred_w / (pred_h + 1e-7))
    ) ** 2

    # alpha = trong so can bang, tang len khi IoU cao
    # Khi IoU thap: uu tien tang dien tich giao truoc
    # Khi IoU cao:  uu tien chinh ti le aspect ratio
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)

    # ---- Buoc 5: CIoU ----
    # CIoU = IoU - distance_penalty - alpha * v
    ciou = iou - distance_penalty - alpha * v

    # Loss = 1 - CIoU (range [0, 2], thap la tot)
    loss = (1 - ciou).sum()

    return loss


class DetectionLoss(nn.Module):
    """
    Tong hop loss cho object detection (v3: Vectorized + CIoU).

    Total Loss = Focal Loss (cls) + lambda * CIoU Loss (reg)

    Nang cap so voi v2:
    ───────────────────
    1. VECTORIZED: Flatten (B, N, ...) -> (B*N, ...)
       Tinh toan tren toan bo batch 1 lan, khong dung for loop.
       -> Tang toc 2-3x tren GPU.

    2. CIoU LOSS thay GIoU:
       Them penalty cho khoang cach tam + ti le aspect ratio.
       -> Bbox chinh xac hon ve ca vi tri lan hinh dang.
    """

    def __init__(self, num_classes=5, reg_weight=2.0):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.5)
        self.num_classes = num_classes
        self.reg_weight = reg_weight

    def forward(self, cls_logits, reg_offsets, cls_targets, reg_targets,
                anchors=None):
        """
        Args:
            cls_logits:  (B, N, C) predicted class logits
            reg_offsets: (B, N, 4) predicted bbox offsets
            cls_targets: (B, N)    target labels (-1=ignore, 0=bg, 1-6=class)
            reg_targets: (B, N, 4) target bbox offsets
            anchors:     (N, 4)    anchor boxes (can thiet cho GIoU)

        Returns:
            total_loss, cls_loss, reg_loss
        """
        B, N, C = cls_logits.shape

        # ══════════════════════════════════════════════════════
        # VECTORIZED: Flatten toan bo batch thanh 1 chieu
        # (B, N, ...) -> (B*N, ...)
        # Moi phep tinh deu la ma tran, khong co for loop
        # ══════════════════════════════════════════════════════

        cls_logits_flat = cls_logits.reshape(B * N, C)       # (B*N, C)
        reg_offsets_flat = reg_offsets.reshape(B * N, 4)      # (B*N, 4)
        cls_targets_flat = cls_targets.reshape(B * N)         # (B*N,)
        reg_targets_flat = reg_targets.reshape(B * N, 4)      # (B*N, 4)

        # Tao anchor flat: lap lai anchors cho moi anh trong batch
        # anchors (N, 4) -> (B*N, 4)
        if anchors is not None:
            anchors_flat = anchors.unsqueeze(0).expand(B, -1, -1).reshape(B * N, 4)
        else:
            anchors_flat = None

        # ---- Mask: valid (khong ignore) va positive ----
        valid_mask = cls_targets_flat >= 0           # (B*N,) bool
        pos_mask = cls_targets_flat > 0              # (B*N,) bool
        num_pos = pos_mask.sum().clamp(min=1).float()

        # ════════════════════════════════════
        # CLASSIFICATION LOSS (Focal Loss + Hard Negative Mining)
        # Voi 306K anchors (P2), neu tinh loss tren tat ca ~300K negatives
        # thi gradient bi "dim" boi background -> model khong hoc duoc.
        # Giai phap: chi giu lai top negatives co loss cao nhat (hard negatives)
        # Ti le neg:pos = 3:1 (giong SSD, Faster R-CNN)
        # ════════════════════════════════════

        # Lay valid anchors
        cls_valid = cls_logits_flat[valid_mask]       # (V, C)
        ct_valid = cls_targets_flat[valid_mask]        # (V,)

        # Tao one-hot targets
        one_hot = torch.zeros_like(cls_valid)          # (V, C) = all zeros
        pos_in_valid = ct_valid > 0                    # positive trong so valid
        if pos_in_valid.any():
            one_hot[pos_in_valid] = F.one_hot(
                ct_valid[pos_in_valid] - 1, C          # class 1-6 -> index 0-5
            ).to(cls_valid.dtype)

        # Hard Negative Mining: chi giu 3*num_pos negatives co loss cao nhat
        # Vi du: 100 positives -> giu 300 negatives kho nhat (tong 400 samples)
        # thay vi 300,000 negatives lam loang gradient
        neg_in_valid = ct_valid == 0
        if neg_in_valid.any():
            max_neg = int(num_pos.item() * 3)  # Ti le neg:pos = 3:1
            num_neg = neg_in_valid.sum().item()
            if num_neg > max_neg and max_neg > 0:
                # Tinh loss cua tung negative, chon top-k cao nhat
                with torch.no_grad():
                    neg_loss_each = self.focal_loss.forward_per_sample(
                        cls_valid[neg_in_valid], one_hot[neg_in_valid]
                    )
                    _, topk_idx = neg_loss_each.topk(max_neg)

                # Tao mask: giu positives + top-k negatives
                keep_mask = pos_in_valid.clone()
                neg_indices = torch.where(neg_in_valid)[0]
                keep_mask[neg_indices[topk_idx]] = True

                cls_valid = cls_valid[keep_mask]
                one_hot = one_hot[keep_mask]

        cls_loss = self.focal_loss(cls_valid, one_hot) / num_pos

        # ════════════════════════════════════
        # REGRESSION LOSS (CIoU hoac Smooth L1)
        # Chi tinh tren positive anchors
        # ════════════════════════════════════

        if pos_mask.any():
            pred_pos = reg_offsets_flat[pos_mask]       # (P, 4)
            target_pos = reg_targets_flat[pos_mask]     # (P, 4)

            if anchors_flat is not None:
                # CIoU Loss: toi uu dien tich giao + khoang cach tam + ti le w/h
                anchors_pos = anchors_flat[pos_mask]    # (P, 4)
                reg_loss = self.reg_weight * ciou_loss(
                    pred_pos, target_pos, anchors_pos
                ) / num_pos
            else:
                # Fallback: Smooth L1 neu khong co anchors
                reg_loss = self.reg_weight * F.smooth_l1_loss(
                    pred_pos, target_pos, reduction='sum'
                ) / num_pos
        else:
            reg_loss = torch.tensor(0.0, device=cls_logits.device)

        total_loss = cls_loss + reg_loss

        return total_loss, cls_loss, reg_loss
