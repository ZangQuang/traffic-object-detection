"""
Anchor Utilities - Tu viet tu dau
==================================
- Tao anchor boxes tai moi vi tri tren feature map
- Match anchors voi ground truth
- Decode du doan thanh toa do bbox
- NMS loai bo bbox trung lap
"""

import torch
import torchvision


def generate_anchors(image_size=640, feature_sizes=None, strides=None,
                     anchor_sizes=None, aspect_ratios=None):
    """
    Tao anchor boxes cho tat ca vi tri tren 3 scale (da bo P2).

    Moi vi tri tren feature map co 9 anchors:
      3 kich thuoc x 3 ty le = 9 anchor/vi tri

    Vi du voi input 640x640:
      P3 (80x80):   80*80*9   = 57600 anchors  (vat the nho: nguoi, xe may)
      P4 (40x40):   40*40*9   = 14400 anchors  (vat the vua: xe hoi)
      P5 (20x20):   20*20*9   =  3600 anchors  (vat the lon: xe bus, xe tai)
      Tong:                     75,600 anchors  (giam 4x so voi 306K)

    Ly do bo P2:
      - Dataset khong co vat the nho < 32px (0% small objects)
      - P2 tao 230K anchors nhung chi co ~105 positive/anh (0.045%)
      - Giu P2: ty le neg:pos = 347:1  |  Bo P2: ty le neg:pos = 95:1

    Returns:
        anchors: (75600, 4) tensor [x1, y1, x2, y2] toa do tuyet doi
    """
    if feature_sizes is None:
        # Bo P2 (stride=4): chi giu P3, P4, P5
        feature_sizes = [image_size // 8, image_size // 16, image_size // 32]
    if strides is None:
        strides = [8, 16, 32]              # P3, P4, P5
    if anchor_sizes is None:
        anchor_sizes = [
            [32, 64, 128],    # P3: vat the nho (nguoi, xe may)
            [64, 128, 256],   # P4: vat the vua (xe hoi, xe may gan)
            [128, 256, 512],  # P5: vat the lon (xe bus, xe tai)
        ]
    if aspect_ratios is None:
        aspect_ratios = [0.5, 1.0, 2.0]   # ngang, vuong, doc

    all_anchors = []

    for feat_size, stride, sizes in zip(feature_sizes, strides, anchor_sizes):
        # Tao grid cac tam anchor
        shifts_x = (torch.arange(feat_size) + 0.5) * stride
        shifts_y = (torch.arange(feat_size) + 0.5) * stride
        shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')
        shift_x = shift_x.reshape(-1)  # (feat_size^2,)
        shift_y = shift_y.reshape(-1)

        # Tao anchor tai moi vi tri
        for size in sizes:
            for ratio in aspect_ratios:
                # Tinh width, height cua anchor
                w = size * (ratio ** 0.5)
                h = size / (ratio ** 0.5)

                # Chuyen sang [x1, y1, x2, y2]
                x1 = shift_x - w / 2
                y1 = shift_y - h / 2
                x2 = shift_x + w / 2
                y2 = shift_y + h / 2

                anchor = torch.stack([x1, y1, x2, y2], dim=1)  # (feat^2, 4)
                all_anchors.append(anchor)

    anchors = torch.cat(all_anchors, dim=0)

    # Clamp trong pham vi anh
    anchors = anchors.clamp(min=0, max=image_size)

    return anchors


def compute_iou(boxes1, boxes2):
    """
    Tinh IoU giua 2 tap bbox.
    boxes1: (N, 4), boxes2: (M, 4) format [x1, y1, x2, y2]
    Returns: (N, M) IoU matrix
    """
    x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-7)


def match_anchors(anchors, gt_boxes, gt_labels, pos_iou=0.4, neg_iou=0.3):
    """
    Match anchors voi ground truth boxes.

    Quy tac:
      - IoU >= 0.5 voi bat ky GT nao -> POSITIVE (anchor phu trach detect GT do)
      - IoU < 0.4 voi tat ca GT      -> NEGATIVE (background)
      - 0.4 <= IoU < 0.5             -> IGNORE (khong tinh loss)

    Args:
        anchors:   (N, 4) tat ca anchor boxes
        gt_boxes:  (M, 4) ground truth boxes
        gt_labels: (M,)   ground truth class labels (1-6)

    Returns:
        cls_targets: (N,) class label cho moi anchor (-1 = ignore, 0 = bg, 1-6 = class)
        reg_targets: (N, 4) bbox offset targets cho moi anchor
    """
    N = anchors.shape[0]
    device = anchors.device
    cls_targets = torch.zeros(N, dtype=torch.long, device=device)       # Mac dinh: background (0)
    reg_targets = torch.zeros(N, 4, dtype=torch.float32, device=device)

    if len(gt_boxes) == 0:
        return cls_targets, reg_targets

    # Tinh IoU giua tat ca anchors va GT
    ious = compute_iou(anchors, gt_boxes)  # (N, M)

    # Moi anchor -> GT co IoU cao nhat
    max_iou, matched_gt_idx = ious.max(dim=1)  # (N,)

    # Gan nhan
    cls_targets[max_iou < neg_iou] = 0     # Background
    cls_targets[(max_iou >= neg_iou) & (max_iou < pos_iou)] = -1  # Ignore
    cls_targets[max_iou >= pos_iou] = gt_labels[matched_gt_idx[max_iou >= pos_iou]]

    # Dam bao moi GT co it nhat 1 anchor positive
    best_anchor_per_gt = ious.argmax(dim=0)  # (M,)
    for gt_idx, anchor_idx in enumerate(best_anchor_per_gt):
        cls_targets[anchor_idx] = gt_labels[gt_idx]

    # Tinh regression targets cho positive anchors
    pos_mask = cls_targets > 0
    if pos_mask.any():
        pos_anchors = anchors[pos_mask]
        pos_gt = gt_boxes[matched_gt_idx[pos_mask]]
        reg_targets[pos_mask] = encode_boxes(pos_gt, pos_anchors)

    return cls_targets, reg_targets


def encode_boxes(gt_boxes, anchors):
    """
    Ma hoa GT box thanh offset so voi anchor.
    dx = (gt_cx - a_cx) / a_w
    dy = (gt_cy - a_cy) / a_h
    dw = log(gt_w / a_w)
    dh = log(gt_h / a_h)
    """
    # Anchor: x1y1x2y2 -> cxcywh
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2
    a_w = anchors[:, 2] - anchors[:, 0]
    a_h = anchors[:, 3] - anchors[:, 1]

    # GT: x1y1x2y2 -> cxcywh
    g_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
    g_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
    g_w = gt_boxes[:, 2] - gt_boxes[:, 0]
    g_h = gt_boxes[:, 3] - gt_boxes[:, 1]

    dx = (g_cx - a_cx) / (a_w + 1e-7)
    dy = (g_cy - a_cy) / (a_h + 1e-7)
    dw = torch.log(g_w / (a_w + 1e-7) + 1e-7)
    dh = torch.log(g_h / (a_h + 1e-7) + 1e-7)

    return torch.stack([dx, dy, dw, dh], dim=1)


def decode_boxes(offsets, anchors):
    """
    Giai ma offset thanh toa do bbox tuyet doi.
    Nguoc lai cua encode_boxes.
    """
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2
    a_w = anchors[:, 2] - anchors[:, 0]
    a_h = anchors[:, 3] - anchors[:, 1]

    pred_cx = offsets[:, 0] * a_w + a_cx
    pred_cy = offsets[:, 1] * a_h + a_cy
    pred_w = torch.exp(offsets[:, 2].clamp(max=4.0)) * a_w
    pred_h = torch.exp(offsets[:, 3].clamp(max=4.0)) * a_h

    x1 = pred_cx - pred_w / 2
    y1 = pred_cy - pred_h / 2
    x2 = pred_cx + pred_w / 2
    y2 = pred_cy + pred_h / 2

    return torch.stack([x1, y1, x2, y2], dim=1)


def post_process(cls_logits, reg_offsets, anchors,
                 conf_thresh=0.5, nms_thresh=0.5, max_detections=100,
                 pre_nms_topk=1000):
    """
    Xu ly output cua model thanh ket qua cuoi cung.

    1. Decode bbox offsets thanh toa do tuyet doi
    2. Loc theo confidence threshold
    3. Pre-NMS: chi giu top-K boxes (tranh OOM voi 306K anchors)
    4. NMS loai bo bbox trung lap
    5. Tra ve top-k detections

    Args:
        cls_logits:  (N, num_classes) raw logits
        reg_offsets: (N, 4) predicted offsets
        anchors:     (N, 4) anchor boxes
        pre_nms_topk: gioi han so boxes truoc NMS (mac dinh 1000)
                      Voi P2 (306K anchors), neu khong gioi han
                      NMS se can tinh IoU matrix qua lon -> OOM

    Returns:
        boxes:  (D, 4) detected boxes [x1, y1, x2, y2]
        labels: (D,) class labels
        scores: (D,) confidence scores
    """
    # Tinh class scores tu logits
    scores = cls_logits.sigmoid()  # (N, C)

    # Decode boxes
    boxes = decode_boxes(reg_offsets, anchors)  # (N, 4)

    # Clamp boxes trong anh
    boxes = boxes.clamp(min=0)

    # Tim class co score cao nhat cho moi anchor
    max_scores, class_ids = scores.max(dim=1)  # (N,)

    # Loc theo confidence
    keep = max_scores > conf_thresh
    boxes = boxes[keep]
    max_scores = max_scores[keep]
    class_ids = class_ids[keep]

    if len(boxes) == 0:
        return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0)

    # Pre-NMS: chi giu top-K boxes co score cao nhat
    # Tranh OOM khi NMS phai tinh IoU matrix (K x K)
    if len(boxes) > pre_nms_topk:
        topk_scores, topk_idx = max_scores.topk(pre_nms_topk)
        boxes = boxes[topk_idx]
        max_scores = topk_scores
        class_ids = class_ids[topk_idx]

    # Class labels: +1 de khop voi GT format (1-6)
    class_ids = class_ids + 1

    # NMS theo tung class (chay tren CPU de tranh OOM GPU)
    keep = torchvision.ops.batched_nms(
        boxes.cpu(), max_scores.cpu(), class_ids.cpu(), nms_thresh
    )
    keep = keep[:max_detections]

    return boxes[keep], class_ids[keep], max_scores[keep]
