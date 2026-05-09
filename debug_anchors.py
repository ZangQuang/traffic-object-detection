"""
Debug: Dem so luong Positive / Ignore / Negative anchors
=========================================================
Chay: python debug_anchors.py
"""

import torch
import statistics
from anchors import generate_anchors, match_anchors
from dataset import TrafficDataset
from model import IMAGE_SIZE, CLASS_NAMES

# ── Cau hinh ──────────────────────────────────────────────────────
N_SAMPLES = 50          # Kiem tra tren bao nhieu anh
DATA_PATH  = "data"     # Thu muc data
# ──────────────────────────────────────────────────────────────────

ds      = TrafficDataset(f"{DATA_PATH}/images/train",
                         f"{DATA_PATH}/labels/train", train=False)
anchors = generate_anchors(image_size=IMAGE_SIZE)

level_sizes = [160*160*9, 80*80*9, 40*40*9, 20*20*9]
level_names = ["P2 (stride=4,  vat nho nhat)",
               "P3 (stride=8,  vat nho)",
               "P4 (stride=16, vat vua)",
               "P5 (stride=32, vat lon)"]

# Bộ đếm tổng
total_pos    = 0
total_ign    = 0
total_neg    = 0
total_anchors= anchors.shape[0]
pos_per_level = [0] * 4
ign_per_level = [0] * 4
neg_per_level = [0] * 4

# Thống kê GT box
all_ws, all_hs  = [], []
all_max_ious    = []   # IoU cao nhất của mỗi GT box với bất kỳ anchor nào
pos_per_class   = {c: 0 for c in CLASS_NAMES}

n_samples = min(N_SAMPLES, len(ds))
n_empty   = 0   # ảnh không có GT nào

print(f"Dang phan tich {n_samples} anh...")
print(f"Tong anchors/anh: {total_anchors:,}\n")

for i in range(n_samples):
    img, target = ds[i]
    gt_boxes  = target["boxes"]
    gt_labels = target["labels"]

    if len(gt_boxes) == 0:
        n_empty += 1
        continue

    ct, rt = match_anchors(anchors, gt_boxes, gt_labels)

    # Đếm Positive / Ignore / Negative
    pos = (ct > 0).sum().item()
    ign = (ct == -1).sum().item()
    neg = (ct == 0).sum().item()
    total_pos += pos
    total_ign += ign
    total_neg += neg

    # Đếm theo từng FPN level
    start = 0
    for j, size in enumerate(level_sizes):
        end = start + size
        pos_per_level[j] += (ct[start:end] > 0).sum().item()
        ign_per_level[j] += (ct[start:end] == -1).sum().item()
        neg_per_level[j] += (ct[start:end] == 0).sum().item()
        start = end

    # Thống kê theo class
    for cls_idx, name in enumerate(CLASS_NAMES):
        cls_id = cls_idx + 1   # label 1-based
        pos_per_class[name] += (ct == cls_id).sum().item()

    # Kích thước GT box
    ws = (gt_boxes[:, 2] - gt_boxes[:, 0]).tolist()
    hs = (gt_boxes[:, 3] - gt_boxes[:, 1]).tolist()
    all_ws.extend(ws)
    all_hs.extend(hs)

# ── In kết quả ────────────────────────────────────────────────────
n_valid = n_samples - n_empty   # ảnh có GT

print("=" * 60)
print(f"  THONG KE TREN {n_valid} ANH CO OBJECT ({n_empty} anh rong)")
print("=" * 60)

avg_pos = total_pos / max(n_valid, 1)
avg_ign = total_ign / max(n_valid, 1)
avg_neg = total_neg / max(n_valid, 1)
total   = avg_pos + avg_ign + avg_neg

print(f"\n[Trung binh moi anh] (tong {total_anchors:,} anchors)")
print(f"  POSITIVE : {avg_pos:6.1f}  ({100*avg_pos/total:.3f}%)")
print(f"  IGNORE   : {avg_ign:6.1f}  ({100*avg_ign/total:.3f}%)")
print(f"  NEGATIVE : {avg_neg:6.1f}  ({100*avg_neg/total:.3f}%)")

# Chẩn đoán
print()
if avg_pos < 10:
    print("  [!!] RAT IT positive! Nen ha pos_iou xuong 0.35-0.4")
elif avg_pos < 50:
    print("  [!]  It positive. Can nhac ha pos_iou xuong 0.4")
else:
    print("  [OK] So positive on dinh")

print(f"\n[Phan bo theo FPN Level] (trung binh/anh)")
print(f"  {'Level':<30}  {'POS':>6}  {'IGN':>6}  {'NEG':>8}")
print(f"  {'-'*55}")
for j, name in enumerate(level_names):
    p = pos_per_level[j] / max(n_valid, 1)
    ig= ign_per_level[j] / max(n_valid, 1)
    ng= neg_per_level[j] / max(n_valid, 1)
    print(f"  {name:<30}  {p:6.1f}  {ig:6.1f}  {ng:8.1f}")

print(f"\n[Positive theo tung class] (tong {n_valid} anh)")
for name, cnt in pos_per_class.items():
    avg = cnt / max(n_valid, 1)
    print(f"  {name:<12}: {cnt:5d} total  ({avg:.1f}/anh)")

# Kích thước GT box
if all_ws:
    areas = [w * h for w, h in zip(all_ws, all_hs)]
    small  = sum(1 for a in areas if a < 32*32)
    medium = sum(1 for a in areas if 32*32 <= a < 96*96)
    large  = sum(1 for a in areas if a >= 96*96)
    total_obj = len(areas)

    print(f"\n[Kich thuoc GT boxes - tren {total_obj} objects]")
    print(f"  Width  : min={min(all_ws):5.0f}px  "
          f"median={statistics.median(all_ws):5.0f}px  "
          f"max={max(all_ws):5.0f}px")
    print(f"  Height : min={min(all_hs):5.0f}px  "
          f"median={statistics.median(all_hs):5.0f}px  "
          f"max={max(all_hs):5.0f}px")
    print(f"  Small  (<32x32)  : {small:4d}  ({100*small/total_obj:.1f}%)")
    print(f"  Medium (32-96px) : {medium:4d}  ({100*medium/total_obj:.1f}%)")
    print(f"  Large  (>96x96)  : {large:4d}  ({100*large/total_obj:.1f}%)")

    if small / max(total_obj, 1) > 0.4:
        print("\n  [!]  Hon 40% object la SMALL -> can P2, anchor nho, pos_iou thap hon")
    else:
        print("\n  [OK] Phan bo kich thuoc on")
