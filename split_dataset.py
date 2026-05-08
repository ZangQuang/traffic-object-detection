"""
Chia bộ dữ liệu 4000 ảnh từ data/raw/ thành train/val (80:20)
sử dụng Stratified Split theo tổ hợp class để đảm bảo cân bằng.

Cách hoạt động:
1. Đọc tất cả ảnh và label từ data/raw/
2. Xác định "chữ ký tổ hợp" của mỗi ảnh (VD: "Car+Person", "Background")
3. Gom nhóm các ảnh cùng tổ hợp
4. Trong mỗi nhóm, xáo trộn ngẫu nhiên rồi chia 80/20
5. Copy file vào data/images/train, data/images/val, data/labels/train, data/labels/val
"""

import os
import shutil
import random
from collections import defaultdict

# ============================================================
# CẤU HÌNH
# ============================================================
SEED = 42
TRAIN_RATIO = 0.8  # 80% train, 20% val

RAW_IMG_DIR = "data/raw/images"
RAW_LBL_DIR = "data/raw/labels"

TRAIN_IMG_DIR = "data/images/train"
VAL_IMG_DIR = "data/images/val"
TRAIN_LBL_DIR = "data/labels/train"
VAL_LBL_DIR = "data/labels/val"

CLASS_NAMES = {
    0: "Person",
    1: "Car",
    2: "Bus",
    3: "Truck",
    4: "Motorcycle",
}

# ============================================================
# HÀM PHỤ TRỢ
# ============================================================

def get_class_combo(label_path):
    """
    Đọc file label và trả về tổ hợp class dưới dạng tuple đã sắp xếp.
    VD: (0, 1) nghĩa là ảnh chứa Person + Car
        ()     nghĩa là ảnh Background (không có vật thể)
    """
    classes = set()
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    class_id = int(line.split()[0])
                    classes.add(class_id)
    return tuple(sorted(classes))


def combo_to_name(combo):
    """Chuyển tuple class thành tên dễ đọc."""
    if len(combo) == 0:
        return "Background"
    return " + ".join([CLASS_NAMES.get(c, f"Cls{c}") for c in combo])


def clear_and_create_dir(dir_path):
    """Xóa sạch thư mục rồi tạo lại."""
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path, exist_ok=True)


# ============================================================
# MAIN
# ============================================================

def main():
    random.seed(SEED)

    # 1. Kiểm tra thư mục nguồn
    if not os.path.isdir(RAW_IMG_DIR):
        print(f"[LỖI] Không tìm thấy thư mục: {RAW_IMG_DIR}")
        return
    if not os.path.isdir(RAW_LBL_DIR):
        print(f"[LỖI] Không tìm thấy thư mục: {RAW_LBL_DIR}")
        return

    # 2. Liệt kê tất cả ảnh
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    all_images = sorted([
        f for f in os.listdir(RAW_IMG_DIR)
        if f.lower().endswith(valid_ext)
    ])
    print(f"Tổng số ảnh trong raw: {len(all_images)}")

    # 3. Gom nhóm theo tổ hợp class (Stratified Grouping)
    combo_groups = defaultdict(list)  # {combo_tuple: [img_name, ...]}

    for img_name in all_images:
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(RAW_LBL_DIR, base_name + ".txt")
        combo = get_class_combo(label_path)
        combo_groups[combo].append(img_name)

    print(f"Số tổ hợp class: {len(combo_groups)}")
    print("-" * 60)

    # 4. Xóa sạch và tạo lại thư mục đích
    for d in [TRAIN_IMG_DIR, VAL_IMG_DIR, TRAIN_LBL_DIR, VAL_LBL_DIR]:
        clear_and_create_dir(d)

    # 5. Stratified Split: chia từng nhóm theo tỉ lệ 80:20
    total_train = 0
    total_val = 0

    # Sắp xếp theo kích thước nhóm (lớn -> nhỏ) để in đẹp
    sorted_combos = sorted(combo_groups.items(), key=lambda x: len(x[1]), reverse=True)

    for combo, img_list in sorted_combos:
        random.shuffle(img_list)  # Xáo trộn ngẫu nhiên trong nhóm

        n = len(img_list)
        n_train = max(1, round(n * TRAIN_RATIO))  # Ít nhất 1 ảnh cho train

        # Nếu nhóm chỉ có 1 ảnh -> cho vào train
        if n == 1:
            n_train = 1
        # Nếu nhóm có >= 2 ảnh -> đảm bảo val có ít nhất 1
        elif n_train == n:
            n_train = n - 1

        train_imgs = img_list[:n_train]
        val_imgs = img_list[n_train:]

        name = combo_to_name(combo)
        print(f"  [{name:>45}]  Tổng: {n:>4}  |  Train: {len(train_imgs):>4}  |  Val: {len(val_imgs):>3}")

        # Copy file vào thư mục đích
        for img_name in train_imgs:
            base = os.path.splitext(img_name)[0]
            # Copy ảnh
            shutil.copy2(
                os.path.join(RAW_IMG_DIR, img_name),
                os.path.join(TRAIN_IMG_DIR, img_name)
            )
            # Copy label (nếu có)
            src_lbl = os.path.join(RAW_LBL_DIR, base + ".txt")
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, os.path.join(TRAIN_LBL_DIR, base + ".txt"))

        for img_name in val_imgs:
            base = os.path.splitext(img_name)[0]
            # Copy ảnh
            shutil.copy2(
                os.path.join(RAW_IMG_DIR, img_name),
                os.path.join(VAL_IMG_DIR, img_name)
            )
            # Copy label (nếu có)
            src_lbl = os.path.join(RAW_LBL_DIR, base + ".txt")
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, os.path.join(VAL_LBL_DIR, base + ".txt"))

        total_train += len(train_imgs)
        total_val += len(val_imgs)

    # 6. Thống kê kết quả
    print("=" * 60)
    print(f"KẾT QUẢ CHIA:")
    print(f"  Train: {total_train} ảnh ({total_train/len(all_images)*100:.1f}%)")
    print(f"  Val:   {total_val} ảnh ({total_val/len(all_images)*100:.1f}%)")
    print(f"  Tổng:  {total_train + total_val} ảnh")
    print("=" * 60)

    # 7. Kiểm chứng: đếm số instance mỗi class trong train và val
    print("\nKiểm chứng phân bố class:")
    for split_name, lbl_dir in [("Train", TRAIN_LBL_DIR), ("Val", VAL_LBL_DIR)]:
        class_counts = defaultdict(int)
        for lbl_file in os.listdir(lbl_dir):
            with open(os.path.join(lbl_dir, lbl_file), 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        cid = int(line.split()[0])
                        class_counts[cid] += 1

        total_instances = sum(class_counts.values())
        print(f"\n  [{split_name}] Tổng instances: {total_instances}")
        for cid in sorted(CLASS_NAMES.keys()):
            cnt = class_counts.get(cid, 0)
            pct = cnt / total_instances * 100 if total_instances > 0 else 0
            print(f"    {CLASS_NAMES[cid]:>12}: {cnt:>5} ({pct:>5.1f}%)")

    print("\nHoàn tất!")


if __name__ == "__main__":
    main()
