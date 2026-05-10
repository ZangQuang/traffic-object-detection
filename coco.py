import fiftyone as fo
import fiftyone.zoo as foz

# Định nghĩa các class cần cào
target_classes = ['person', 'car', 'bus', 'truck', 'motorcycle']
num_images = 50000

# Tải dataset từ COCO-2017 (tập train)
dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections"],
    classes=target_classes,
    max_samples=num_images,
)

dataset = dataset.filter_labels(
    "ground_truth", 
    fo.ViewField("label").is_in(target_classes)
)

print("\n--- Thông tin Dataset ---")
print(dataset)

# Xuất dataset ra thư mục trên máy tính để sử dụng
export_dir = "./data/coco_2017"

dataset.export(
    export_dir=export_dir,
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth",
    classes=target_classes,
)
