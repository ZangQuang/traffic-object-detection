# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import torchvision.transforms as T
# from PIL import Image
# import os
# from model import ResNetBackbone, NUM_CLASSES, CLASS_NAMES, IMAGE_SIZE

# # 1. Khởi tạo backbone (Giả sử bạn đã định nghĩa class ResNetBackbone)
# model = ResNetBackbone()
# model.eval()

# # 2. Đọc ảnh đầu vào
# img_path = 'sample/img_0331.jpg' # Thay bằng file của bạn
# image = Image.open(img_path).convert('RGB')

# # 3. Preprocess (giống hệt lúc train)
# transform = T.Compose([
#     T.Resize((640, 640)),
#     T.ToTensor(),
#     T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])
# input_tensor = transform(image).unsqueeze(0)

# # 4. Forward qua backbone
# with torch.no_grad():
#     c3, c4, c5 = model(input_tensor)

# # 5. Hàm xử lý và lưu ảnh
# def save_feature_map(feature_tensor, filename, title_prefix):
#     # Bước a: Chuyển từ tensor (1, C, H, W) sang (H, W) bằng cách lấy trung bình các kênh
#     # Việc lấy mean giúp ta thấy được "tổng thể" những gì các filter đang chú ý
#     heatmap = feature_tensor.squeeze(0).mean(dim=0).cpu().numpy()
    
#     # Bước b: Chuẩn hóa về khoảng [0, 1] để ảnh rõ nét hơn
#     heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
#     # Bước c: Lưu ảnh với colormap 'viridis' (xanh lá - vàng) hoặc 'jet' (đỏ - xanh dương)
#     plt.imsave(filename, heatmap, cmap='viridis')
#     print(f"Đã lưu: {filename}")

# # 6. Tiến hành xuất file
# save_feature_map(c3, 'output/fm_c3_1.png', 'C3')
# save_feature_map(c4, 'output/fm_c4_1.png', 'C4')
# save_feature_map(c5, 'output/fm_c5_1.png', 'C5')

# import torch
# import matplotlib.pyplot as plt
# import torchvision.transforms as T
# from PIL import Image
# from model import ResNetBackbone, NUM_CLASSES, CLASS_NAMES, IMAGE_SIZE

# # 1. Khởi tạo mô hình
# model = ResNetBackbone()
# model.eval() # Chuyển sang chế độ evaluation

# # 2. Load và tiền xử lý ảnh
# # Thay 'test.jpg' bằng đường dẫn ảnh của bạn
# img_path = 'sample/img_0331.jpg' 
# original_img = Image.open(img_path).convert('RGB')

# # Resize và Normalize giống với cách ResNet được train trên ImageNet
# transform = T.Compose([
#     T.Resize((640, 640)),
#     T.ToTensor(),
#     T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])

# # Thêm batch dimension: (3, 640, 640) -> (1, 3, 640, 640)
# input_tensor = transform(original_img).unsqueeze(0)

# # 3. Đưa ảnh qua backbone
# with torch.no_grad(): # Không cần tính gradient khi visualize
#     c3, c4, c5 = model(input_tensor)

# # 4. Hàm vẽ Feature Map
# def plot_feature_map(feature_tensor, title, ax):
#     # feature_tensor có shape: (1, C, H, W)
#     # Lấy ảnh đầu tiên trong batch, sau đó tính trung bình trên trục channel (dim=0)
#     # Kết quả sẽ là 1 ma trận 2D: (H, W)
#     heatmap = feature_tensor.squeeze(0).mean(dim=0).cpu().numpy()
    
#     # Hiển thị bằng matplotlib với dải màu viridis (hoặc 'jet')
#     im = ax.imshow(heatmap, cmap='viridis')
#     ax.set_title(title)
#     ax.axis('off')
#     return im

# # 5. Vẽ ảnh gốc và 3 feature maps cạnh nhau
# fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# # Ảnh gốc
# axes[0].imshow(original_img.resize((640, 640)))
# axes[0].set_title("Ảnh Gốc (640x640)")
# axes[0].axis('off')

# # C3, C4, C5
# plot_feature_map(c3, "C3 (128 ch, 80x80)\nPhát hiện vật nhỏ", axes[1])
# plot_feature_map(c4, "C4 (256 ch, 40x40)\nPhát hiện vật vừa", axes[2])
# plot_feature_map(c5, "C5 (512 ch, 20x20)\nPhát hiện vật lớn/Ngữ cảnh", axes[3])

# plt.tight_layout()
# plt.show()

import torch
import matplotlib.pyplot as plt
from model import ResNetBackbone
import torchvision.transforms as T
from PIL import Image

# --- BƯỚC 1: Khởi tạo 2 bản Backbone ---
# Bản gốc (ImageNet weights)
backbone_clean = ResNetBackbone() 
backbone_clean.eval()

# Bản đã qua huấn luyện của bạn
backbone_trained = ResNetBackbone()
checkpoint = torch.load('checkpoints/model_best.pth', map_location='cpu')

# Lọc trọng số backbone từ checkpoint (như bạn đã làm)
trained_weights = {k.replace('backbone.', ''): v for k, v in checkpoint.items() if k.startswith('backbone.')}
backbone_trained.load_state_dict(trained_weights)
backbone_trained.eval()

# --- BƯỚC 2: Chuẩn bị ảnh ---
img_path = 'sample/img_0216.jpg'
image = Image.open(img_path).convert('RGB')
transform = T.Compose([
    T.Resize((640, 640)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = transform(image).unsqueeze(0)

# --- BƯỚC 3: Forward qua cả 2 ---
with torch.no_grad():
    c3_clean, c4_clean, c5_clean = backbone_clean(input_tensor)
    c3_train, c4_train, c5_train = backbone_trained(input_tensor)

# --- BƯỚC 4: Hàm vẽ so sánh ---
def compare_maps(map_clean, map_train, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Dùng .max() để lấy tín hiệu rõ nhất
    heatmap_clean = map_clean.squeeze(0).max(dim=0)[0].cpu().numpy()
    heatmap_train = map_train.squeeze(0).max(dim=0)[0].cpu().numpy()
    
    axes[0].imshow(heatmap_clean, cmap='viridis')
    axes[0].set_title(f"{title} - Bản gốc (ImageNet)")
    axes[0].axis('off')
    
    axes[1].imshow(heatmap_train, cmap='viridis')
    axes[1].set_title(f"{title} - Sau khi Train 100 Epoch")
    axes[1].axis('off')
    
    plt.show()

# So sánh từng tầng
compare_maps(c3_clean, c3_train, "Feature Map C3")
compare_maps(c4_clean, c4_train, "Feature Map C4")
compare_maps(c5_clean, c5_train, "Feature Map C5")