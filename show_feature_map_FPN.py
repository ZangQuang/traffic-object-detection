# import torch
# import torch.nn as nn
# import torchvision.transforms as T
# from PIL import Image
# import matplotlib.pyplot as plt
# from model import FPN, ResNetBackbone  # Đảm bảo bạn đã import đúng từ file model.py của bạn

# # 0. Load model
# model = ResNetBackbone()
# fpn = FPN(in_channels_list=[128, 256, 512], out_channels=256)

# # Load trọng số Pretrain nếu cần (Comment nếu bạn đã load ở bước khác)
# # checkpoint = torch.load('best_model.pth')
# # model.load_state_dict(checkpoint['backbone_state_dict'])
# # fpn.load_state_dict(checkpoint['fpn_state_dict'])

# model.eval()
# fpn.eval()

# # Load và tiền xử lý ảnh
# img_path = 'sample/img_0331.jpg' # Đảm bảo file này tồn tại
# image = Image.open(img_path).convert('RGB')

# transform = T.Compose([
#     T.Resize((640, 640)),
#     T.ToTensor(),
#     T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])
# input_tensor = transform(image).unsqueeze(0)

# # ==========================================
# # PHẦN ĐÃ ĐƯỢC SỬA: Thêm bước 1 để sinh c3, c4, c5
# # ==========================================
# with torch.no_grad():
#     # 1. Đưa ảnh qua Backbone trước
#     c3, c4, c5 = model(input_tensor)
    
#     # 2. Đưa các feature maps C3, C4, C5 qua FPN
#     p3, p4, p5 = fpn(c3, c4, c5)

# # 3. Hàm xử lý và lưu ảnh
# def save_feature_map(feature_tensor, filename, title_prefix):
#     # Lấy trung bình dọc theo 256 kênh
#     heatmap = feature_tensor.squeeze(0).mean(dim=0).cpu().numpy()
    
#     # Chuẩn hóa về khoảng [0, 1]
#     heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
#     # Lưu bằng matplotlib với dải màu 'viridis'
#     plt.imsave(filename, heatmap, cmap='viridis')
#     print(f"Đã lưu thành công: {filename} - Kích thước: {heatmap.shape}")

# # 4. Tiến hành xuất 3 file ảnh của FPN
# save_feature_map(p3, 'output/fp_p3_1.png', 'P3 (256 ch, 80x80)')
# save_feature_map(p4, 'output/fp_p4_1.png', 'P4 (256 ch, 40x40)')
# save_feature_map(p5, 'output/fp_p5_1.png', 'P5 (256 ch, 20x20)')

import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt

# Đảm bảo bạn đã import đúng từ file model.py của bạn
from model import FPN, ResNetBackbone  

# 0. Khởi tạo model
# model = ResNetBackbone()
# fpn = FPN(in_channels_list=[128, 256, 512], out_channels=256)

# # Load trọng số Pretrain nếu cần (Comment nếu bạn đã load ở bước khác)
# checkpoint = torch.load('checkpoints/model_best.pth', map_location='cpu', weights_only=True)
# backbone_state_dict = {k.replace('backbone.', ''): v for k, v in checkpoint.items() if k.startswith('backbone.')}
# fpn_state_dict = {k.replace('fpn.', ''): v for k, v in checkpoint.items() if k.startswith('fpn.')}
# model.load_state_dict(backbone_state_dict)
# fpn.load_state_dict(fpn_state_dict)

# # Chuyển sang chế độ evaluation
# model.eval()
# fpn.eval()

# 0. Khởi tạo model
model = ResNetBackbone()
fpn = FPN(in_channels_list=[128, 256, 512], out_channels=256)

# ==========================================
# KHU VỰC DEBUG: KIỂM TRA QUÁ TRÌNH LOAD TRỌNG SỐ
# ==========================================

# 1. Lưu lại trọng số ngẫu nhiên ban đầu của FPN để lát so sánh
weight_before_load = fpn.lateral_c5.weight.clone()

# 2. Load file checkpoint
checkpoint = torch.load('checkpoints/model_best.pth', map_location='cpu', weights_only=True)

# 3. Kiểm tra cấu trúc file checkpoint
print("=== DEBUG INFO ===")
print("1. Các keys chính trong file checkpoint:", list(checkpoint.keys()))

# Nếu checkpoint có chứa 'model_state_dict', ta phải trỏ vào đó trước
if 'model_state_dict' in checkpoint:
    state_dict_to_load = checkpoint['model_state_dict']
    print("-> Đã trỏ vào 'model_state_dict'.")
elif 'state_dict' in checkpoint:
    state_dict_to_load = checkpoint['state_dict']
    print("-> Đã trỏ vào 'state_dict'.")
else:
    state_dict_to_load = checkpoint # Trực tiếp là state_dict
    print("-> File checkpoint trực tiếp là state_dict.")

# 4. Tách weights cho Backbone và FPN
backbone_state_dict = {k.replace('backbone.', ''): v for k, v in state_dict_to_load.items() if k.startswith('backbone.')}
fpn_state_dict = {k.replace('fpn.', ''): v for k, v in state_dict_to_load.items() if k.startswith('fpn.')}

print(f"2. Số lượng layers Backbone tìm thấy: {len(backbone_state_dict)}")
print(f"3. Số lượng layers FPN tìm thấy: {len(fpn_state_dict)}")

# 5. Load vào model
if len(backbone_state_dict) > 0:
    model.load_state_dict(backbone_state_dict, strict=False)
else:
    print("❌ CẢNH BÁO: Không tìm thấy trọng số nào cho Backbone!")

if len(fpn_state_dict) > 0:
    fpn.load_state_dict(fpn_state_dict, strict=False)
else:
    print("❌ CẢNH BÁO: Không tìm thấy trọng số nào cho FPN. Bạn cần check lại prefix 'fpn.' lúc save model!")

# 6. Kiểm tra sự thay đổi của trọng số
weight_after_load = fpn.lateral_c5.weight.clone()
is_changed = not torch.equal(weight_before_load, weight_after_load)

if is_changed:
    print("✅ KẾT LUẬN: Trọng số FPN ĐÃ ĐƯỢC LOAD THÀNH CÔNG (Giá trị đã thay đổi so với lúc khởi tạo).")
else:
    print("❌ KẾT LUẬN: TRỌNG SỐ FPN CHƯA ĐƯỢC LOAD (Vẫn đang dùng random weights).")
print("==================\n")

# Chuyển sang chế độ evaluation
model.eval()
fpn.eval()

# 1. Load và tiền xử lý ảnh
img_path = 'sample/img_0216.jpg'  # Đảm bảo file này tồn tại
original_img = Image.open(img_path).convert('RGB')

transform = T.Compose([
    T.Resize((640, 640)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = transform(original_img).unsqueeze(0)

# 2. Forward qua Backbone và FPN
with torch.no_grad():
    # Đi qua Backbone trước
    c3, c4, c5 = model(input_tensor)
    
    # Tiếp tục đi qua FPN
    p3, p4, p5 = fpn(c3, c4, c5)

# 3. Hàm hiển thị Feature Map
def plot_feature_map(feature_tensor, title, ax):
    # feature_tensor có shape: (1, C, H, W)
    # Lấy ảnh đầu tiên trong batch, sau đó tính trung bình trên trục channel (dim=0)
    # Kết quả sẽ là 1 ma trận 2D: (H, W)
    heatmap = feature_tensor.squeeze(0).max(dim=0).values.cpu().numpy()
    # heatmap = feature_tensor[0, 10, :, :].cpu().numpy()
    # heatmap = feature_tensor.squeeze(0).mean(dim=0).cpu().numpy()
    
    # Hiển thị bằng matplotlib với dải màu viridis
    im = ax.imshow(heatmap, cmap='viridis')
    ax.set_title(title)
    ax.axis('off')
    return im

# 4. Thiết lập khung vẽ (1 hàng, 4 cột)
fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# Vẽ Ảnh gốc ở cột đầu tiên
axes[0].imshow(original_img.resize((640, 640)))
axes[0].set_title("Ảnh Gốc (640x640)")
axes[0].axis('off')

# Vẽ P3, P4, P5 ở các cột tiếp theo
plot_feature_map(p3, "P3 (256 ch, 80x80)\nPhát hiện vật nhỏ", axes[1])
plot_feature_map(p4, "P4 (256 ch, 40x40)\nPhát hiện vật vừa", axes[2])
plot_feature_map(p5, "P5 (256 ch, 20x20)\nPhát hiện vật lớn", axes[3])

# Tùy chỉnh layout và show ảnh
plt.tight_layout()
plt.show()