import gradio as gr
import torch
import os
from PIL import Image

from model import SimpleDetector, NUM_CLASSES, IMAGE_SIZE
from anchors import generate_anchors
from inference import detect, draw

# ==========================================
# 1. Khởi tạo model và tải trọng số
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleDetector(num_classes=NUM_CLASSES)

weights_path = 'checkpoints/model_best.pth'

if os.path.exists(weights_path):
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    print(f"Đã tải trọng số từ {weights_path}")
else:
    print(f"CẢNH BÁO: Không tìm thấy file trọng số tại '{weights_path}'. Vui lòng kiểm tra lại!")

model.to(device).eval()
anchors = generate_anchors(image_size=IMAGE_SIZE).to(device)


# ==========================================
# 2. Định nghĩa hàm xử lý cho Gradio
# ==========================================
def predict(image, conf_thresh, agnostic_nms_thresh):
    if image is None:
        return None
    
    # Đảm bảo ảnh ở định dạng RGB
    image = image.convert('RGB')
    
    # Resize ảnh về kích thước chuẩn của model (640x640)
    image_resized = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # Chạy inference
    boxes, labels, scores = detect(
        model=model, 
        image=image_resized, 
        anchors=anchors, 
        device=device, 
        conf=conf_thresh, 
        nms=0.5, # Ngưỡng NMS cùng class mặc định
        agnostic_nms=agnostic_nms_thresh, 
        orig_size=image.size
    )
    
    # Vẽ hộp lên ảnh gốc
    annotated_image = draw(image.copy(), boxes, labels, scores)
    return annotated_image


# ==========================================
# 3. Xây dựng giao diện web với Gradio
# ==========================================
with gr.Blocks(theme=gr.themes.Soft(), title="Traffic Object Detection") as demo:
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Tải ảnh")
            
            with gr.Row():
                conf_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.6, step=0.05, label="Confidence")
                agnostic_nms_slider = gr.Slider(minimum=0.00005, maximum=1.0, value=0.3, step=0.00005, label="Agnostic NMS")
            
            submit_btn = gr.Button("🔍 Bắt đầu Nhận Diện", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(type="pil", label="Kết quả", interactive=False)
            
    # Kết nối nút bấm với hàm xử lý
    submit_btn.click(
        fn=predict,
        inputs=[input_image, conf_slider, agnostic_nms_slider],
        outputs=output_image
    )
if __name__ == "__main__":
    # Chạy server ở cổng 7860
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
