# Nhận dạng Đối tượng Giao thông với RetinaNet

Dự án xây dựng và huấn luyện mô hình **RetinaNet** để nhận diện các phương tiện và người tham gia giao thông trên đường phố Việt Nam. Đây là bài tập nhóm môn học **Trí tuệ nhân tạo** tại Trường Đại học Mở TP. Hồ Chí Minh.

## 🎯 Đối tượng nhận diện
Mô hình tập trung phát hiện **5 lớp đối tượng** giao thông chính:
* Người (`Person`)
* Xe con (`Car`)
* Xe buýt (`Bus`)
* Xe tải (`Truck`)
* Xe máy (`Motorcycle`)

## 🧠 Kiến trúc mô hình
* **Backbone:** ResNet-34 (trích xuất đặc trưng tại các tầng C3, C4, C5).
* **Neck:** Feature Pyramid Network (FPN) hỗ trợ phát hiện vật thể ở nhiều kích thước khác nhau.
* **Detection Head:** Gồm 2 nhánh song song là Phân loại (Classification) và Hồi quy khung bao (Box Regression) với hệ thống 9 Anchor Boxes trên mỗi điểm lưới (tổng 75,600 anchors).
* **Hàm mất mát (Loss Functions):**
  * **Focal Loss:** Giảm trọng số các mẫu nền dễ đoán, khắc phục mất cân bằng lớp.
  * **CIoU Loss:** Tối ưu độ chính xác vị trí, khoảng cách tâm và tỷ lệ khung hình của bounding box.

## 📊 Dữ liệu & Huấn luyện
* **Dataset:** 4.000 ảnh giao thông đường phố Việt Nam tự gán nhãn theo định dạng YOLO (chia tỷ lệ **80% Train / 20% Val**).
* **Thông số huấn luyện:**
  * Kích thước ảnh đầu vào: `640 × 640`
  * Batch size: `16`
  * Learning rate: `0.0002`
  * Epochs: `100`
* **Phần cứng:** GPU NVIDIA GeForce RTX 4050 (6GB VRAM).

## 📈 Kết quả
Sau 100 epochs huấn luyện, mô hình hội tụ ổn định và đạt được các chỉ số trên tập Validation:
* **mAP@0.50:** `~0.41`
* **mAP@0.50:0.95:** `~0.22`
