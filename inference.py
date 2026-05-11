"""
Inference - Detect doi tuong tren anh
======================================
Cach chay:
    python inference.py --image test.jpg --weights checkpoints/model_final.pth
"""

import os
import argparse
import torch
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as F

from model import SimpleDetector, CLASS_NAMES, NUM_CLASSES, IMAGE_SIZE
from anchors import generate_anchors, post_process

COLORS = {
    'person': '#00FF00', 'car': '#FF0000', 'bus': '#0000FF',
    'truck': '#FFFF00', 'motorcycle': '#00FFFF',
}


def detect(model, image, anchors, device, conf=0.7, nms=0.5, agnostic_nms=0.5, orig_size=None):
    """Chay detection tren 1 anh PIL."""
    img_tensor = F.to_tensor(image).unsqueeze(0).to(device)

    with torch.no_grad():
        cls_logits, reg_offsets = model(img_tensor)

    boxes, labels, scores = post_process(
        cls_logits[0], reg_offsets[0], anchors,
        conf_thresh=conf, nms_thresh=nms
    )

    # --- Them logic NMS khong phan biet class (Class-Agnostic NMS) ---
    # Loai bo cac box giao nhau nhieu hon muc agnostic_nms bat ke do la class gi
    if len(boxes) > 1 and agnostic_nms < 1.0:
        import torchvision
        keep = torchvision.ops.nms(boxes, scores, agnostic_nms)
        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]
    # -----------------------------------------------------------------

    # Scale boxes theo kich thuoc anh goc
    if orig_size is not None:
        w, h = orig_size
    else:
        w, h = image.size
    boxes[:, [0, 2]] *= w / IMAGE_SIZE
    boxes[:, [1, 3]] *= h / IMAGE_SIZE

    return boxes.cpu(), labels.cpu(), scores.cpu()


def draw(image, boxes, labels, scores):
    """Ve bbox len anh."""
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.tolist()
        name = CLASS_NAMES[label.item() - 1]
        color = COLORS.get(name, '#FFFFFF')
        text = f"{name}: {score:.0%}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        bbox = draw.textbbox((x1, y1 - 20), text, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x1, y1 - 20), text, fill='black', font=font)

    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--conf', type=float, default=0.6)
    parser.add_argument('--agnostic-nms', type=float, default=0.5, help='Nguong IoU (phan tram giao nhau) de loai bo box trung lap bat ke class')
    parser.add_argument('--output', type=str, default='results/')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SimpleDetector(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.to(device).eval()

    anchors = generate_anchors(image_size=IMAGE_SIZE).to(device)
    os.makedirs(args.output, exist_ok=True)

    # Xu ly file hoac thu muc
    if os.path.isdir(args.image):
        files = [os.path.join(args.image, f) for f in sorted(os.listdir(args.image))
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    else:
        files = [args.image]

    for path in files:
        image = Image.open(path).convert('RGB')
        image_resized = image.resize((IMAGE_SIZE, IMAGE_SIZE))

        boxes, labels, scores = detect(model, image_resized, anchors, device, args.conf,
                                        agnostic_nms=args.agnostic_nms, orig_size=image.size)

        result = draw(image.copy(), boxes, labels, scores)
        out = os.path.join(args.output, os.path.basename(path))
        result.save(out)
        print(f"{os.path.basename(path)}: {len(boxes)} detections -> {out}")


if __name__ == '__main__':
    main()
