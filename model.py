"""
Simple Anchor-Based Detector - Viet tu dau tung layer
======================================================
Backbone: ResNet18 (pretrained, chi lay features)
FPN:      Tu viet - Feature Pyramid Network
Head:     Tu viet - Classification + Regression
"""

import torch
import torch.nn as nn
import torchvision

CLASS_NAMES = ['person', 'car', 'bus', 'truck', 'bicycle', 'motorcycle']
NUM_CLASSES = len(CLASS_NAMES)
NUM_ANCHORS = 9  # 3 scales x 3 aspect ratios


class ResNetBackbone(nn.Module):
    """
    Trich xuat feature maps tu ResNet18 pretrained.
    Lay 3 tang features o 3 scale khac nhau (giong DeepLabV3Plus).

    ResNet18 co 4 layer groups:
      layer1: stride 4,  64 channels
      layer2: stride 8,  128 channels  -> C3 (small objects)
      layer3: stride 16, 256 channels  -> C4 (medium objects)
      layer4: stride 32, 512 channels  -> C5 (large objects)
    """

    def __init__(self):
        super().__init__()
        resnet = torchvision.models.resnet18(weights='DEFAULT')

        # Tach ResNet thanh cac stages
        self.stage1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stage2 = resnet.layer1  # -> 64 ch,  stride 4
        self.stage3 = resnet.layer2  # -> 128 ch, stride 8
        self.stage4 = resnet.layer3  # -> 256 ch, stride 16
        self.stage5 = resnet.layer4  # -> 512 ch, stride 32

    def forward(self, x):
        """
        Input:  (B, 3, 640, 640)
        Output: 3 feature maps tai 3 scale
          C3: (B, 128, 80, 80)   - detect vat the nho
          C4: (B, 256, 40, 40)   - detect vat the vua
          C5: (B, 512, 20, 20)   - detect vat the lon
        """
        x = self.stage1(x)   # (B, 64, 160, 160)
        x = self.stage2(x)   # (B, 64, 160, 160)
        c3 = self.stage3(x)  # (B, 128, 80, 80)
        c4 = self.stage4(c3) # (B, 256, 40, 40)
        c5 = self.stage5(c4) # (B, 512, 20, 20)
        return c3, c4, c5


class FPN(nn.Module):
    """
    Feature Pyramid Network - TU VIET.
    Ket hop thong tin tu 3 scale de detect tot o moi kich thuoc.

    Cach hoat dong:
      1. Lateral connections: chuyen C3/C4/C5 ve cung so kenh (256)
      2. Top-down: upsample features tu tang sau -> cong voi tang truoc
      3. Output: P3/P4/P5 co cung 256 channels

    C5 (512, 20, 20) --lateral--> (256, 20, 20) = P5
         |                            |
         | upsample 2x                |
         v                            v
    C4 (256, 40, 40) --lateral--> + = P4
         |                            |
         | upsample 2x                |
         v                            v
    C3 (128, 80, 80) --lateral--> + = P3
    """

    def __init__(self, in_channels_list=(128, 256, 512), out_channels=256):
        super().__init__()
        c3_ch, c4_ch, c5_ch = in_channels_list

        # Lateral connections: 1x1 conv de chuyen ve 256 channels
        self.lateral_c5 = nn.Conv2d(c5_ch, out_channels, 1)  # 512 -> 256
        self.lateral_c4 = nn.Conv2d(c4_ch, out_channels, 1)  # 256 -> 256
        self.lateral_c3 = nn.Conv2d(c3_ch, out_channels, 1)  # 128 -> 256

        # Smooth convolutions: 3x3 conv sau khi merge
        self.smooth_p5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, c3, c4, c5):
        """
        Input:
          c3: (B, 128, 80, 80)
          c4: (B, 256, 40, 40)
          c5: (B, 512, 20, 20)
        Output:
          p3: (B, 256, 80, 80)
          p4: (B, 256, 40, 40)
          p5: (B, 256, 20, 20)
        """
        # Lateral
        p5 = self.lateral_c5(c5)  # (B, 256, 20, 20)
        p4 = self.lateral_c4(c4)  # (B, 256, 40, 40)
        p3 = self.lateral_c3(c3)  # (B, 256, 80, 80)

        # Top-down: upsample P5 -> cong vao P4
        p4 = p4 + nn.functional.interpolate(p5, size=p4.shape[2:], mode='nearest')
        # Top-down: upsample P4 -> cong vao P3
        p3 = p3 + nn.functional.interpolate(p4, size=p3.shape[2:], mode='nearest')

        # Smooth
        p5 = self.smooth_p5(p5)  # (B, 256, 20, 20)
        p4 = self.smooth_p4(p4)  # (B, 256, 40, 40)
        p3 = self.smooth_p3(p3)  # (B, 256, 80, 80)

        return p3, p4, p5


class DetectionHead(nn.Module):
    """
    Detection Head - TU VIET.
    2 nhanh song song, SHARED cho moi scale:
      - Classification: du doan class cho moi anchor
      - Regression: du doan offset (dx, dy, dw, dh) cho moi anchor

    Moi vi tri tren feature map co NUM_ANCHORS (9) anchor boxes.
    """

    def __init__(self, in_channels=256, num_classes=NUM_CLASSES, num_anchors=NUM_ANCHORS):
        super().__init__()

        # Classification branch: 4 lop Conv -> output
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1),
        )  # Output: (B, 9*6, H, W) = (B, 54, H, W)

        # Regression branch: 4 lop Conv -> output
        self.reg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1),
        )  # Output: (B, 9*4, H, W) = (B, 36, H, W)

        self.num_classes = num_classes
        self.num_anchors = num_anchors

    def forward(self, feature):
        """
        Input:  feature map (B, 256, H, W) tu 1 scale cua FPN
        Output:
          cls: (B, H*W*num_anchors, num_classes) - class logits
          reg: (B, H*W*num_anchors, 4)           - bbox offsets
        """
        B = feature.shape[0]

        cls = self.cls_head(feature)  # (B, 54, H, W)
        reg = self.reg_head(feature)  # (B, 36, H, W)

        # Reshape: (B, A*C, H, W) -> (B, H*W*A, C)
        cls = cls.permute(0, 2, 3, 1).reshape(B, -1, self.num_classes)
        reg = reg.permute(0, 2, 3, 1).reshape(B, -1, 4)

        return cls, reg


class SimpleDetector(nn.Module):
    """
    Detector hoan chinh: Backbone + FPN + Head.

    Kien truc:
      Input (3, 640, 640)
        |
        v
      ResNet18 Backbone (pretrained)
        |
        +-- C3 (128, 80, 80) --+
        +-- C4 (256, 40, 40) --+-- FPN --> P3, P4, P5 (all 256ch)
        +-- C5 (512, 20, 20) --+                |
                                          Detection Head
                                          (shared weights)
                                                |
                                    cls_logits + bbox_offsets
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = ResNetBackbone()
        self.fpn = FPN(in_channels_list=(128, 256, 512), out_channels=256)
        self.head = DetectionHead(in_channels=256, num_classes=num_classes)
        self.num_classes = num_classes

    def forward(self, x):
        """
        Input:  (B, 3, 640, 640)
        Output:
          all_cls: (B, N, num_classes)  - class logits cho tat ca anchors
          all_reg: (B, N, 4)            - bbox offsets cho tat ca anchors
          N = 9*(80*80 + 40*40 + 20*20) = 75600 anchors
        """
        # 1. Backbone
        c3, c4, c5 = self.backbone(x)

        # 2. FPN
        p3, p4, p5 = self.fpn(c3, c4, c5)

        # 3. Head (shared) tren tung scale
        all_cls = []
        all_reg = []
        for p in [p3, p4, p5]:
            cls, reg = self.head(p)
            all_cls.append(cls)
            all_reg.append(reg)

        # 4. Noi tat ca scales lai
        all_cls = torch.cat(all_cls, dim=1)  # (B, 75600, 6)
        all_reg = torch.cat(all_reg, dim=1)  # (B, 75600, 4)

        return all_cls, all_reg


if __name__ == '__main__':
    model = SimpleDetector(num_classes=6)
    x = torch.randn(1, 3, 640, 640)
    cls, reg = model(x)
    total = sum(p.numel() for p in model.parameters())
    print(f"Params:    {total:,}")
    print(f"Input:     {x.shape}")
    print(f"Cls output:{cls.shape}  (B, num_anchors, num_classes)")
    print(f"Reg output:{reg.shape}  (B, num_anchors, 4)")
