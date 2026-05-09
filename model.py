"""
Simple Anchor-Based Detector - Viet tu dau tung layer
======================================================
Backbone: ResNet18 (pretrained, freeze stage1+2)
FPN:      Tu viet - Feature Pyramid Network
Head:     Tu viet - Classification + Regression (2 Conv + Dropout)

Chong overfitting:
  1. Freeze backbone stage1+2: giu features co ban (edge, texture) da hoc tu ImageNet
  2. Giam Head tu 4 Conv -> 2 Conv: giam capacity phu hop voi ~3200 anh training
  3. Dropout(0.2) trong Head: random tat 20% neurons, ep model hoc features tong quat
"""

import torch
import torch.nn as nn
import torchvision

CLASS_NAMES = ['person', 'car', 'bus', 'truck', 'motorcycle']
NUM_CLASSES = len(CLASS_NAMES)
NUM_ANCHORS = 9  # 3 scales x 3 aspect ratios
IMAGE_SIZE = 640  # Kich thuoc anh dau vao (tang tu 512 -> 640 de detect vat the nho tot hon)


class ResNetBackbone(nn.Module):
    """
    Trich xuat feature maps tu ResNet34 pretrained.
    Lay 3 tang features o 3 scale (bo P2 vi dataset khong co vat the nho <32px).

    Tai sao ResNet34 thay vi ResNet18?
      - ResNet34 co 34 layers (vs 18) -> trich xuat features sau hon
      - Cung dung BasicBlock nen channels giong het (64, 128, 256, 512)
      - Chi tang ~10M params nhung chat luong features tang dang ke
      - Van chay duoc tren RTX 4050 (6GB VRAM)

    ResNet34 co 4 layer groups:
      layer1: stride 4,  64 channels   -> [FROZEN, chi la buoc dem cho layer2]
      layer2: stride 8,  128 channels  -> C3 (vat the nho: nguoi, xe may)
      layer3: stride 16, 256 channels  -> C4 (vat the vua: xe hoi)
      layer4: stride 32, 512 channels  -> C5 (vat the lon: xe bus, xe tai)

    FREEZE stage1 + stage2:
      - Cac tang nay hoc features co ban (canh, texture, goc) tu ImageNet
      - Giong nhau cho moi loai anh, khong can train lai
      - Giam trainable params ~500K, tranh "quen" features tot da hoc

    Bo P2 (stride=4, 160x160):
      - Dataset khong co vat the nho hon 30px (0% small objects)
      - P2 tao ra 230,400 anchors nhung chi co ~105 positive (0.045%)
      - Bo P2: anchors giam tu 306K -> 75.6K, ty le neg:pos giam tu 347:1 -> 95:1
    """

    def __init__(self):
        super().__init__()
        resnet = torchvision.models.resnet34(weights='DEFAULT')

        # Tach ResNet thanh cac stages
        self.stage1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stage2 = resnet.layer1  # -> 64 ch,  stride 4  [FROZEN]
        self.stage3 = resnet.layer2  # -> 128 ch, stride 8
        self.stage4 = resnet.layer3  # -> 256 ch, stride 16
        self.stage5 = resnet.layer4  # -> 512 ch, stride 32

        # FREEZE stage1 + stage2: dong bang, khong cap nhat weights
        for stage in [self.stage1, self.stage2]:
            for param in stage.parameters():
                param.requires_grad = False

    def forward(self, x):
        """
        Input:  (B, 3, 640, 640)
        Output: 3 feature maps tai 3 scale (bo P2)
          C3: (B, 128, 80, 80)    - detect vat the nho (nguoi, xe may)
          C4: (B, 256, 40, 40)    - detect vat the vua (xe hoi)
          C5: (B, 512, 20, 20)    - detect vat the lon (xe bus, xe tai)
        """
        x  = self.stage1(x)   # (B, 64,  160, 160)  [FROZEN]
        c2 = self.stage2(x)   # (B, 64,  160, 160)  [FROZEN] -> khong tra ve
        c3 = self.stage3(c2)  # (B, 128, 80, 80)    [TRAINABLE]
        c4 = self.stage4(c3)  # (B, 256, 40, 40)    [TRAINABLE]
        c5 = self.stage5(c4)  # (B, 512, 20, 20)    [TRAINABLE]
        return c3, c4, c5     # Bo c2: khong can P2


class FPN(nn.Module):
    """
    Feature Pyramid Network - TU VIET (v3: bo P2).
    Ket hop thong tin tu 3 scale de detect tot o moi kich thuoc.

    Ly do bo P2 (stride=4, 160x160):
      - Dataset khong co vat the < 32px (0% small objects)
      - P2 tao 230K anchors nhung chi dong gop ~105 positives (0.045%)
      - Giu P2 lam tang manh 230K negative anchors vo ich

    C5 (512, 20, 20)  --lateral--> (256, 20, 20) = P5
         |
         | upsample 2x
         v
    C4 (256, 40, 40)  --lateral--> +  = P4
         |
         | upsample 2x
         v
    C3 (128, 80, 80)  --lateral--> +  = P3
    """

    def __init__(self, in_channels_list=(128, 256, 512), out_channels=256):
        super().__init__()
        c3_ch, c4_ch, c5_ch = in_channels_list

        # Lateral connections: 1x1 conv de chuyen ve 256 channels
        self.lateral_c5 = nn.Conv2d(c5_ch, out_channels, 1)  # 512 -> 256
        self.lateral_c4 = nn.Conv2d(c4_ch, out_channels, 1)  # 256 -> 256
        self.lateral_c3 = nn.Conv2d(c3_ch, out_channels, 1)  # 128 -> 256

        # Smooth convolutions: 3x3 conv sau khi merge de giam aliasing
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
          p3: (B, 256, 80, 80)   - vat the nho (nguoi, xe may)
          p4: (B, 256, 40, 40)   - vat the vua (xe hoi)
          p5: (B, 256, 20, 20)   - vat the lon (bus, tai)
        """
        # Lateral
        p5 = self.lateral_c5(c5)  # (B, 256, 20, 20)
        p4 = self.lateral_c4(c4)  # (B, 256, 40, 40)
        p3 = self.lateral_c3(c3)  # (B, 256, 80, 80)

        # Top-down: truyen thong tin tu vat the lon -> nho
        p4 = p4 + nn.functional.interpolate(p5, size=p4.shape[2:], mode='nearest')
        p3 = p3 + nn.functional.interpolate(p4, size=p3.shape[2:], mode='nearest')

        # Smooth
        p5 = self.smooth_p5(p5)  # (B, 256, 20, 20)
        p4 = self.smooth_p4(p4)  # (B, 256, 40, 40)
        p3 = self.smooth_p3(p3)  # (B, 256, 80, 80)

        return p3, p4, p5


class DetectionHead(nn.Module):
    """
    Detection Head - TU VIET (v3: 3 Conv + Dropout).
    2 nhanh song song, SHARED cho moi scale:
      - Classification: du doan class cho moi anchor
      - Regression: du doan offset (dx, dy, dw, dh) cho moi anchor

    Moi vi tri tren feature map co NUM_ANCHORS (9) anchor boxes.

    3 Conv moi nhanh:
      - Receptive field = 7x7 cells = 56x56 pixels (stride 8)
      - Du de thay phan lon vat the vua (xe hoi ~100px)
      - Dropout2d(0.2) giua cac lop chong overfitting
    """

    def __init__(self, in_channels=256, num_classes=NUM_CLASSES, num_anchors=NUM_ANCHORS,
                 dropout=0.2):
        super().__init__()

        # Classification branch: 3 lop Conv + Dropout -> output
        # Conv1: nhan dien features co ban (canh, goc cua vat the)
        # Conv2: ket hop features -> nhan dien bo phan (banh xe, cua kinh)
        # Conv3: output -> phan loai class (person/car/bus/truck/motorcycle)
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),       # Tat 20% feature maps ngau nhien
            nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1),
        )  # Output: (B, 9*5, H, W) = (B, 45, H, W)

        # Regression branch: 3 lop Conv + Dropout -> output
        # Conv1: nhan dien bien cua vat the
        # Conv2: tinh chinh vi tri, kich thuoc
        # Conv3: output -> offset (dx, dy, dw, dh)
        self.reg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),       # Tat 20% feature maps ngau nhien
            nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1),
        )  # Output: (B, 9*4, H, W) = (B, 36, H, W)

        self.num_classes = num_classes
        self.num_anchors = num_anchors

        # ✅ RetinaNet Bias Init — chỉ áp dụng cho cls_head lớp cuối
        import math
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)  # = -4.595
        nn.init.constant_(self.cls_head[-1].bias, bias_value)
        # reg_head KHÔNG cần — regression không bị class imbalance

    def forward(self, feature):
        """
        Input:  feature map (B, 256, H, W) tu 1 scale cua FPN
        Output:
          cls: (B, H*W*num_anchors, num_classes) - class logits
          reg: (B, H*W*num_anchors, 4)           - bbox offsets
        """
        B = feature.shape[0]

        cls = self.cls_head(feature)  # (B, 45, H, W)
        reg = self.reg_head(feature)  # (B, 36, H, W)

        # Reshape: (B, A*C, H, W) -> (B, H*W*A, C)
        cls = cls.permute(0, 2, 3, 1).reshape(B, -1, self.num_classes)
        reg = reg.permute(0, 2, 3, 1).reshape(B, -1, 4)

        return cls, reg


class SimpleDetector(nn.Module):
    """
    Detector hoan chinh: Backbone + FPN + Head (v3: bo P2).

    Kien truc:
      Input (3, 640, 640)
        |
        v
      ResNet34 Backbone (pretrained, stage1+2 FROZEN)
        |
        +-- C3 (128, 80, 80)  ---+
        +-- C4 (256, 40, 40)  ---+-- FPN --> P3, P4, P5 (all 256ch)
        +-- C5 (512, 20, 20)  ---+                |
                                            Detection Head
                                            (shared, 3 Conv + Dropout)
                                                  |
                                      cls_logits + bbox_offsets

    Bo P2: dataset khong co vat the <32px, P2 chi them 230K anchors vo ich.
    Tong anchors: 9*(80*80 + 40*40 + 20*20) = 75,600 (giam 4x so voi 306K)
    Ty le neg:pos: ~95:1 (cai thien tu 347:1)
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
          N = 9*(80*80 + 40*40 + 20*20) = 75,600 anchors
        """
        # 1. Backbone: trich xuat 3 levels features (bo C2)
        c3, c4, c5 = self.backbone(x)

        # 2. FPN: ket hop top-down de tang chat luong features
        p3, p4, p5 = self.fpn(c3, c4, c5)

        # 3. Head (shared) tren tung scale
        all_cls = []
        all_reg = []
        for p in [p3, p4, p5]:
            cls, reg = self.head(p)
            all_cls.append(cls)
            all_reg.append(reg)

        # 4. Noi tat ca scales lai
        all_cls = torch.cat(all_cls, dim=1)  # (B, 75600, 5)
        all_reg = torch.cat(all_reg, dim=1)  # (B, 75600, 4)

        return all_cls, all_reg


if __name__ == '__main__':
    model = SimpleDetector(num_classes=NUM_CLASSES)
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    cls, reg = model(x)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f"Total params:     {total:,}")
    print(f"Trainable params: {trainable:,}")
    print(f"Frozen params:    {frozen:,}")
    print(f"Input:     {x.shape}")
    print(f"Cls output:{cls.shape}  (B, num_anchors, num_classes)")
    print(f"Reg output:{reg.shape}  (B, num_anchors, 4)")
