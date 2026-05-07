import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from config import Config

class FPNBlock(nn.Module):
    """Simple FPN block for lateral and upsampling connections."""
    def __init__(self, in_channels, out_channels):
        super(FPNBlock, self).init()
        self.lateral_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.smooth_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x, skip):
        # Upsample the previous pyramid level
        upsampled = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=True)
        # Lateral connection
        lateral = self.lateral_conv(skip)
        # Combine
        combined = upsampled + lateral
        # Smooth to reduce aliasing
        return self.smooth_conv(combined)

class FPNResNet18(nn.Module):
    """
    Feature Pyramid Network with a ResNet18 backbone.
    Optimized for low-latency inference (< 50ms).
    """
    def __init__(self, num_classes, pretrained=True):
        super(FPNResNet18, self).__init__()
        
        # Load ResNet18 backbone
        resnet = models.resnet18(pretrained=pretrained)
        
        # Encoder stages
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool) # 64 channels
        self.layer1 = resnet.layer1 # 64 channels
        self.layer2 = resnet.layer2 # 128 channels
        self.layer3 = resnet.layer3 # 256 channels
        self.layer4 = resnet.layer4 # 512 channels
        
        # Top-down pathway
        self.top_conv = nn.Conv2d(512, 256, kernel_size=1)
        
        # FPN blocks
        self.fpn3 = FPNBlock(256, 256) # layer 3 skip
        self.fpn2 = FPNBlock(128, 256) # layer 2 skip
        self.fpn1 = FPNBlock(64, 256)  # layer 1 skip
        
        # Final segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, kernel_size=1)
        )

    def forward(self, x):
        # Encoder
        c0 = self.layer0(x)
        c1 = self.layer1(c0)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        
        # Decoder / FPN
        p4 = self.top_conv(c4)
        p3 = self.fpn3(p4, c3)
        p2 = self.fpn2(p3, c2)
        p1 = self.fpn1(p2, c1)
        
        # Segmentation output
        out = self.seg_head(p1)
        
        # Final upsample to input size
        out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=True)
        
        return out

def get_model(num_classes=Config.NUM_CLASSES, pretrained=True):
    """Helper to instantiate and move model to device."""
    model = FPNResNet18(num_classes=num_classes, pretrained=pretrained)
    return model.to(Config.DEVICE)

if __name__ == "__main__":
    # Test forward pass and latency baseline
    model = get_model(pretrained=False)
    model.eval()
    dummy_input = torch.randn(1, 3, Config.IMG_HEIGHT, Config.IMG_WIDTH).to(Config.DEVICE)
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        
    # Quick latency check
    import time
    start_time = time.perf_counter()
    for _ in range(10):
        _ = model(dummy_input)
    avg_latency = (time.perf_counter() - start_time) / 10 * 1000
    print(f"Average latency (dummy input): {avg_latency:.2f}ms")
