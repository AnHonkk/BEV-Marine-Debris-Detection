"""
BEV Segmentation Head

입력: BEV Feature (B, C, 400, 400)
출력: Segmentation Logits (B, num_classes, 400, 400)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVSegmentationHead(nn.Module):
    """
    BEV Segmentation Head
    
    간단한 Conv 기반 세그멘테이션 헤드
    """
    
    def __init__(self, 
                 in_channels: int = 128,
                 num_classes: int = 3,
                 hidden_channels: int = 64):
        """
        Args:
            in_channels: 입력 채널 (Fuser 출력)
            num_classes: 클래스 수 (background, land, debris)
            hidden_channels: 중간 채널
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        self.head = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            
            # Block 2
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            
            # Classifier
            nn.Conv2d(hidden_channels, num_classes, 1),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) BEV feature
        
        Returns:
            logits: (B, num_classes, H, W)
        """
        return self.head(x)


class BEVSegmentationHeadV2(nn.Module):
    """
    개선된 BEV Segmentation Head
    
    - ASPP-like multi-scale feature extraction
    - Auxiliary head for deep supervision
    """
    
    def __init__(self,
                 in_channels: int = 128,
                 num_classes: int = 3,
                 hidden_channels: int = 64,
                 use_aux: bool = True):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.use_aux = use_aux
        
        # Multi-scale feature extraction
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        
        self.conv3x3_d1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        
        self.conv3x3_d2 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        
        self.conv3x3_d4 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * 4, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        
        # Main classifier
        self.classifier = nn.Conv2d(hidden_channels, num_classes, 1)
        
        # Auxiliary classifier
        if use_aux:
            self.aux_classifier = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels // 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_channels // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels // 2, num_classes, 1),
            )
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, H, W)
        
        Returns:
            dict with 'main' and optionally 'aux'
        """
        # Multi-scale
        f1 = self.conv1x1(x)
        f2 = self.conv3x3_d1(x)
        f3 = self.conv3x3_d2(x)
        f4 = self.conv3x3_d4(x)
        
        # Concatenate and fuse
        fused = torch.cat([f1, f2, f3, f4], dim=1)
        fused = self.fusion(fused)
        
        # Main output
        main_out = self.classifier(fused)
        
        output = {'main': main_out}
        
        # Auxiliary output
        if self.use_aux and self.training:
            aux_out = self.aux_classifier(x)
            output['aux'] = aux_out
        
        return output


def build_seg_head(head_type: str = 'basic', **kwargs):
    """
    Segmentation Head 팩토리 함수
    
    Args:
        head_type: 'basic' or 'v2'
        **kwargs: head arguments
    """
    heads = {
        'basic': BEVSegmentationHead,
        'v2': BEVSegmentationHeadV2,
    }
    
    if head_type not in heads:
        raise ValueError(f"Unknown head type: {head_type}")
    
    return heads[head_type](**kwargs)


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":
    print("=" * 50)
    print(" BEV Segmentation Head Test")
    print("=" * 50)
    
    batch_size = 2
    in_channels = 128
    num_classes = 3
    bev_size = 400
    
    # 더미 입력
    x = torch.randn(batch_size, in_channels, bev_size, bev_size)
    print(f"Input: {x.shape}")
    
    # Basic Head
    print("\n--- Basic Head ---")
    head = BEVSegmentationHead(in_channels=in_channels, num_classes=num_classes)
    out = head(x)
    print(f"Output: {out.shape}")
    assert out.shape == (batch_size, num_classes, bev_size, bev_size)
    
    # V2 Head
    print("\n--- V2 Head ---")
    head_v2 = BEVSegmentationHeadV2(in_channels=in_channels, num_classes=num_classes, use_aux=True)
    head_v2.train()
    out_v2 = head_v2(x)
    print(f"Main: {out_v2['main'].shape}")
    print(f"Aux: {out_v2['aux'].shape}")
    
    # Params
    params_basic = sum(p.numel() for p in head.parameters())
    params_v2 = sum(p.numel() for p in head_v2.parameters())
    print(f"\nBasic params: {params_basic:,}")
    print(f"V2 params: {params_v2:,}")
    
    print("\n✅ All tests passed!")