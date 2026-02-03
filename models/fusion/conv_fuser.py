"""
BEV Fusion Module

Camera BEV + LiDAR BEV → Fused BEV

방식: Concatenation + Conv (BEVFusion 원본과 동일)
"""

import torch
import torch.nn as nn


class ConvFuser(nn.Module):
    """
    기본 Convolution Fusion (BEVFusion 원본)
    
    단순하지만 효과적!
    """
    def __init__(self, in_channels_list, out_channels):
        """
        Args:
            in_channels_list: [camera_channels, lidar_channels] = [64, 64]
            out_channels: 출력 채널 = 128
        """
        super().__init__()
        self.in_channels_list = in_channels_list
        self.out_channels = out_channels
        
        self.conv = nn.Sequential(
            nn.Conv2d(sum(in_channels_list), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs):
        """
        Args:
            inputs: [camera_bev, lidar_bev]
                - camera_bev: (B, 64, 400, 400)
                - lidar_bev: (B, 64, 400, 400)
        
        Returns:
            fused: (B, 128, 400, 400)
        """
        concatenated = torch.cat(inputs, dim=1)
        return self.conv(concatenated)


class ConvFuserV2(nn.Module):
    """
    개선된 Fusion (더 깊은 네트워크)
    
    추가:
    - Residual connection
    - 더 많은 Conv layers
    """
    def __init__(self, in_channels_list, out_channels, hidden_channels=None):
        super().__init__()
        
        total_in = sum(in_channels_list)
        hidden = hidden_channels or out_channels
        
        self.conv = nn.Sequential(
            # Block 1
            nn.Conv2d(total_in, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(True),
            
            # Block 2
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(True),
            
            # Block 3 (output)
            nn.Conv2d(hidden, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )
        
        # Skip connection (채널 맞추기)
        self.skip = nn.Sequential(
            nn.Conv2d(total_in, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if total_in != out_channels else nn.Identity()

    def forward(self, inputs):
        concatenated = torch.cat(inputs, dim=1)
        out = self.conv(concatenated)
        skip = self.skip(concatenated)
        return out + skip  # Residual


class AdaptiveFuser(nn.Module):
    """
    Adaptive Fusion (가중치 학습)
    
    각 모달리티의 중요도를 학습
    """
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        
        self.num_modalities = len(in_channels_list)
        self.out_channels = out_channels
        
        # 각 모달리티 채널 통일
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
            ) for ch in in_channels_list
        ])
        
        # Attention weights (SE-block style)
        self.attention = nn.Sequential(
            nn.Linear(out_channels * self.num_modalities, out_channels // 4),
            nn.ReLU(True),
            nn.Linear(out_channels // 4, self.num_modalities),
            nn.Softmax(dim=1),
        )
        
        # Final conv
        self.out_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs):
        # Project to same channels
        projected = [proj(x) for proj, x in zip(self.projections, inputs)]
        
        # Global average pooling for attention
        # (B, C, H, W) → (B, C)
        pooled = [p.mean(dim=(2, 3)) for p in projected]
        concat_for_att = torch.cat(pooled, dim=1)  # (B, C * num_modalities)
        
        # Compute attention weights
        weights = self.attention(concat_for_att)  # (B, num_modalities)
        
        # Weighted sum
        fused = torch.zeros_like(projected[0])
        for i, p in enumerate(projected):
            w = weights[:, i].view(-1, 1, 1, 1)  # (B, 1, 1, 1)
            fused = fused + w * p
        
        return self.out_conv(fused)


class GatedFuser(nn.Module):
    """
    Gated Fusion
    
    게이트를 통해 각 모달리티 정보 선택적 사용
    """
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        
        ch_cam, ch_lid = in_channels_list
        
        # Project to same channels
        self.cam_proj = nn.Conv2d(ch_cam, out_channels, 1, bias=False)
        self.lid_proj = nn.Conv2d(ch_lid, out_channels, 1, bias=False)
        
        # Gate
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1),
            nn.Sigmoid(),
        )
        
        # Output
        self.out_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs):
        cam_bev, lid_bev = inputs
        
        cam_feat = self.cam_proj(cam_bev)
        lid_feat = self.lid_proj(lid_bev)
        
        # Gate (어느 정보를 더 사용할지)
        gate = self.gate(torch.cat([cam_feat, lid_feat], dim=1))
        
        # Gated fusion
        fused = gate * cam_feat + (1 - gate) * lid_feat
        
        return self.out_conv(fused)


# ==========================================
# Factory
# ==========================================

def build_fuser(fuser_type='conv', in_channels_list=[64, 64], out_channels=128):
    """
    Fuser 생성 팩토리
    
    Args:
        fuser_type: 'conv', 'conv_v2', 'adaptive', 'gated'
        in_channels_list: [camera_ch, lidar_ch]
        out_channels: 출력 채널
    """
    fusers = {
        'conv': ConvFuser,
        'conv_v2': ConvFuserV2,
        'adaptive': AdaptiveFuser,
        'gated': GatedFuser,
    }
    
    if fuser_type not in fusers:
        raise ValueError(f"Unknown fuser: {fuser_type}")
    
    return fusers[fuser_type](in_channels_list, out_channels)


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":
    print("=" * 60)
    print(" BEV Fusion Test")
    print("=" * 60)
    
    batch_size = 2
    cam_ch, lid_ch = 64, 64
    out_ch = 128
    bev_size = 400
    
    # 더미 입력
    camera_bev = torch.randn(batch_size, cam_ch, bev_size, bev_size)
    lidar_bev = torch.randn(batch_size, lid_ch, bev_size, bev_size)
    inputs = [camera_bev, lidar_bev]
    
    print(f"Camera BEV: {camera_bev.shape}")
    print(f"LiDAR BEV:  {lidar_bev.shape}")
    
    # 각 Fuser 테스트
    fusers = ['conv', 'conv_v2', 'adaptive', 'gated']
    
    for fuser_type in fusers:
        fuser = build_fuser(fuser_type, [cam_ch, lid_ch], out_ch)
        
        with torch.no_grad():
            output = fuser(inputs)
        
        params = sum(p.numel() for p in fuser.parameters())
        print(f"\n{fuser_type:10s}: {output.shape}, params: {params:,}")
        
        assert output.shape == (batch_size, out_ch, bev_size, bev_size)
    
    print("\n" + "=" * 60)
    print("✅ All fusion methods work!")
    print("=" * 60)
    print("\n추천: 'conv' (기본, BEVFusion 원본)")
    print("대안: 'gated' (성능 향상 가능)")