"""
Camera Encoder with ConvNeXt Backbone

ConvNeXt 백본 사용
- CNN 기반으로 임의 입력 크기 지원 (크기 제약 없음)
- Swin Transformer와 유사한 성능
- Pretrained weights 지원
- FPN으로 multi-scale feature 융합
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("Warning: timm not installed. Run: pip install timm")


class FPN(nn.Module):
    """Feature Pyramid Network"""
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        
        for in_channels in in_channels_list:
            self.lateral_convs.append(nn.Conv2d(in_channels, out_channels, 1))
            self.fpn_convs.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))

    def forward(self, inputs):
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i-1] = laterals[i-1] + F.interpolate(
                laterals[i], size=laterals[i-1].shape[-2:], mode='nearest'
            )
        
        return [conv(x) for conv, x in zip(self.fpn_convs, laterals)]


class ConvNeXtBackbone(nn.Module):
    """
    ConvNeXt Backbone Wrapper
    
    ConvNeXt 구조 (Tiny 기준):
    - Stage 0: C=96,  H/4,  W/4   (out_indices=0)
    - Stage 1: C=192, H/8,  W/8   (out_indices=1) ← 사용
    - Stage 2: C=384, H/16, W/16  (out_indices=2) ← 사용
    - Stage 3: C=768, H/32, W/32  (out_indices=3) ← 사용
    """
    
    CONVNEXT_CONFIGS = {
        'convnext_tiny': {
            'model_name': 'convnext_tiny',
            'out_channels': [96, 192, 384, 768],
        },
        'convnext_small': {
            'model_name': 'convnext_small',
            'out_channels': [96, 192, 384, 768],
        },
        'convnext_base': {
            'model_name': 'convnext_base',
            'out_channels': [128, 256, 512, 1024],
        },
        'convnext_large': {
            'model_name': 'convnext_large',
            'out_channels': [192, 384, 768, 1536],
        },
        'convnextv2_tiny': {
            'model_name': 'convnextv2_tiny',
            'out_channels': [96, 192, 384, 768],
        },
        'convnextv2_base': {
            'model_name': 'convnextv2_base',
            'out_channels': [128, 256, 512, 1024],
        },
    }
    
    def __init__(self, model_type='convnext_tiny', pretrained=True, out_indices=(1, 2, 3)):
        super().__init__()
        
        if not HAS_TIMM:
            raise ImportError("timm is required for ConvNeXt. Install with: pip install timm")
        
        if model_type in self.CONVNEXT_CONFIGS:
            config = self.CONVNEXT_CONFIGS[model_type]
            model_name = config['model_name']
            all_channels = config['out_channels']
            self.out_channels = [all_channels[i] for i in out_indices]
        else:
            model_name = model_type
            self.out_channels = None
        
        self.out_indices = out_indices
        
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        
        if self.out_channels is None:
            self.out_channels = self.model.feature_info.channels()
    
    def forward(self, x):
        return self.model(x)


class CameraEncoder(nn.Module):
    """
    Camera Feature Encoder with ConvNeXt Backbone
    
    Architecture:
        Image → ConvNeXt → FPN → LSS Features
    
    Input:  (B, 3, H, W) or (B, N, 3, H, W) - 임의 크기
    Output: (B, N, C, H/8, W/8)
    """
    
    def __init__(self, 
                 backbone_name='convnext_tiny',
                 pretrained=True,
                 out_channels=256, 
                 vtransform_out_channels=80, 
                 image_size=(368, 640)):
        super().__init__()
        
        self.image_size = image_size
        self.backbone_name = backbone_name
        
        self.backbone = ConvNeXtBackbone(
            model_type=backbone_name,
            pretrained=pretrained,
            out_indices=(1, 2, 3)
        )
        feature_channels = self.backbone.out_channels
        
        self.neck = FPN(
            in_channels_list=feature_channels, 
            out_channels=out_channels
        )
        
        self.to_lss = nn.Sequential(
            nn.Conv2d(out_channels, vtransform_out_channels, 1), 
            nn.BatchNorm2d(vtransform_out_channels), 
            nn.ReLU(True)
        )

    def forward(self, x):
        shape_len = len(x.shape)
        
        if shape_len == 5:
            B, N, C, H, W = x.shape
            x = x.view(B * N, C, H, W)
        else:
            B, C, H, W = x.shape
            N = 1
        
        features = self.backbone(x)
        fpn_outs = self.neck(features)
        out = self.to_lss(fpn_outs[0])
        
        _, C_out, H_out, W_out = out.shape
        out = out.view(B, N, C_out, H_out, W_out)
        
        return out
    
    def freeze_backbone(self, freeze=True):
        for param in self.backbone.parameters():
            param.requires_grad = not freeze
    
    def get_feature_channels(self):
        return self.backbone.out_channels


def build_camera_encoder(backbone='convnext_tiny', pretrained=True, **kwargs):
    """Camera Encoder 생성 팩토리 함수"""
    return CameraEncoder(
        backbone_name=backbone,
        pretrained=pretrained,
        **kwargs
    )