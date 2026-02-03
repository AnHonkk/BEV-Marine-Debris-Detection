import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(nn.Conv2d(in_channels, out_channels, 1))
            self.fpn_convs.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))

    def forward(self, inputs):
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        laterals[1] += F.interpolate(laterals[2], size=laterals[1].shape[-2:], mode='nearest')
        laterals[0] += F.interpolate(laterals[1], size=laterals[0].shape[-2:], mode='nearest')
        return [conv(x) for conv, x in zip(self.fpn_convs, laterals)]

class CameraEncoder(nn.Module):
    def __init__(self, backbone_name='swin_tiny_patch4_window7_224', out_channels=256, vtransform_out_channels=80, image_size=(512, 960)):
        super().__init__()
        
        self.backbone = timm.create_model(
            backbone_name, 
            pretrained=True, 
            features_only=True, 
            out_indices=(1, 2, 3),
            img_size=image_size 
        )
        
        feature_channels = self.backbone.feature_info.channels()
        
        self.neck = FPN(in_channels_list=feature_channels, out_channels=out_channels)
        self.to_lss = nn.Sequential(nn.Conv2d(out_channels, vtransform_out_channels, 1), nn.BatchNorm2d(vtransform_out_channels), nn.ReLU(True))

    def forward(self, x):
        shape_len = len(x.shape)
        if shape_len == 5:
            B, N, C, H, W = x.shape
            x = x.view(B * N, C, H, W)
        else:
            B, N = x.shape[0], 1
            
        features = self.backbone(x)
        
        if features[0].shape[1] > features[0].shape[-1]:
            features = [f.permute(0, 3, 1, 2).contiguous() for f in features]

        fpn_outs = self.neck(features)
        out = self.to_lss(fpn_outs[0])
        _, C_out, H_out, W_out = out.shape
        out = out.view(B, N, C_out, H_out, W_out)
        return out