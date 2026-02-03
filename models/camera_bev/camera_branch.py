"""
Camera Branch for BEV Feature Extraction

400x400 BEV Map, ±10m range, 5cm resolution

Pipeline:
1. Image (368x640) → CameraEncoder → 2D Features
2. 2D Features → DepthLSSTransform → BEV Features (400x400)
3. BEV Features → SegHead → Segmentation Map (400x400)
"""

import torch
import torch.nn as nn
from .camera_encoder import CameraEncoder
from .vtransform import DepthLSSTransform


class CameraBranch(nn.Module):
    """
    Camera Branch for BEV Feature Extraction
    
    Output: (B, C, 400, 400) BEV feature map
    """
    def __init__(self, config):
        super().__init__()
        
        model_cfg = config['model_config']
        
        # 이미지 크기: [H, W]
        img_size = config['camera_config']['image_size']
        
        # Camera Encoder
        self.encoder = CameraEncoder(
            backbone_name=model_cfg['camera_encoder']['backbone'],
            pretrained=model_cfg['camera_encoder'].get('pretrained', True),
            out_channels=model_cfg['camera_encoder']['fpn_out_channels'],
            vtransform_out_channels=model_cfg['camera_encoder']['vtransform_out_channels'],
            image_size=tuple(img_size)
        )
        
        # Feature map size (stride 8)
        feat_H = img_size[0] // 8
        feat_W = img_size[1] // 8
        
        # Point cloud range: [-10, -10, -3, 10, 10, 5]
        pc_range = config['point_cloud_range']
        voxel_size = config['voxel_size']
        
        # Z bound (단일 층)
        z_min, z_max = pc_range[2], pc_range[5]
        z_step = z_max - z_min
        
        # BEV 크기 계산
        # bev_w = (x_max - x_min) / voxel_size[0] = 20 / 0.05 = 400
        # bev_h = (y_max - y_min) / voxel_size[1] = 20 / 0.05 = 400
        
        # View Transform (LSS)
        self.vtransform = DepthLSSTransform(
            in_channels=model_cfg['camera_encoder']['vtransform_out_channels'],
            out_channels=model_cfg['camera_encoder']['vtransform_out_channels'],
            image_size=img_size,
            feature_size=[feat_H, feat_W],
            xbound=[pc_range[0], pc_range[3], voxel_size[0]],  # [-10, 10, 0.05]
            ybound=[pc_range[1], pc_range[4], voxel_size[1]],  # [-10, 10, 0.05]
            zbound=[z_min, z_max, z_step],  # [-3, 5, 8]
            dbound=config['camera_config']['depth_range'],  # [0.5, 20, 0.5]
            downsample=1
        )
        
        # BEV output size
        self.bev_h = int((pc_range[4] - pc_range[1]) / voxel_size[1])  # 400
        self.bev_w = int((pc_range[3] - pc_range[0]) / voxel_size[0])  # 400
        
        print(f"[CameraBranch] BEV output size: {self.bev_h} x {self.bev_w}")

    def forward(self, img, input_tensors):
        """
        Args:
            img: (B, 3, H, W) or (B, N, 3, H, W)
            input_tensors: calibration matrices dict
        
        Returns:
            bev_map: (B, C, 400, 400) BEV feature map
        """
        # 1. Feature Extraction
        img_feats = self.encoder(img)
        
        # 2. View Transform (LSS -> BEV)
        bev_map = self.vtransform(
            img=img_feats, 
            radar=None, 
            **input_tensors
        )
        
        return bev_map


class CameraBEVSegmentation(nn.Module):
    """
    End-to-end Camera BEV Segmentation Model
    
    Input: Image (368x640)
    Output: BEV Segmentation (400x400, 3 classes)
    """
    def __init__(self, config, seg_head):
        super().__init__()
        
        # Camera Branch
        self.camera_branch = CameraBranch(config)
        
        # Segmentation Head (외부에서 주입)
        self.seg_head = seg_head
        
        self.num_classes = config['num_classes']
        self.bev_h = self.camera_branch.bev_h
        self.bev_w = self.camera_branch.bev_w
        
    def forward(self, img, input_tensors):
        """
        Args:
            img: (B, 3, H, W) input image
            input_tensors: calibration matrices
        
        Returns:
            dict with 'bev_feat', 'seg_logits', 'seg_pred'
        """
        # Camera Branch → BEV Feature
        bev_feat = self.camera_branch(img, input_tensors)
        
        # Segmentation Head
        seg_out = self.seg_head(bev_feat)
        
        # Format output
        if isinstance(seg_out, dict):
            seg_logits = seg_out['main']
            aux_logits = seg_out.get('aux', None)
        else:
            seg_logits = seg_out
            aux_logits = None
        
        seg_pred = seg_logits.argmax(dim=1)
        
        output = {
            'bev_feat': bev_feat,
            'seg_logits': seg_logits,
            'seg_pred': seg_pred,
        }
        
        if aux_logits is not None:
            output['aux_logits'] = aux_logits
        
        return output