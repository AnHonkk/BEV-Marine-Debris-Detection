"""
BEVFusion Model

Camera + LiDAR → BEV Fusion → Segmentation

Fusion 모드만 지원 (Camera + LiDAR 모두 필요)
"""

import torch
import torch.nn as nn
from typing import Dict, List

from models.lidar_bev.lidar_preprocessor import LiDARVoxelizer
from models.lidar_bev.lidar_encoder import SparseEncoder
from models.camera_bev.camera_branch import CameraBranch
from models.fusion.conv_fuser import ConvFuser
from models.heads.bev_segmentation_head import BEVSegmentationHead


class BEVFusion(nn.Module):
    """
    BEVFusion: Camera + LiDAR BEV Segmentation
    
    Pipeline:
        Camera Image ──→ CameraBranch ──→ Camera BEV ──┐
                                                       ├──→ Fuser ──→ Head ──→ Segmentation
        LiDAR Points ──→ Voxelizer ──→ Encoder ──→ LiDAR BEV ──┘
    
    Output: (B, num_classes, 400, 400)
    """
    
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        
        lidar_cfg = config.get('lidar_config', {})
        model_cfg = config.get('model_config', {})
        
        # 1. LiDAR Branch
        self.lidar_voxelizer = LiDARVoxelizer(
            voxel_size=config['voxel_size'],
            point_cloud_range=config['point_cloud_range'],
            max_num_points=lidar_cfg.get('max_num_points', 10),
            max_voxels=lidar_cfg.get('max_voxels', 160000),
            device=config.get('device', 'cuda')
        )
        self.lidar_encoder = SparseEncoder(
            in_channels=lidar_cfg.get('input_channels', 4),
            sparse_shape=self.lidar_voxelizer.sparse_shape,
            output_channels=model_cfg['lidar_encoder']['output_channels']
        )
        
        # 2. Camera Branch
        self.camera_branch = CameraBranch(config)
        
        # 3. Fusion
        self.fuser = ConvFuser(
            in_channels_list=model_cfg['fuser']['in_channels'],
            out_channels=model_cfg['fuser']['out_channels']
        )
        
        # 4. Segmentation Head
        self.head = BEVSegmentationHead(
            in_channels=model_cfg['fuser']['out_channels'],
            num_classes=config['num_classes']
        )
        
        self.num_classes = config['num_classes']
        self.bev_size = config.get('bev_size', [400, 400])
        
        print(f"[BEVFusion] BEV: {self.bev_size}, Classes: {self.num_classes}")

    def forward(self, 
                img: torch.Tensor, 
                points: List[torch.Tensor],
                **kwargs) -> Dict[str, torch.Tensor]:
        """
        Args:
            img: (B, 3, H, W) 카메라 이미지
            points: list of (N, 4) LiDAR 포인트클라우드
            **kwargs: calibration tensors
        
        Returns:
            dict:
                - 'seg_logits': (B, num_classes, 400, 400)
                - 'seg_pred': (B, 400, 400)
        """
        batch_size = img.shape[0]
        
        # 1. LiDAR
        voxel_features, coords, _ = self.lidar_voxelizer(points)
        lidar_bev = self.lidar_encoder(voxel_features, coords, batch_size)
        
        # 2. Camera
        camera_bev = self.camera_branch(img, kwargs)
        
        # 3. Fusion
        fused_bev = self.fuser([camera_bev, lidar_bev])
        
        # 4. Head
        seg_output = self.head(fused_bev)
        
        if isinstance(seg_output, dict):
            seg_logits = seg_output['main']
        else:
            seg_logits = seg_output
        
        return {
            'seg_logits': seg_logits,
            'seg_pred': seg_logits.argmax(dim=1)
        }


def get_default_config():
    """기본 설정"""
    return {
        'device': 'cuda',
        'point_cloud_range': [-10.0, -10.0, -3.0, 10.0, 10.0, 5.0],
        'voxel_size': [0.05, 0.05, 8.0],
        'bev_size': [400, 400],
        'num_classes': 3,
        'camera_config': {
            'image_size': [368, 640],
            'depth_range': [0.5, 20.0, 0.5],
        },
        'lidar_config': {
            'input_channels': 4,
            'max_num_points': 10,
            'max_voxels': 160000,
        },
        'model_config': {
            'camera_encoder': {
                'backbone': 'convnext_tiny',
                'pretrained': True,
                'fpn_out_channels': 256,
                'vtransform_out_channels': 64,
            },
            'lidar_encoder': {
                'output_channels': 64,
            },
            'fuser': {
                'in_channels': [64, 64],
                'out_channels': 128,
            },
        },
        'camera_intrinsic': {
            'fx': 278.27, 'fy': 278.27,
            'cx': 328.0, 'cy': 184.0,
        },
        'camera_extrinsic': {
            'translation': [-0.02, 0.4, 0.56],
            'rotation_euler_deg': [4.0, 100.0, -90.0],
        },
    }