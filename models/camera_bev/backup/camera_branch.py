import torch
import torch.nn as nn
from .camera_encoder import CameraEncoder
from .vtransform import DepthLSSTransform

class CameraBranch(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        model_cfg = config['model_config']
        
        # 1. Config에서 이미지 크기 가져오기
        img_size = config['camera_config']['image_size'] 
        
        # 2. Camera Encoder 초기화
        self.encoder = CameraEncoder(
            backbone_name=model_cfg['camera_encoder']['backbone'],
            out_channels=model_cfg['camera_encoder']['fpn_out_channels'],
            vtransform_out_channels=model_cfg['camera_encoder']['vtransform_out_channels'],
            image_size=tuple(img_size)
        )
        
        feat_H = img_size[0] // 8
        feat_W = img_size[1] // 8
        
        # LiDAR Encoder의 다운샘플링
        ds_factor = model_cfg['lidar_encoder']['downsample_factor']
        pc_range = config['point_cloud_range']
        z_min = pc_range[2]
        z_max = pc_range[5]
        z_step = z_max - z_min 

        self.vtransform = DepthLSSTransform(
            in_channels=model_cfg['camera_encoder']['vtransform_out_channels'],
            out_channels=80,
            image_size=img_size,
            feature_size=[feat_H, feat_W],
            
            # X, Y는 Config의 정밀도(1.25cm)를 따름
            xbound=[
                pc_range[0], 
                pc_range[3], 
                config['voxel_size'][0] * ds_factor
            ],
            ybound=[
                pc_range[1], 
                pc_range[4], 
                config['voxel_size'][1] * ds_factor
            ],
            
            # Z는 위에서 계산한 1개 층 설정 적용
            zbound=[z_min, z_max, z_step], 
            
            dbound=config['camera_config']['depth_range'],
            downsample=1
        )

    def forward(self, img, input_tensors):
        # 1. Feature Extraction (Swin-T + FPN)
        img_feats = self.encoder(img)
        
        # 2. View Transform (LSS -> BEV Pool)
        bev_map = self.vtransform(img=img_feats, radar=None, **input_tensors)
        
        return bev_map