import numpy as np

# ==============================================================================
# 1. 환경 및 출력 설정 (Environment & Output)
# ==============================================================================
BEV_OUTPUT_SIZE = (400, 400)

# 탐지 범위: 20m x 20m (중심에서 ±10m)
POINT_CLOUD_RANGE = [-10.0, -10.0, -5.0, 10.0, 10.0, 3.0]

# ==============================================================================
# 2. LiDAR 설정 (Ouster OS1-32)
# ==============================================================================
# [핵심 수정] Voxel Size Z축 변경 (0.2 -> 8.0)
# 전체 높이(8.0m)를 하나의 Voxel로 처리하여 Z축 차원을 1로 만듭니다. (Pillar 방식)
# 이렇게 하면 LiDAR 출력 채널이 정확히 128개가 되어 Fusion 에러가 해결됩니다.
VOXEL_SIZE = [0.0125, 0.0125, 8.0]

# LiDAR Grid Size (H, W, Z)
# 계산 결과: Z = 8.0 / 8.0 = 1 (1개의 층)
GRID_SIZE = [
    int((POINT_CLOUD_RANGE[3] - POINT_CLOUD_RANGE[0]) / VOXEL_SIZE[0]),
    int((POINT_CLOUD_RANGE[4] - POINT_CLOUD_RANGE[1]) / VOXEL_SIZE[1]),
    int((POINT_CLOUD_RANGE[5] - POINT_CLOUD_RANGE[2]) / VOXEL_SIZE[2])
]

LIDAR_CONFIG = {
    "type": "OusterOS1-32",
    "voxel_size": VOXEL_SIZE,
    "range": POINT_CLOUD_RANGE,
    "max_num_points": 10,   
    "max_voxels": 90000,    
    "input_channels": 4,    
}

# ==============================================================================
# 3. 카메라 설정 (Single Front Camera)
# ==============================================================================
CAMERA_CONFIG = {
    "num_cameras": 1,
    "image_size": [640, 368], 
    "resize_lim": [0.38, 0.55],
    "img_mean": [123.675, 116.28, 103.53],
    "img_std": [58.395, 57.12, 57.375],
    
    # Depth Range (10m 이내 정밀 탐지)
    "depth_range": [1.0, 10.0, 0.25], 
}

# ==============================================================================
# 4. 모델 아키텍처 설정 (Model Architecture)
# ==============================================================================
MODEL_CONFIG = {
    "lidar_encoder": {
        "in_channels": 4,
        "sparse_shape": GRID_SIZE[::-1], # [1, 1600, 1600] -> Z=1 확인
        "output_channels": 128,
        
        # [주의] 앞서 lidar_encoder.py를 수정하여 3단계(4x)로 바꿨으므로 4로 설정
        "downsample_factor": 4, 
    },
    
    "camera_encoder": {
        "backbone": "swin_tiny_patch4_window7_224", 
        "vtransform_out_channels": 80, 
        "fpn_out_channels": 256,       
    },
    
    "fuser": {
        "type": "ConvFuser",
        "in_channels": [80, 128], # 이제 LiDAR가 128로 들어오므로 일치함!
        "out_channels": 256,
    },
    
    "head": {
        "type": "BEVSegmentationHead",
        "in_channels": 256,
        "num_classes": 2, 
        "loss_weight": 1.0,
    }
}