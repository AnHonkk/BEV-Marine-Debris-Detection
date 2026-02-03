"""
LiDAR Preprocessor (Voxelizer)

400x400 BEV 출력, ±10m 범위, 5cm 해상도

입력: LiDAR PointCloud (N, 4) [x, y, z, intensity]
출력: Voxel features + coords for SparseEncoder
"""

import torch
import torch.nn as nn
from spconv.pytorch.utils import PointToVoxel


class LiDARVoxelizer(nn.Module):
    def __init__(self, 
                 voxel_size=[0.05, 0.05, 8.0],  # [수정] 5cm 해상도, Z는 전체 범위
                 point_cloud_range=[-10.0, -10.0, -3.0, 10.0, 10.0, 5.0],  # [수정] ±10m
                 max_num_points=10,  # [수정] voxel당 최대 포인트
                 max_voxels=160000,  # [수정] 400x400=160000
                 device='cuda'):
        """
        Args:
            voxel_size: [x, y, z] 복셀 크기 (미터 단위)
                - X, Y: 0.05m (5cm) → 20m / 0.05m = 400 grids
                - Z: 8.0m (전체 높이를 하나로)
            point_cloud_range: [x_min, y_min, z_min, x_max, y_max, z_max]
                - ±10m 범위
            max_num_points: 하나의 복셀에 들어갈 최대 포인트 수
            max_voxels: 생성할 최대 복셀 수
        """
        super().__init__()
        self.device = device
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        
        # Grid 크기 계산
        pc_range = point_cloud_range
        self.grid_size = [
            int((pc_range[3] - pc_range[0]) / voxel_size[0]),  # X: 400
            int((pc_range[4] - pc_range[1]) / voxel_size[1]),  # Y: 400
            int((pc_range[5] - pc_range[2]) / voxel_size[2]),  # Z: 1
        ]
        
        # Sparse shape: [Z, Y, X] 순서 (spconv 규칙)
        self.sparse_shape = [self.grid_size[2], self.grid_size[1], self.grid_size[0]]
        
        self.voxel_generator = PointToVoxel(
            vsize_xyz=voxel_size,
            coors_range_xyz=point_cloud_range,
            num_point_features=4,  # x, y, z, intensity
            max_num_points_per_voxel=max_num_points,
            max_num_voxels=max_voxels,
            device=torch.device(device)
        )
        
        print(f"[LiDARVoxelizer] Range: X=[{pc_range[0]}, {pc_range[3]}], Y=[{pc_range[1]}, {pc_range[4]}]")
        print(f"[LiDARVoxelizer] Grid size: {self.grid_size} (X, Y, Z)")
        print(f"[LiDARVoxelizer] Sparse shape: {self.sparse_shape} (Z, Y, X)")
        print(f"[LiDARVoxelizer] Resolution: {voxel_size[0]*100:.1f}cm")

    def forward(self, batch_points):
        """
        Args:
            batch_points (list[torch.Tensor]): (N, 4) 형태의 포인트 클라우드 텐서 리스트
                                               예: [points_sample1, points_sample2, ...]
        
        Returns:
            voxel_features (torch.Tensor): (M, 4) - 복셀별 평균 특징 [x, y, z, intensity]
            coords (torch.Tensor): (M, 4) - 복셀 좌표 [batch_idx, z_idx, y_idx, x_idx]
            batch_size (int): 배치 크기
        """
        batch_voxels = []
        batch_coords = []
        batch_num_points = []

        for batch_idx, points in enumerate(batch_points):
            # numpy → tensor 변환
            if not isinstance(points, torch.Tensor):
                points = torch.from_numpy(points).float()
            points = points.to(self.device)
            
            # 범위 내 포인트만 필터링
            pc_range = self.point_cloud_range
            mask = (
                (points[:, 0] >= pc_range[0]) & (points[:, 0] < pc_range[3]) &
                (points[:, 1] >= pc_range[1]) & (points[:, 1] < pc_range[4]) &
                (points[:, 2] >= pc_range[2]) & (points[:, 2] < pc_range[5])
            )
            points = points[mask]
            
            if len(points) == 0:
                continue
            
            voxels, coords, num_points = self.voxel_generator(points)
            batch_idx_tensor = torch.full((coords.shape[0], 1), batch_idx, dtype=torch.int32, device=self.device)
            coords_padded = torch.cat([batch_idx_tensor, coords], dim=1)
            
            batch_voxels.append(voxels)
            batch_coords.append(coords_padded)
            batch_num_points.append(num_points)

        if not batch_voxels:
            return None, None, len(batch_points)
            
        voxels = torch.cat(batch_voxels, dim=0)       # (Total_M, max_points, 4)
        coords = torch.cat(batch_coords, dim=0)       # (Total_M, 4)
        num_points = torch.cat(batch_num_points, dim=0) # (Total_M, )

        # 평균 특징 계산
        points_sum = voxels.sum(dim=1, keepdim=False)
        normalizer = torch.clamp(num_points.view(-1, 1), min=1.0).type_as(voxels)
        voxel_features = points_sum / normalizer

        return voxel_features, coords, len(batch_points)