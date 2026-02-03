"""
LiDAR Sparse Encoder

400x400 BEV 출력, 다운샘플링 없이 크기 유지

입력: Voxel features (M, 4) + coords (M, 4)
출력: BEV features (B, C, 400, 400)
"""

import torch
import torch.nn as nn
import spconv.pytorch as spconv


class SparseEncoder(nn.Module):
    def __init__(
        self,
        in_channels=4,
        sparse_shape=[1, 400, 400],  # [수정] [Z, Y, X] - Z=1로 고정
        base_channels=16,
        output_channels=64,  # [수정] Camera Branch와 맞춤
        # [수정] 다운샘플링 제거 - SubMConv만 사용하여 크기 유지
        encoder_channels=((16, 16), (32, 32), (64, 64)),
        encoder_paddings=((1, 1), (1, 1), (1, 1)),
    ):
        """
        Args:
            in_channels: 입력 채널 (x, y, z, intensity = 4)
            sparse_shape: [Z, Y, X] = [1, 400, 400]
            base_channels: 기본 채널 수
            output_channels: 출력 채널 수 (Camera Branch와 동일하게)
            encoder_channels: 각 스테이지별 채널 수
            encoder_paddings: 각 레이어 패딩
        """
        super().__init__()
        self.sparse_shape = sparse_shape
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.output_channels = output_channels
        
        # 1. Input Convolution
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, base_channels, 3, padding=1, bias=False, indice_key='subm_input'),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(),
        )

        # 2. Encoder Layers (크기 유지 - SubMConv만 사용)
        self.encoder_layers = nn.ModuleList()
        current_channels = base_channels

        for i, blocks in enumerate(encoder_channels):
            blocks_list = []
            for j, out_channels in enumerate(blocks):
                padding = encoder_paddings[i][j]
                
                # [수정] 모든 레이어에서 SubMConv 사용 (다운샘플링 없음)
                blocks_list.append(
                    spconv.SubMConv3d(
                        current_channels, out_channels, 3, 
                        padding=padding, bias=False, 
                        indice_key=f'subm{i}_{j}'
                    )
                )
                blocks_list.append(nn.BatchNorm1d(out_channels))
                blocks_list.append(nn.ReLU())
                current_channels = out_channels

            self.encoder_layers.append(spconv.SparseSequential(*blocks_list))

        # 3. Output Convolution
        self.conv_out = spconv.SparseSequential(
            spconv.SubMConv3d(
                current_channels, 
                output_channels, 
                kernel_size=1,
                bias=False,
                indice_key='subm_out'
            ),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(),
        )
        
        print(f"[SparseEncoder] Sparse shape: {sparse_shape} (Z, Y, X)")
        print(f"[SparseEncoder] Output channels: {output_channels}")
        print(f"[SparseEncoder] No downsampling - maintains 400x400")

    def forward(self, voxel_features, coors, batch_size):
        """
        Args:
            voxel_features: (M, 4) voxel 특징
            coors: (M, 4) [batch_idx, z, y, x]
            batch_size: 배치 크기
        
        Returns:
            spatial_features: (B, C, 400, 400) BEV 특징 맵
        """
        # coords는 int32 필수
        coors = coors.int()
        
        input_sp_tensor = spconv.SparseConvTensor(
            voxel_features, coors, self.sparse_shape, batch_size
        )

        x = self.conv_input(input_sp_tensor)
        
        for encoder_layer in self.encoder_layers:
            x = encoder_layer(x)

        out = self.conv_out(x)
        
        # Dense 변환
        spatial_features = out.dense()  # (B, C, Z, Y, X)

        N, C, D, H, W = spatial_features.shape
        
        # Z 차원 제거 (D=1이므로)
        # (B, C, 1, 400, 400) → (B, C, 400, 400)
        spatial_features = spatial_features.view(N, C * D, H, W)

        return spatial_features


# ==========================================
# LiDAR Branch 통합
# ==========================================

class LiDARBranch(nn.Module):
    """
    LiDAR Branch for BEVFusion
    
    PointCloud → Voxelizer → SparseEncoder → BEV Features (400x400)
    """
    
    def __init__(self, 
                 voxel_size=[0.05, 0.05, 8.0],
                 point_cloud_range=[-10.0, -10.0, -3.0, 10.0, 10.0, 5.0],
                 output_channels=64,
                 device='cuda'):
        super().__init__()
        
        from lidar_preprocessor import LiDARVoxelizer
        
        # Voxelizer
        self.voxelizer = LiDARVoxelizer(
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            device=device
        )
        
        # Sparse Encoder
        self.encoder = SparseEncoder(
            in_channels=4,
            sparse_shape=self.voxelizer.sparse_shape,
            output_channels=output_channels,
        )
        
        self.output_channels = output_channels
        self.device = device
        
        print(f"[LiDARBranch] Output: (B, {output_channels}, 400, 400)")
    
    def forward(self, batch_points):
        """
        Args:
            batch_points: list of (N, 4) point clouds
        
        Returns:
            bev_features: (B, C, 400, 400)
        """
        voxel_features, coords, batch_size = self.voxelizer(batch_points)
        
        if voxel_features is None:
            # 빈 입력 처리
            return torch.zeros(
                batch_size, self.output_channels, 400, 400,
                device=self.device
            )
        
        bev_features = self.encoder(voxel_features, coords, batch_size)
        
        return bev_features