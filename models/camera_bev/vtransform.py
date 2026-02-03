import torch
import torch.nn as nn

def bev_pool_v2(feats, coords, B, Z, H, W):
    """
    BEV Pooling (Splatting) - Pure PyTorch Implementation
    수정: 인덱스 타입 및 범위 체크 추가
    """
    assert coords.shape[1] == 4
    
    # 인덱스를 long 타입으로 변환
    coords = coords.long()
    
    ranks = (
        coords[:, 3] * (Z * H * W)
        + coords[:, 2] * (H * W)
        + coords[:, 1] * (W)
        + coords[:, 0]
    )
    
    order = ranks.argsort()
    ranks, feats = ranks[order], feats[order]
    
    keep = torch.ones_like(ranks, dtype=torch.bool)
    keep[:-1] = ranks[1:] != ranks[:-1]
    
    cumsum = torch.cumsum(feats, dim=0)
    cumsum = cumsum[keep]
    cumsum = torch.cat([torch.zeros_like(cumsum[:1]), cumsum], dim=0)
    voxel_feats = cumsum[1:] - cumsum[:-1]
    
    # 명시적 long 변환 및 범위 체크
    voxel_coords = ranks[keep].long()
    max_idx = B * Z * H * W
    
    final_output = torch.zeros(max_idx, feats.shape[1], device=feats.device, dtype=feats.dtype)
    
    # 유효한 인덱스만 사용
    valid_mask = (voxel_coords >= 0) & (voxel_coords < max_idx)
    if valid_mask.any():
        final_output[voxel_coords[valid_mask]] = voxel_feats[valid_mask]
    
    final_output = final_output.view(B, Z, H, W, feats.shape[1]).permute(0, 4, 1, 2, 3)
    return final_output


class DepthLSSTransform(nn.Module):
    def __init__(self, in_channels, out_channels, image_size, feature_size, 
                 xbound, ybound, zbound, dbound, downsample=1):
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.feature_size = feature_size
        self.xbound = xbound
        self.ybound = ybound
        self.zbound = zbound
        self.dbound = dbound
        self.C = out_channels
        self.downsample = downsample

        dx = torch.tensor([row[2] for row in [xbound, ybound, zbound]])
        bx = torch.tensor([row[0] + row[2] / 2.0 for row in [xbound, ybound, zbound]])
        nx = torch.LongTensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]])
        
        self.register_buffer('dx', dx)
        self.register_buffer('bx', bx)
        self.register_buffer('nx', nx)

        self.frustum = nn.Parameter(self.create_frustum(), requires_grad=False)
        self.D = self.frustum.shape[0]

        # Depth Hint Transform (stride=1로 유지)
        self.dtransform = nn.Sequential(
            nn.Conv2d(1, 8, 1), 
            nn.BatchNorm2d(8), 
            nn.ReLU(True),
            nn.Conv2d(8, 32, 5, stride=1, padding=2), 
            nn.BatchNorm2d(32), 
            nn.ReLU(True),
            nn.Conv2d(32, 64, 5, stride=1, padding=2), 
            nn.BatchNorm2d(64), 
            nn.ReLU(True),
        )
        
        self.depthnet = nn.Sequential(
            nn.Conv2d(in_channels + 64, in_channels, 3, padding=1), 
            nn.BatchNorm2d(in_channels), 
            nn.ReLU(True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1), 
            nn.BatchNorm2d(in_channels), 
            nn.ReLU(True),
            nn.Conv2d(in_channels, self.D + self.C, 1),
        )

        if downsample > 1:
            self.downsample_layer = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), 
                nn.BatchNorm2d(out_channels), 
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, stride=downsample, padding=1, bias=False), 
                nn.BatchNorm2d(out_channels), 
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), 
                nn.BatchNorm2d(out_channels), 
                nn.ReLU(True),
            )
        else:
            self.downsample_layer = nn.Identity()

    def create_frustum(self):
        iH, iW = self.image_size
        fH, fW = self.feature_size
        
        ds = torch.arange(*self.dbound, dtype=torch.float).view(-1, 1, 1).expand(-1, fH, fW)
        D, _, _ = ds.shape
        
        xs = torch.linspace(0, iW - 1, fW, dtype=torch.float).view(1, 1, fW).expand(D, fH, fW)
        ys = torch.linspace(0, iH - 1, fH, dtype=torch.float).view(1, fH, 1).expand(D, fH, fW)
        
        return torch.stack((xs, ys, ds), -1)

    def get_geometry(self, camera2lidar_rots, camera2lidar_trans, intrins, post_rots, post_trans):
        B, N, _ = camera2lidar_trans.shape
        
        # frustum을 device로 이동
        frustum = self.frustum.to(camera2lidar_trans.device)
        
        points = frustum - post_trans.view(B, N, 1, 1, 1, 3)
        points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))
        
        # (x, y, z) -> (x*z, y*z, z)
        points = torch.cat((points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3], 
                           points[:, :, :, :, :, 2:3]), 5)
        
        combine = camera2lidar_rots.matmul(torch.inverse(intrins))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += camera2lidar_trans.view(B, N, 1, 1, 1, 3)
        
        return points

    def get_cam_feats(self, x, d):
        B, N, C, fH, fW = x.shape
        
        # Depth Hint가 없으면 0으로 초기화
        if d is None:
            d = torch.zeros((B, N, 1, fH, fW), dtype=x.dtype, device=x.device)
            
        d = d.view(B * N, *d.shape[2:])
        x = x.view(B * N, C, fH, fW)
        
        d = self.dtransform(d)
        
        x = torch.cat([d, x], dim=1)
        x = self.depthnet(x)
        
        depth = x[:, :self.D].softmax(dim=1)
        feat = x[:, self.D:(self.D + self.C)]
        
        x = depth.unsqueeze(1) * feat.unsqueeze(2)
        x = x.view(B, N, self.C, self.D, fH, fW)
        x = x.permute(0, 1, 3, 4, 5, 2)  # (B, N, D, H, W, C)
        
        return x

    def voxel_pooling(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W
        
        x = x.reshape(Nprime, C)
        
        # geometry를 voxel 좌표로 변환
        geom_feats = ((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)
        
        # batch index 추가
        batch_ix = torch.cat([
            torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long) 
            for ix in range(B)
        ])
        geom_feats = torch.cat((geom_feats, batch_ix), 1)
        
        # 유효한 voxel만 선택
        kept = (
            (geom_feats[:, 0] >= 0) & (geom_feats[:, 0] < self.nx[0]) &
            (geom_feats[:, 1] >= 0) & (geom_feats[:, 1] < self.nx[1]) &
            (geom_feats[:, 2] >= 0) & (geom_feats[:, 2] < self.nx[2])
        )
        
        x = x[kept]
        geom_feats = geom_feats[kept]
        
        # BEV pooling
        x = bev_pool_v2(x, geom_feats, B, self.nx[2].item(), self.nx[1].item(), self.nx[0].item())
        
        # Z 차원 flatten (Z개의 채널로)
        x = torch.cat(x.unbind(dim=2), 1)
        
        return x

    def forward(self, img, radar, camera2lidar, camera_intrinsics, img_aug_matrix, **kwargs):
        # Geometry 계산
        geom = self.get_geometry(
            camera2lidar[..., :3, :3], 
            camera2lidar[..., :3, 3],
            camera_intrinsics[..., :3, :3], 
            img_aug_matrix[..., :3, :3], 
            img_aug_matrix[..., :3, 3]
        )
        
        # Camera features with depth
        x = self.get_cam_feats(img, radar)
        
        # Voxel pooling to BEV
        x = self.voxel_pooling(geom, x)
        
        return self.downsample_layer(x)
