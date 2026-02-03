import torch
import torch.nn as nn

def bev_pool(feats, coords, B, Z, H, W):
    assert coords.shape[1] == 4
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
    voxel_coords = ranks[keep].long()
    final_output = torch.zeros(B * Z * H * W, feats.shape[1], device=feats.device, dtype=feats.dtype)
    valid_mask = voxel_coords < (B * Z * H * W)
    final_output[voxel_coords[valid_mask]] = voxel_feats[valid_mask]
    
    final_output = final_output.view(B, Z, H, W, feats.shape[1]).permute(0, 4, 1, 2, 3)
    return final_output

class DepthLSSTransform(nn.Module):
    def __init__(self, in_channels, out_channels, image_size, feature_size, xbound, ybound, zbound, dbound, downsample=1):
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
        
        self.dx = nn.Parameter(dx, requires_grad=False)
        self.bx = nn.Parameter(bx, requires_grad=False)
        self.nx = nn.Parameter(nx, requires_grad=False)

        self.frustum = self.create_frustum()
        self.D = self.frustum.shape[0]

        # [수정됨] Depth Hint Transform
        # 입력이 이미 Feature Scale (Stride 8)이므로, 크기를 유지하기 위해 stride=1로 변경합니다.
        self.dtransform = nn.Sequential(
            nn.Conv2d(1, 8, 1), 
            nn.BatchNorm2d(8), 
            nn.ReLU(True),
            
            # stride 4 -> 1
            nn.Conv2d(8, 32, 5, stride=1, padding=2), 
            nn.BatchNorm2d(32), 
            nn.ReLU(True),
            
            # stride 2 -> 1
            nn.Conv2d(32, 64, 5, stride=1, padding=2), 
            nn.BatchNorm2d(64), 
            nn.ReLU(True),
        )
        
        self.depthnet = nn.Sequential(
            nn.Conv2d(in_channels + 64, in_channels, 3, padding=1), nn.BatchNorm2d(in_channels), nn.ReLU(True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.BatchNorm2d(in_channels), nn.ReLU(True),
            nn.Conv2d(in_channels, self.D + self.C, 1),
        )

        if downsample > 1:
            self.downsample_layer = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, stride=downsample, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(True),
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
        return nn.Parameter(torch.stack((xs, ys, ds), -1), requires_grad=False)

    def get_geometry(self, camera2lidar_rots, camera2lidar_trans, intrins, post_rots, post_trans):
        B, N, _ = camera2lidar_trans.shape
        points = self.frustum - post_trans.view(B, N, 1, 1, 1, 3)
        points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))
        points = torch.cat((points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3], points[:, :, :, :, :, 2:3]), 5)
        combine = camera2lidar_rots.matmul(torch.inverse(intrins))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += camera2lidar_trans.view(B, N, 1, 1, 1, 3)
        return points

    def get_cam_feats(self, x, d):
        B, N, C, fH, fW = x.shape
        
        # Depth Hint가 없으면 0으로 초기화 (Feature 크기와 동일하게)
        if d is None:
            d = torch.zeros((B, N, 1, fH, fW), dtype=x.dtype, device=x.device)
            
        d = d.view(B * N, *d.shape[2:])
        x = x.view(B * N, C, fH, fW)
        
        d = self.dtransform(d)
        
        # 이제 d와 x의 H, W가 같으므로 cat 가능
        x = torch.cat([d, x], dim=1)
        x = self.depthnet(x)
        depth = x[:, : self.D].softmax(dim=1)
        x = depth.unsqueeze(1) * x[:, self.D : (self.D + self.C)].unsqueeze(2)
        x = x.view(B, N, self.C, self.D, fH, fW)
        x = x.permute(0, 1, 3, 4, 5, 2)
        return x

    def voxel_pooling(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W
        x = x.reshape(Nprime, C)
        geom_feats = ((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)
        batch_ix = torch.cat([torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long) for ix in range(B)])
        geom_feats = torch.cat((geom_feats, batch_ix), 1)
        kept = (geom_feats[:, 0] >= 0) & (geom_feats[:, 0] < self.nx[0]) & \
               (geom_feats[:, 1] >= 0) & (geom_feats[:, 1] < self.nx[1]) & \
               (geom_feats[:, 2] >= 0) & (geom_feats[:, 2] < self.nx[2])
        x = x[kept]
        geom_feats = geom_feats[kept]
        x = bev_pool(x, geom_feats, B, self.nx[2], self.nx[1], self.nx[0])
        return torch.cat(x.unbind(dim=2), 1)

    def forward(self, img, radar, camera2lidar, camera_intrinsics, img_aug_matrix, **kwargs):
        geom = self.get_geometry(camera2lidar[..., :3, :3], camera2lidar[..., :3, 3], camera_intrinsics[..., :3, :3], img_aug_matrix[..., :3, :3], img_aug_matrix[..., :3, 3])
        x = self.get_cam_feats(img, radar)
        x = self.voxel_pooling(geom, x)
        return self.downsample_layer(x)