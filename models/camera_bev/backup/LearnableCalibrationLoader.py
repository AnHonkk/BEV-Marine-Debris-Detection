import torch
import torch.nn as nn
import numpy as np
import cv2

class LearnableCalibration(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

        # 1. 고정된 초기값 (Initial Guess) - Numpy
        # Camera Intrinsic
        self.K_fixed = torch.tensor([
            [278.27, 0.0, 328.0],
            [0.0, 278.27, 184.0],
            [0.0, 0.0, 1.0]
        ], dtype=torch.float32, device=device)
        
        # Distortion Coefficients
        self.D = np.array([-0.333915, 0.214450, -0.011128, 0.001014, 0.000000])

        # Extrinsic 초기값 (Camera -> LiDAR)
        t_vec_init = torch.tensor([-0.0200, 0.4000, 0.5600], dtype=torch.float32, device=device)
        
        # Euler Angles -> Rotation Matrix (초기값 고정)
        r_init_np = self._euler_to_matrix_numpy([4.0, 100.0, -90.0]) 
        self.R_init = torch.from_numpy(r_init_np).float().to(device)
        self.T_init = t_vec_init

        # 2. 학습 가능한 파라미터 (Learnable Parameters) - nn.Parameter
        # 1) 회전 보정 (Delta Rotation): euler angles (rad)
        self.delta_r = nn.Parameter(torch.zeros(3, dtype=torch.float32, device=device))
        
        # 2) 평행이동 보정 (Delta Translation): meters
        self.delta_t = nn.Parameter(torch.zeros(3, dtype=torch.float32, device=device))

        # 3) 내부 파라미터 미세조정 (Focal Length, Center)
        self.delta_k = nn.Parameter(torch.zeros(4, dtype=torch.float32, device=device)) # fx, fy, cx, cy

    def _euler_to_matrix_numpy(self, euler_deg):
        """초기화를 위한 Numpy 기반 유틸리티"""
        from scipy.spatial.transform import Rotation as R
        return R.from_euler('xyz', euler_deg, degrees=True).as_matrix()

    def _compute_rotation_matrix(self, euler_angles):
        """
        미분 가능한 회전 행렬 생성 함수
        """
        x, y, z = euler_angles[0], euler_angles[1], euler_angles[2]
        
        cx, sx = torch.cos(x), torch.sin(x)
        cy, sy = torch.cos(y), torch.sin(y)
        cz, sz = torch.cos(z), torch.sin(z)

        # Rotation X
        Rx = torch.eye(3, device=self.device)
        Rx[1, 1], Rx[1, 2] = cx, -sx
        Rx[2, 1], Rx[2, 2] = sx, cx

        # Rotation Y
        Ry = torch.eye(3, device=self.device)
        Ry[0, 0], Ry[0, 2] = cy, sy
        Ry[2, 0], Ry[2, 2] = -sy, cy

        # Rotation Z
        Rz = torch.eye(3, device=self.device)
        Rz[0, 0], Rz[0, 1] = cz, -sz
        Rz[1, 0], Rz[1, 1] = sz, cz
        return Rz @ Ry @ Rx

    def undistort_image(self, img):
        """이미지 왜곡 보정 (전처리 단계)"""
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy() # OpenCV 사용을 위해 변환
            
        h, w = img.shape[:2]
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            self.K_fixed.cpu().numpy(), self.D, (w,h), 1, (w,h)
        )
        undistorted_img = cv2.undistort(
            img, self.K_fixed.cpu().numpy(), self.D, None, new_camera_matrix
        )
        return undistorted_img, new_camera_matrix

    def forward(self, batch_size=1):
        """
        학습 가능한 파라미터가 적용된 캘리브레이션 텐서를 반환
        """
        # 1. Rotation Matrix 구성 (Initial * Delta)
        # Delta R을 회전 행렬로 변환
        R_delta = self._compute_rotation_matrix(self.delta_r)
        
        # 최종 Rotation = R_init @ R_delta (미세 회전 적용)
        R_final = self.R_init @ R_delta

        # 2. Translation 구성 (Initial + Delta)
        T_final = self.T_init + self.delta_t

        # 3. Camera -> LiDAR Matrix (4x4) 조립
        camera2lidar = torch.eye(4, device=self.device)
        camera2lidar[:3, :3] = R_final
        camera2lidar[:3, 3] = T_final

        # 4. Intrinsic 구성 (Initial + Delta)
        K_final = self.K_fixed.clone()
        # fx, fy, cx, cy 미세 보정
        K_final[0, 0] += self.delta_k[0]
        K_final[1, 1] += self.delta_k[1]
        K_final[0, 2] += self.delta_k[2]
        K_final[1, 2] += self.delta_k[3]

        # 4x4 확장
        intrinsics_4x4 = torch.eye(4, device=self.device)
        intrinsics_4x4[:3, :3] = K_final

        # 5. Batch 확장 (B, 1, 4, 4)
        camera2lidar_b = camera2lidar.view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)
        intrinsics_b = intrinsics_4x4.view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)

        # 6. LiDAR -> Image (Inverse & Multiply)
        lidar2camera_b = torch.inverse(camera2lidar_b)
        lidar2image_b = intrinsics_b @ lidar2camera_b

        identity_4x4 = torch.eye(4, device=self.device).view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)
        lidar_aug = torch.eye(4, device=self.device).view(1, 4, 4).repeat(batch_size, 1, 1)

        return {
            "camera_intrinsics": intrinsics_b,
            "camera2lidar": camera2lidar_b,
            "lidar2image": lidar2image_b,
            "lidar2camera": lidar2camera_b,
            "lidar2ego": identity_4x4,
            "camera2ego": identity_4x4,
            "img_aug_matrix": identity_4x4,
            "lidar_aug_matrix": lidar_aug,
        }