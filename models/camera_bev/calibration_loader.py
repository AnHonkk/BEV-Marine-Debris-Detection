import torch
import torch.nn as nn
import numpy as np

try:
    from scipy.spatial.transform import Rotation as R
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def euler_to_rotation_matrix(euler_deg):
    """
    Euler angles (degrees) to rotation matrix
    순서: XYZ (roll, pitch, yaw)
    """
    if HAS_SCIPY:
        r = R.from_euler('xyz', euler_deg, degrees=True)
        return r.as_matrix()
    else:
        # Manual implementation
        x, y, z = [np.radians(a) for a in euler_deg]
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(x), -np.sin(x)],
            [0, np.sin(x), np.cos(x)]
        ])
        
        Ry = np.array([
            [np.cos(y), 0, np.sin(y)],
            [0, 1, 0],
            [-np.sin(y), 0, np.cos(y)]
        ])
        
        Rz = np.array([
            [np.cos(z), -np.sin(z), 0],
            [np.sin(z), np.cos(z), 0],
            [0, 0, 1]
        ])
        
        return Rz @ Ry @ Rx


class CalibrationLoader:
    """
    Calibration 데이터를 PyTorch 텐서로 변환
    """
    def __init__(self, device='cpu'):
        self.device = device
        
        # Camera Intrinsic (내부 파라미터)
        self.K = np.array([
            [278.27, 0.0, 328.0],
            [0.0, 278.27, 184.0],
            [0.0, 0.0, 1.0]
        ])
        
        # 왜곡 계수
        self.D = np.array([-0.333915, 0.214450, -0.011128, 0.001014, 0.000000])
        
        # Camera-LiDAR Extrinsic
        self.t_vec = np.array([-0.0200, 0.4000, 0.5600])
        self.euler_deg = [4.0000, 100.000, -90.0000]
        
        # Rotation matrix
        self.rot_matrix = euler_to_rotation_matrix(self.euler_deg)
        
        # Camera to LiDAR transform (4x4)
        self.camera2lidar = np.eye(4)
        self.camera2lidar[:3, :3] = self.rot_matrix
        self.camera2lidar[:3, 3] = self.t_vec

    def get_input_tensors(self, batch_size=1):
        """
        BEVFusion 모델 입력용 텐서 생성
        
        Returns:
            dict of tensors, each with shape (B, N, 4, 4) or (B, 4, 4)
        """
        device = self.device
        
        # 1. Camera Intrinsics (B, N, 4, 4)
        intrinsics_4x4 = np.eye(4)
        intrinsics_4x4[:3, :3] = self.K
        camera_intrinsics = torch.from_numpy(intrinsics_4x4).float().to(device)
        camera_intrinsics = camera_intrinsics.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)

        # 2. Camera -> LiDAR (B, N, 4, 4)
        camera2lidar = torch.from_numpy(self.camera2lidar).float().to(device)
        camera2lidar = camera2lidar.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)

        # 3. LiDAR -> Camera (inverse)
        lidar2camera = torch.inverse(camera2lidar)
        
        # 4. LiDAR -> Image
        lidar2image = camera_intrinsics @ lidar2camera

        # 5. Identity matrices for augmentation (no augmentation)
        img_aug_matrix = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)
        lidar_aug_matrix = torch.eye(4, device=device).view(1, 4, 4).repeat(batch_size, 1, 1)
        
        # 6. Ego transforms (identity for single frame)
        lidar2ego = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)
        camera2ego = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)

        return {
            "camera_intrinsics": camera_intrinsics,
            "camera2lidar": camera2lidar,
            "lidar2image": lidar2image,
            "lidar2camera": lidar2camera,
            "lidar2ego": lidar2ego,
            "camera2ego": camera2ego,
            "img_aug_matrix": img_aug_matrix,
            "lidar_aug_matrix": lidar_aug_matrix,
        }
    
    def print_info(self):
        """Calibration 정보 출력"""
        print("=" * 50)
        print("Calibration Info")
        print("=" * 50)
        print(f"\nIntrinsic Matrix (K):\n{self.K}")
        print(f"\nDistortion Coefficients (D):\n{self.D}")
        print(f"\nTranslation (t_vec): {self.t_vec}")
        print(f"Euler Angles (deg): {self.euler_deg}")
        print(f"\nCamera2LiDAR Transform:\n{self.camera2lidar}")
