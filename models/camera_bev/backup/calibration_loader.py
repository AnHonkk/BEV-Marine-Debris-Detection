import torch
import numpy as np
import cv2  # OpenCV (왜곡 보정용)
from scipy.spatial.transform import Rotation as R

class CalibrationConverter:
    def __init__(self):
        # Camera Intrinsic (내부 파라미터)
        self.K = np.array([
            [278.27, 0.0, 328.0],
            [0.0, 278.27, 184.0],
            [0.0, 0.0, 1.0]
        ])
        
        # 왜곡 계수 (Distortion Coefficients)
        self.D = np.array([-0.333915, 0.214450, -0.011128, 0.001014, 0.000000])

        # Camera-LiDAR Extrinsic (외부 파라미터)
        self.t_vec = np.array([-0.0200, 0.4000, 0.5600])
        euler_deg = [4.0000, 100.000, -90.0000]
        
        r = R.from_euler('xyz', euler_deg, degrees=True)
        self.rot_matrix = r.as_matrix()
        self.camera2lidar = np.eye(4)
        self.camera2lidar[:3, :3] = self.rot_matrix
        self.camera2lidar[:3, 3] = self.t_vec

    def undistort_image(self, img):
        """
        모델 입력 전 이미지를 왜곡 보정(Undistort)
        """
        h, w = img.shape[:2]
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w,h), 1, (w,h))
        undistorted_img = cv2.undistort(img, self.K, self.D, None, new_camera_matrix)
        return undistorted_img, new_camera_matrix

    def get_input_tensors(self, batch_size=1):
        """
        BEVFusion 모델 입력용 텐서 생성
        """
        # 1. Camera Intrinsics (B, 1, 4, 4)
        intrinsics_4x4 = np.eye(4)
        intrinsics_4x4[:3, :3] = self.K
        
        camera_intrinsics = torch.from_numpy(intrinsics_4x4).float()
        camera_intrinsics = camera_intrinsics.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)

        # 2. Camera -> LiDAR (B, 1, 4, 4)
        camera2lidar = torch.from_numpy(self.camera2lidar).float()
        camera2lidar = camera2lidar.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)

        # 3. LiDAR -> Image (B, 1, 4, 4)
        lidar2camera = torch.inverse(camera2lidar)
        lidar2image = camera_intrinsics @ lidar2camera

        img_aug_matrix = torch.eye(4).float().view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)
        lidar_aug_matrix = torch.eye(4).float().view(1, 4, 4).repeat(batch_size, 1, 1)
        lidar2ego = torch.eye(4).float().view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)
        camera2ego = torch.eye(4).float().view(1, 1, 4, 4).repeat(batch_size, 1, 1, 1)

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