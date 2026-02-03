"""
BEVFusion Dataset

Marine Debris BEV Segmentation 학습용 Dataset

Features:
- Fisheye 이미지 왜곡 보정 (undistort)
- LiDAR-Camera calibration
- Data augmentation
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import pickle
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy.spatial.transform import Rotation as R


# ==========================================
# Fisheye Undistortion
# ==========================================

class FisheyeUndistorter:
    """
    Fisheye 카메라 왜곡 보정
    
    OpenCV의 fisheye 모델 사용
    """
    
    def __init__(self, 
                 K: np.ndarray,
                 D: np.ndarray,
                 image_size: Tuple[int, int],
                 balance: float = 0.5):
        """
        Args:
            K: 카메라 내부 파라미터 (3x3)
            D: 왜곡 계수 (4,) 또는 (5,)
            image_size: (width, height)
            balance: 0.0=최대 crop, 1.0=전체 유지 (검은 영역 포함)
        """
        self.K = K.astype(np.float64)
        # fisheye 모델은 4개 계수만 사용 (k1, k2, k3, k4)
        self.D = D.astype(np.float64).flatten()[:4]
        self.image_size = image_size  # (W, H)
        
        # 새로운 카메라 행렬 계산
        self.new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.K, self.D, image_size, np.eye(3), balance=balance
        )
        
        # Undistort map 미리 계산 (속도 향상)
        self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
            self.K, self.D, np.eye(3), self.new_K, image_size, cv2.CV_16SC2
        )
        
        print(f"[FisheyeUndistorter] Initialized")
        print(f"  Image size: {image_size}")
        print(f"  Balance: {balance}")
    
    def undistort(self, img: np.ndarray) -> np.ndarray:
        """이미지 왜곡 보정"""
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)
    
    def get_new_K(self) -> np.ndarray:
        """보정 후 카메라 내부 파라미터 반환 (3x3)"""
        return self.new_K.copy()
    
    def get_new_K_4x4(self) -> np.ndarray:
        """보정 후 카메라 내부 파라미터 반환 (4x4)"""
        K_4x4 = np.eye(4, dtype=np.float64)
        K_4x4[:3, :3] = self.new_K
        return K_4x4


# ==========================================
# Dataset
# ==========================================

class BEVFusionDataset(Dataset):
    """
    BEVFusion Dataset
    
    Returns:
        img: (3, H, W) normalized image tensor (undistorted)
        points: (N, 4) LiDAR points
        bev_label: (400, 400) segmentation label
        calibration: dict of calibration tensors
    """
    
    def __init__(self,
                 data_dir: str,
                 pkl_file: str,
                 config: dict,
                 augment: bool = False,
                 undistort: bool = True):
        """
        Args:
            data_dir: 데이터 폴더 (images/, pointclouds/, bev_labels/)
            pkl_file: info pkl 파일 경로
            config: 설정 딕셔너리
            augment: 데이터 증강 여부
            undistort: Fisheye 왜곡 보정 여부
        """
        self.data_dir = Path(data_dir)
        self.config = config
        self.augment = augment
        self.do_undistort = undistort
        
        # Load infos
        with open(pkl_file, 'rb') as f:
            self.infos = pickle.load(f)
        
        # Image size
        self.img_h, self.img_w = config['camera_config']['image_size']
        
        # Fisheye undistorter 설정
        if self.do_undistort:
            cam_cfg = config.get('camera_intrinsic', {})
            
            # Original K (3x3)
            K = np.array([
                [cam_cfg.get('fx', 278.27), 0, cam_cfg.get('cx', 328.0)],
                [0, cam_cfg.get('fy', 278.27), cam_cfg.get('cy', 184.0)],
                [0, 0, 1]
            ], dtype=np.float64)
            
            # Distortion coefficients
            D = np.array(cam_cfg.get('D', [-0.333915, 0.214450, -0.011128, 0.001014]), dtype=np.float64)
            
            self.undistorter = FisheyeUndistorter(
                K=K, 
                D=D, 
                image_size=(self.img_w, self.img_h),
                balance=0.5  # 적당히 crop
            )
            
            # 보정 후 Intrinsic 사용
            self.K_new = self.undistorter.get_new_K()
        else:
            self.undistorter = None
            cam_cfg = config.get('camera_intrinsic', {})
            self.K_new = np.array([
                [cam_cfg.get('fx', 278.27), 0, cam_cfg.get('cx', 328.0)],
                [0, cam_cfg.get('fy', 278.27), cam_cfg.get('cy', 184.0)],
                [0, 0, 1]
            ], dtype=np.float64)
        
        # Image normalization
        self.img_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.img_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
        # Calibration 준비
        self.calibration = self._prepare_calibration()
        
        print(f"[Dataset] Loaded {len(self.infos)} samples")
        print(f"[Dataset] Undistort: {undistort}, Augment: {augment}")
    
    def _prepare_calibration(self) -> Dict[str, torch.Tensor]:
        """Calibration 텐서 준비 (보정된 K 사용)"""
        extrinsic = self.config.get('camera_extrinsic', {})
        
        # Intrinsic (4x4) - undistort 후의 K 사용
        K = np.eye(4, dtype=np.float32)
        K[:3, :3] = self.K_new.astype(np.float32)
        
        # Extrinsic (camera → lidar)
        t = extrinsic.get('translation', [-0.02, 0.4, 0.56])
        euler = extrinsic.get('rotation_euler_deg', [4.0, 100.0, -90.0])
        
        rot = R.from_euler('xyz', euler, degrees=True).as_matrix()
        
        camera2lidar = np.eye(4, dtype=np.float32)
        camera2lidar[:3, :3] = rot.astype(np.float32)
        camera2lidar[:3, 3] = np.array(t, dtype=np.float32)
        
        # (1, 4, 4) for single camera
        return {
            'camera_intrinsics': torch.from_numpy(K).unsqueeze(0),
            'camera2lidar': torch.from_numpy(camera2lidar).unsqueeze(0),
            'img_aug_matrix': torch.eye(4).unsqueeze(0),
            'lidar_aug_matrix': torch.eye(4),
        }
    
    def __len__(self):
        return len(self.infos)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        info = self.infos[idx]
        
        # 1. Image 로드
        img = cv2.imread(info['cam_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize if needed (undistort 전에)
        if img.shape[:2] != (self.img_h, self.img_w):
            img = cv2.resize(img, (self.img_w, self.img_h))
        
        # 2. Fisheye undistort
        if self.do_undistort and self.undistorter is not None:
            img = self.undistorter.undistort(img)
        
        # 3. PointCloud 로드
        pts_path = info['pts_path']
        if pts_path.endswith('.bin'):
            points = np.fromfile(pts_path, dtype=np.float32).reshape(-1, 4)
        else:
            points = np.load(pts_path)
        
        # 4. BEV Label 로드
        bev_label = np.load(info['seg_path'])
        
        # 5. Augmentation
        if self.augment:
            img, points, bev_label = self._augment(img, points, bev_label)
        
        # 6. To tensor
        img_tensor = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
        img_tensor = (img_tensor - self.img_mean) / self.img_std
        
        points_tensor = torch.from_numpy(points.copy()).float()
        label_tensor = torch.from_numpy(bev_label.copy()).long()
        
        return {
            'img': img_tensor,
            'points': points_tensor,
            'bev_label': label_tensor,
            'calibration': self.calibration,
            'token': info['token'],
        }
    
    def _augment(self, img, points, label):
        """데이터 증강"""
        # Random horizontal flip
        if np.random.random() > 0.5:
            img = np.fliplr(img).copy()
            points = points.copy()
            points[:, 1] = -points[:, 1]  # Y 반전
            label = np.fliplr(label).copy()
        
        # Random brightness/contrast
        if np.random.random() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)
            beta = np.random.uniform(-20, 20)
            img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)
        
        return img, points, label


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for variable-size point clouds"""
    
    imgs = torch.stack([b['img'] for b in batch])
    labels = torch.stack([b['bev_label'] for b in batch])
    tokens = [b['token'] for b in batch]
    
    # Points: list of tensors (variable size)
    points = [b['points'] for b in batch]
    
    # Calibration: expand to batch and clone (pin_memory 호환)
    batch_size = len(batch)
    calib = batch[0]['calibration']
    calibration = {
        'camera_intrinsics': calib['camera_intrinsics'].expand(batch_size, -1, -1, -1).clone(),
        'camera2lidar': calib['camera2lidar'].expand(batch_size, -1, -1, -1).clone(),
        'img_aug_matrix': calib['img_aug_matrix'].expand(batch_size, -1, -1, -1).clone(),
        'lidar_aug_matrix': calib['lidar_aug_matrix'].expand(batch_size, -1, -1).clone(),
    }
    
    return {
        'img': imgs,
        'points': points,
        'bev_label': labels,
        'calibration': calibration,
        'token': tokens,
    }


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":
    print("=" * 50)
    print(" Fisheye Undistortion Test")
    print("=" * 50)
    
    # Test undistorter
    K = np.array([
        [278.27, 0.0, 328.0],
        [0.0, 278.27, 184.0],
        [0.0, 0.0, 1.0]
    ])
    D = np.array([-0.333915, 0.214450, -0.011128, 0.001014])
    
    undistorter = FisheyeUndistorter(
        K=K, D=D, 
        image_size=(640, 368),
        balance=0.5
    )
    
    print(f"\nNew K (after undistort):")
    print(undistorter.get_new_K())
    
    # Dummy image test
    dummy_img = np.random.randint(0, 255, (368, 640, 3), dtype=np.uint8)
    undistorted = undistorter.undistort(dummy_img)
    print(f"\nInput shape: {dummy_img.shape}")
    print(f"Output shape: {undistorted.shape}")
    
    print("\n✅ Undistortion test passed!")