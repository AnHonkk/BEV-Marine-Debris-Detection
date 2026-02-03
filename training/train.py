"""
BEVFusion Training Script

Marine Debris BEV Segmentation 학습

Features:
- 클래스 불균형 처리 (Focal + Dice Loss)
- Mixed Precision Training (AMP)
- Learning Rate Scheduler
- Checkpointing
- TensorBoard Logging
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np

# TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

# Local imports
from dataset import BEVFusionDataset, collate_fn
from losses import CombinedLoss, build_loss


# ==========================================
# Metrics
# ==========================================

class SegmentationMetrics:
    """Segmentation 평가 메트릭"""
    
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.reset()
    
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Args:
            pred: (B, H, W) predictions
            target: (B, H, W) labels
        """
        pred = pred.cpu().numpy().flatten()
        target = target.cpu().numpy().flatten()
        
        for t, p in zip(target, pred):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                self.confusion_matrix[t, p] += 1
    
    def compute(self) -> dict:
        """메트릭 계산"""
        cm = self.confusion_matrix
        
        # Per-class metrics
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        
        iou = intersection / (union + 1e-6)
        precision = intersection / (cm.sum(axis=0) + 1e-6)
        recall = intersection / (cm.sum(axis=1) + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        # Overall
        accuracy = intersection.sum() / (cm.sum() + 1e-6)
        miou = iou.mean()
        
        return {
            'accuracy': accuracy,
            'miou': miou,
            'iou_background': iou[0],
            'iou_land': iou[1],
            'iou_debris': iou[2],
            'precision_debris': precision[2],
            'recall_debris': recall[2],
            'f1_debris': f1[2],
        }


# ==========================================
# Trainer
# ==========================================

class Trainer:
    """BEVFusion Trainer"""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config: dict,
                 output_dir: str,
                 device: str = 'cuda'):
        
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = device
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training config
        train_cfg = config.get('train_config', {})
        self.num_epochs = train_cfg.get('num_epochs', 100)
        self.lr = train_cfg.get('learning_rate', 1e-4)
        self.weight_decay = train_cfg.get('weight_decay', 0.01)
        
        # Loss (클래스 불균형 처리)
        self.criterion = CombinedLoss(
            num_classes=config['num_classes'],
            class_weights=[0.1, 5.0, 10.0],  # background 낮게, debris 높게
            focal_gamma=2.0,
            focal_weight=1.0,
            dice_weight=1.0
        )
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs,
            eta_min=1e-6
        )
        
        # AMP
        self.scaler = GradScaler()
        self.use_amp = train_cfg.get('use_amp', True)
        
        # Metrics
        self.metrics = SegmentationMetrics(config['num_classes'])
        
        # TensorBoard
        if HAS_TENSORBOARD:
            self.writer = SummaryWriter(self.output_dir / 'tensorboard')
        else:
            self.writer = None
        
        # Best model tracking
        self.best_miou = 0.0
        self.best_debris_recall = 0.0
        self.epoch = 0
        
        print(f"[Trainer] Output: {self.output_dir}")
        print(f"[Trainer] Epochs: {self.num_epochs}, LR: {self.lr}")
        print(f"[Trainer] AMP: {self.use_amp}")
    
    def train_epoch(self) -> dict:
        """한 에폭 학습"""
        self.model.train()
        
        total_loss = 0
        total_focal = 0
        total_dice = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Data to device
            img = batch['img'].to(self.device)
            points = [p.to(self.device) for p in batch['points']]
            labels = batch['bev_label'].to(self.device)
            
            calib = {k: v.to(self.device) for k, v in batch['calibration'].items()}
            
            # Forward
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(img, points, **calib)
                    loss_dict = self.criterion(outputs['seg_logits'], labels)
                    loss = loss_dict['total']
                
                # Backward with AMP
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(img, points, **calib)
                loss_dict = self.criterion(outputs['seg_logits'], labels)
                loss = loss_dict['total']
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                self.optimizer.step()
            
            total_loss += loss.item()
            total_focal += loss_dict['focal'].item()
            total_dice += loss_dict['dice'].item()
            num_batches += 1
            
            # Progress
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}, "
                      f"Loss: {loss.item():.4f}")
        
        self.scheduler.step()
        
        return {
            'loss': total_loss / num_batches,
            'focal_loss': total_focal / num_batches,
            'dice_loss': total_dice / num_batches,
            'lr': self.scheduler.get_last_lr()[0],
        }
    
    @torch.no_grad()
    def validate(self) -> dict:
        """검증"""
        self.model.eval()
        self.metrics.reset()
        
        total_loss = 0
        num_batches = 0
        
        for batch in self.val_loader:
            img = batch['img'].to(self.device)
            points = [p.to(self.device) for p in batch['points']]
            labels = batch['bev_label'].to(self.device)
            calib = {k: v.to(self.device) for k, v in batch['calibration'].items()}
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(img, points, **calib)
                    loss_dict = self.criterion(outputs['seg_logits'], labels)
            else:
                outputs = self.model(img, points, **calib)
                loss_dict = self.criterion(outputs['seg_logits'], labels)
            
            total_loss += loss_dict['total'].item()
            num_batches += 1
            
            # Update metrics
            self.metrics.update(outputs['seg_pred'], labels)
        
        # Compute metrics
        metrics = self.metrics.compute()
        metrics['loss'] = total_loss / num_batches
        
        return metrics
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """체크포인트 저장"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_miou': self.best_miou,
            'best_debris_recall': self.best_debris_recall,
            'config': self.config,
        }
        
        torch.save(checkpoint, self.output_dir / filename)
        
        if is_best:
            torch.save(checkpoint, self.output_dir / 'best_model.pth')
    
    def load_checkpoint(self, path: str):
        """체크포인트 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_miou = checkpoint.get('best_miou', 0.0)
        self.best_debris_recall = checkpoint.get('best_debris_recall', 0.0)
        
        print(f"[Trainer] Loaded checkpoint from epoch {self.epoch}")
    
    def train(self):
        """전체 학습"""
        print("\n" + "=" * 60)
        print(" Training Start")
        print("=" * 60)
        
        for epoch in range(self.epoch, self.num_epochs):
            self.epoch = epoch + 1
            print(f"\nEpoch {self.epoch}/{self.num_epochs}")
            print("-" * 40)
            
            # Train
            train_start = time.time()
            train_metrics = self.train_epoch()
            train_time = time.time() - train_start
            
            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Focal: {train_metrics['focal_loss']:.4f}, "
                  f"Dice: {train_metrics['dice_loss']:.4f}, "
                  f"Time: {train_time:.1f}s")
            
            # Validate
            val_metrics = self.validate()
            
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"mIoU: {val_metrics['miou']:.4f}")
            print(f"        IoU - BG: {val_metrics['iou_background']:.4f}, "
                  f"Land: {val_metrics['iou_land']:.4f}, "
                  f"Debris: {val_metrics['iou_debris']:.4f}")
            print(f"        Debris - Precision: {val_metrics['precision_debris']:.4f}, "
                  f"Recall: {val_metrics['recall_debris']:.4f}, "
                  f"F1: {val_metrics['f1_debris']:.4f}")
            
            # TensorBoard
            if self.writer:
                self.writer.add_scalar('Train/Loss', train_metrics['loss'], self.epoch)
                self.writer.add_scalar('Train/Focal', train_metrics['focal_loss'], self.epoch)
                self.writer.add_scalar('Train/Dice', train_metrics['dice_loss'], self.epoch)
                self.writer.add_scalar('Train/LR', train_metrics['lr'], self.epoch)
                
                self.writer.add_scalar('Val/Loss', val_metrics['loss'], self.epoch)
                self.writer.add_scalar('Val/mIoU', val_metrics['miou'], self.epoch)
                self.writer.add_scalar('Val/IoU_Debris', val_metrics['iou_debris'], self.epoch)
                self.writer.add_scalar('Val/Recall_Debris', val_metrics['recall_debris'], self.epoch)
            
            # Save checkpoint
            is_best = val_metrics['recall_debris'] > self.best_debris_recall
            if is_best:
                self.best_debris_recall = val_metrics['recall_debris']
                self.best_miou = val_metrics['miou']
            
            self.save_checkpoint(f'epoch_{self.epoch:03d}.pth', is_best)
            
            # 오래된 체크포인트 삭제 (최근 5개만 유지)
            self._cleanup_checkpoints()
        
        print("\n" + "=" * 60)
        print(" Training Complete!")
        print("=" * 60)
        print(f"Best mIoU: {self.best_miou:.4f}")
        print(f"Best Debris Recall: {self.best_debris_recall:.4f}")
        
        if self.writer:
            self.writer.close()
    
    def _cleanup_checkpoints(self, keep: int = 5):
        """오래된 체크포인트 삭제"""
        checkpoints = sorted(self.output_dir.glob('epoch_*.pth'))
        for ckpt in checkpoints[:-keep]:
            ckpt.unlink()


# ==========================================
# Config
# ==========================================

def get_config(data_dir: str) -> dict:
    """설정 로드"""
    # Load dataset info
    info_path = Path(data_dir) / 'dataset_info.json'
    if info_path.exists():
        with open(info_path, 'r') as f:
            dataset_info = json.load(f)
    else:
        raise FileNotFoundError(f"dataset_info.json not found in {data_dir}")
    
    bev_cfg = dataset_info['bev_config']
    
    return {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        
        # BEV
        'point_cloud_range': dataset_info['point_cloud_range'],
        'voxel_size': dataset_info['voxel_size'],
        'bev_size': [bev_cfg['bev_h'], bev_cfg['bev_w']],
        
        # Classes
        'num_classes': dataset_info['num_classes'],
        
        # Camera
        'camera_config': {
            'image_size': [368, 640],
            'depth_range': [0.5, 20.0, 0.5],
        },
        
        # LiDAR
        'lidar_config': {
            'input_channels': 4,
            'max_num_points': 10,
            'max_voxels': 160000,
        },
        
        # Model
        'model_config': {
            'camera_encoder': {
                'backbone': 'convnext_tiny',
                'pretrained': True,
                'fpn_out_channels': 256,
                'vtransform_out_channels': 64,
            },
            'lidar_encoder': {
                'output_channels': 64,
            },
            'fuser': {
                'in_channels': [64, 64],
                'out_channels': 128,
            },
        },
        
        # Calibration (Fisheye camera)
        'camera_intrinsic': {
            'fx': 278.27, 'fy': 278.27,
            'cx': 328.0, 'cy': 184.0,
            # Fisheye distortion coefficients (k1, k2, p1, p2, k3)
            'D': [-0.333915, 0.214450, -0.011128, 0.001014, 0.0],
        },
        'camera_extrinsic': {
            'translation': [-0.02, 0.4, 0.56],
            'rotation_euler_deg': [4.0, 100.0, -90.0],
        },
        
        # Training
        'train_config': {
            'batch_size': 2,  # GPU 메모리에 맞게 조절
            'num_workers': 4,
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'num_epochs': 100,
            'use_amp': True,
        },
    }


# ==========================================
# Main
# ==========================================

def main():
    parser = argparse.ArgumentParser(description='BEVFusion Training')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Dataset directory')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    
    args = parser.parse_args()
    
    # Config
    config = get_config(args.data_dir)
    config['train_config']['batch_size'] = args.batch_size
    config['train_config']['num_epochs'] = args.epochs
    config['train_config']['learning_rate'] = args.lr
    
    device = config['device']
    print(f"Device: {device}")
    
    # Dataset
    print("\nLoading dataset...")
    train_dataset = BEVFusionDataset(
        data_dir=args.data_dir,
        pkl_file=str(Path(args.data_dir) / 'train_infos.pkl'),
        config=config,
        augment=True
    )
    
    val_dataset = BEVFusionDataset(
        data_dir=args.data_dir,
        pkl_file=str(Path(args.data_dir) / 'val_infos.pkl'),
        config=config,
        augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['train_config']['batch_size'],
        shuffle=True,
        num_workers=config['train_config']['num_workers'],
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['train_config']['batch_size'],
        shuffle=False,
        num_workers=config['train_config']['num_workers'],
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Model
    print("\nCreating model...")
    from models.bevfusion import BEVFusion
    model = BEVFusion(config)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        output_dir=args.output_dir,
        device=device
    )
    
    # Resume
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()