"""
Loss Functions for BEV Segmentation

클래스 불균형 처리:
- Weighted Cross Entropy
- Focal Loss
- Dice Loss
- Combined Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification
    
    FL(p) = -α(1-p)^γ * log(p)
    
    - 쉬운 샘플(background)은 가중치 감소
    - 어려운 샘플(debris)에 집중
    """
    
    def __init__(self, 
                 alpha: Optional[torch.Tensor] = None,
                 gamma: float = 2.0,
                 reduction: str = 'mean'):
        """
        Args:
            alpha: 클래스별 가중치 (num_classes,)
            gamma: focusing parameter (높을수록 어려운 샘플에 집중)
            reduction: 'mean', 'sum', 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (B, C, H, W) logits
            targets: (B, H, W) labels
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            alpha_t = alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation
    
    클래스 불균형에 강함 (IoU 기반)
    """
    
    def __init__(self, 
                 smooth: float = 1.0,
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.smooth = smooth
        self.class_weights = class_weights
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (B, C, H, W) logits
            targets: (B, H, W) labels
        """
        num_classes = inputs.shape[1]
        
        # Softmax
        probs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets
        targets_onehot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        # Flatten
        probs = probs.reshape(-1, num_classes)
        targets_onehot = targets_onehot.reshape(-1, num_classes)
        
        # Dice per class
        intersection = (probs * targets_onehot).sum(dim=0)
        union = probs.sum(dim=0) + targets_onehot.sum(dim=0)
        
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        
        # Weighted average
        if self.class_weights is not None:
            weights = self.class_weights.to(inputs.device)
            dice_loss = 1 - (dice * weights).sum() / weights.sum()
        else:
            dice_loss = 1 - dice.mean()
        
        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined Loss: Focal + Dice
    
    - Focal Loss: 어려운 샘플에 집중
    - Dice Loss: 클래스 불균형 처리
    """
    
    def __init__(self,
                 num_classes: int = 3,
                 class_weights: Optional[list] = None,
                 focal_gamma: float = 2.0,
                 focal_weight: float = 1.0,
                 dice_weight: float = 1.0):
        """
        Args:
            num_classes: 클래스 수
            class_weights: 클래스별 가중치 [bg, land, debris]
            focal_gamma: Focal Loss gamma
            focal_weight: Focal Loss 가중치
            dice_weight: Dice Loss 가중치
        """
        super().__init__()
        
        # 기본 클래스 가중치 (background 낮게, debris 높게)
        if class_weights is None:
            class_weights = [0.1, 5.0, 10.0]  # bg, land, debris
        
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        
        self.focal_loss = FocalLoss(
            alpha=self.class_weights,
            gamma=focal_gamma
        )
        
        self.dice_loss = DiceLoss(
            class_weights=self.class_weights
        )
        
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            inputs: (B, C, H, W) logits
            targets: (B, H, W) labels
        
        Returns:
            dict with 'total', 'focal', 'dice'
        """
        focal = self.focal_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        
        total = self.focal_weight * focal + self.dice_weight * dice
        
        return {
            'total': total,
            'focal': focal,
            'dice': dice,
        }


class OHEMCrossEntropyLoss(nn.Module):
    """
    Online Hard Example Mining Cross Entropy Loss
    
    가장 어려운 샘플 top-k%만 학습
    """
    
    def __init__(self,
                 thresh: float = 0.7,
                 min_kept: int = 100000,
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.thresh = thresh
        self.min_kept = min_kept
        self.class_weights = class_weights
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (B, C, H, W)
            targets: (B, H, W)
        """
        # Pixel-wise cross entropy
        ce_loss = F.cross_entropy(
            inputs, targets, 
            weight=self.class_weights.to(inputs.device) if self.class_weights is not None else None,
            reduction='none'
        )
        
        # Flatten
        ce_loss = ce_loss.view(-1)
        
        # Sort by loss (descending)
        sorted_loss, _ = torch.sort(ce_loss, descending=True)
        
        # Find threshold
        if sorted_loss[self.min_kept] > self.thresh:
            threshold = sorted_loss[self.min_kept]
        else:
            threshold = self.thresh
        
        # Keep hard examples
        hard_mask = ce_loss > threshold
        
        if hard_mask.sum() < self.min_kept:
            return ce_loss.mean()
        
        return ce_loss[hard_mask].mean()


# ==========================================
# Factory
# ==========================================

def build_loss(loss_type: str = 'combined', **kwargs):
    """
    Loss 함수 팩토리
    
    Args:
        loss_type: 'ce', 'focal', 'dice', 'combined', 'ohem'
        **kwargs: loss arguments
    """
    if loss_type == 'ce':
        weights = kwargs.get('class_weights', [0.1, 5.0, 10.0])
        return nn.CrossEntropyLoss(weight=torch.tensor(weights))
    
    elif loss_type == 'focal':
        weights = kwargs.get('class_weights', [0.1, 5.0, 10.0])
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha=torch.tensor(weights), gamma=gamma)
    
    elif loss_type == 'dice':
        weights = kwargs.get('class_weights', [0.1, 5.0, 10.0])
        return DiceLoss(class_weights=torch.tensor(weights))
    
    elif loss_type == 'combined':
        return CombinedLoss(**kwargs)
    
    elif loss_type == 'ohem':
        weights = kwargs.get('class_weights', [0.1, 5.0, 10.0])
        return OHEMCrossEntropyLoss(class_weights=torch.tensor(weights))
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":
    print("=" * 50)
    print(" Loss Functions Test")
    print("=" * 50)
    
    batch_size = 2
    num_classes = 3
    h, w = 400, 400
    
    # Dummy data
    logits = torch.randn(batch_size, num_classes, h, w)
    targets = torch.randint(0, num_classes, (batch_size, h, w))
    
    # Make targets imbalanced (like real data)
    targets[:] = 0  # mostly background
    targets[:, 100:150, 100:150] = 1  # some land
    targets[:, 200:210, 200:210] = 2  # small debris
    
    print(f"\nInput shapes:")
    print(f"  Logits: {logits.shape}")
    print(f"  Targets: {targets.shape}")
    
    # Test each loss
    losses = ['ce', 'focal', 'dice', 'combined', 'ohem']
    
    for loss_type in losses:
        loss_fn = build_loss(loss_type)
        
        result = loss_fn(logits, targets)
        
        if isinstance(result, dict):
            print(f"\n{loss_type}: total={result['total']:.4f}, focal={result['focal']:.4f}, dice={result['dice']:.4f}")
        else:
            print(f"\n{loss_type}: {result:.4f}")
    
    print("\n✅ All loss functions work!")
