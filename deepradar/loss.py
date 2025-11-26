import torch
import torch.nn as nn
import torch.nn.functional as F


def focal_loss_with_logits(
    y_hat: torch.Tensor, y_true: torch.Tensor, gamma: float = 2.0, eps: float = 1e-4
) -> torch.Tensor:
    """
    Compute focal loss.

    Args:
        y_hat: predicted occupancy logits.
        y_true: actual occupancy (boolean or 0/1).
        gamma: focusing parameter.
        eps: epsilon for numerical stability.
    """
    # Ensure y_true is float for calculation
    y_true = y_true.to(y_hat.dtype)

    # d = 1 + exp(y_hat)
    log_d = torch.logaddexp(y_hat, torch.tensor([0.0], device=y_hat.device))
    d = torch.exp(y_hat) + 1.0

    # y_t = exp(y_hat)          if y_true = 1
    #       1                   otherwise
    log_y_t = torch.where(y_true > 0.5, y_hat, torch.tensor(0.0, device=y_hat.device))
    y_t = torch.exp(log_y_t)

    # p_t = sigmoid(y_hat)      if y_true = 1
    #       1 - sigmoid(y_hat)  otherwise
    p_t = y_t / d
    log_p_t = log_y_t - log_d

    # FL = - (1 - p_t)**gamma * log(p_t)
    focus = torch.clamp((1 - p_t) ** gamma, min=eps, max=1 - eps)
    fl = -focus * log_p_t

    return fl


def compute_occupancy_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    range_weighted: bool = True,
    positive_weight: float = 64.0,
    focal_loss_gamma: float = 0.0,
    reduce: bool = True,
) -> torch.Tensor:
    """
    Compute the occupancy loss (BCE or Focal Loss) with range and class weighting.

    Matches the official GRT implementation from deepradar.objectives.occupancy.

    The loss applies two types of weighting:
    1. Range weighting: ((r + 1) / nr)² to correct for polar cell size
    2. Class weighting: positive_weight for occupied, 1.0 for unoccupied

    The weighted loss is normalized by the total weight per sample:
    loss = sum(weight * BCE) / sum(weight)

    Args:
        y_hat: Predicted logits, shape (batch, elevation, azimuth, range).
        y_true: Ground truth occupancy, shape (batch, elevation, azimuth, range).
        range_weighted: Whether to apply range-based weighting (r²).
        positive_weight: Weight for the positive class (occupied). Default 64.0 per paper.
        focal_loss_gamma: Gamma for focal loss. If 0.0, use BCE.
        reduce: Whether to return the mean loss or per-sample loss.

    Returns:
        Scalar loss if reduce=True, else per-sample loss tensor of shape (batch,).
    """
    # Input validation
    if y_hat.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch: y_hat {y_hat.shape} vs y_true {y_true.shape}"
        )

    batch, ne, na, nr = y_true.shape

    # Range weighting: r² (polar cell size correction)
    # Bins are indexed 0 to nr-1, representing range cells
    if range_weighted:
        bins = torch.arange(nr, device=y_true.device)
        # Normalized range: r = (bin + 1) / nr, so r² = ((bin + 1) / nr)²
        # Shape: (1, 1, 1, nr)
        # Note: Using (bin + 1) instead of (bin + 0.5) to match official implementation
        range_weight = ((bins + 1) / nr)[None, None, None, :] ** 2
    else:
        range_weight = 1.0

    # Class weighting: apply positive_weight to occupied cells, 1.0 to unoccupied
    # When y_true = True (occupied): weight = positive_weight (e.g., 64.0)
    # When y_true = False (unoccupied): weight = 1.0
    # Convert positive_weight to tensor on the same device as y_true
    pos_weight_tensor = torch.tensor(
        positive_weight, device=y_true.device, dtype=y_true.dtype
    )
    class_weight = torch.where(
        y_true > 0.5,
        pos_weight_tensor,
        torch.tensor(1.0, device=y_true.device, dtype=y_true.dtype),
    )

    # Combine weights: total_weight = range_weight * class_weight
    weight = class_weight * range_weight

    # Sum weights per sample for normalization
    total_weight = torch.sum(weight, dim=(1, 2, 3))

    # Compute base loss (BCE)
    if focal_loss_gamma == 0.0:
        loss = F.binary_cross_entropy_with_logits(
            y_hat, y_true.to(y_hat.dtype), reduction="none"
        )
    else:
        loss = focal_loss_with_logits(y_hat, y_true, gamma=focal_loss_gamma)

    # Apply weights to loss and sum over spatial dimensions
    weighted_loss_sum = torch.sum(weight * loss, dim=(1, 2, 3))

    # Normalize by total weight per sample (matching official implementation)
    per_sample_loss = weighted_loss_sum / total_weight

    if reduce:
        # Return mean over batch
        return torch.mean(per_sample_loss)
    else:
        # Return per-sample loss
        return per_sample_loss


class OccupancyLoss(nn.Module):
    """
    PyTorch Module for Occupancy Loss.

    Matches the official GRT implementation from deepradar.objectives.occupancy.PolarOccupancy.

    Default settings match the paper and official code:
    - range_weighted=True: Apply ((r+1)/nr)² weighting for polar cell size
    - positive_weight=64.0: Occupied cells weighted 64x more than unoccupied
    - Normalized by total weight per sample
    """

    def __init__(
        self,
        range_weighted: bool = True,
        positive_weight: float = 64.0,
        focal_loss_gamma: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.range_weighted = range_weighted
        self.positive_weight = positive_weight
        self.focal_loss_gamma = focal_loss_gamma
        self.reduction = reduction

    def forward(self, y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        reduce = self.reduction == "mean"
        return compute_occupancy_loss(
            y_hat,
            y_true,
            range_weighted=self.range_weighted,
            positive_weight=self.positive_weight,
            focal_loss_gamma=self.focal_loss_gamma,
            reduce=reduce,
        )


if __name__ == "__main__":
    print("=" * 80)
    print("Testing Occupancy Loss")
    print("=" * 80)

    # Test configuration
    batch_size = 2
    ne, na, nr = 64, 128, 64  # elevation, azimuth, range

    # Create REALISTIC occupancy data using depth map quantization (like real lidar data)
    # Generate synthetic depth maps similar to augmentations.py test
    import sys
    import os

    sys.path.insert(0, os.path.dirname(__file__))
    from augmentations import translate_depth

    # Create depth maps with gradient patterns (simulating real scenes)
    H, W = 128, 256
    x = torch.linspace(0, 1, W)[None, None, None, :]
    y = torch.linspace(0, 1, H)[None, None, :, None]

    # Generate batch_size different depth patterns
    depth_maps = []
    for i in range(batch_size):
        # Vary the patterns for each sample
        depth = 0.2 + 0.5 * x + 0.3 * y * (1 + 0.2 * i)
        depth_maps.append(depth)
    depth_maps = torch.cat(depth_maps, dim=0)  # [batch_size, 1, 128, 256]

    # Convert to realistic sparse 3D occupancy grids
    y_true = translate_depth(depth_maps, num_range_bins=64)  # [batch_size, 64, 128, 64]

    # Create predictions: random logits that are slightly biased towards predicting empty
    # (since most voxels are empty, a naive model would predict empty)
    y_hat = torch.randn(batch_size, ne, na, nr) - 1.0  # Bias towards negative (empty)

    num_total = batch_size * ne * na * nr
    print(f"\nInput shapes:")
    print(f"  y_hat (predictions): {y_hat.shape}")
    print(f"  y_true (ground truth): {y_true.shape}")
    print(f"  Occupancy rate: {y_true.mean():.2%} (from realistic depth map)")
    print(f"  Number of occupied voxels: {int(y_true.sum())}/{num_total}")
    print(f"  (Generated from depth map quantization, like real lidar data)")

    # Test loss computation
    criterion = OccupancyLoss(range_weighted=True, positive_weight=64.0)

    print(
        f"\n--- Testing with paper settings (range_weighted=True, positive_weight=64.0) ---"
    )
    loss = criterion(y_hat, y_true)
    print(f"Loss value: {loss.item():.6f}")

    # Test without range weighting
    criterion_no_range = OccupancyLoss(range_weighted=False, positive_weight=64.0)
    loss_no_range = criterion_no_range(y_hat, y_true)
    print(f"\n--- Testing without range weighting ---")
    print(f"Loss value: {loss_no_range.item():.6f}")

    # Test with different positive weights - THIS IS WHERE WE SEE THE DIFFERENCE!
    print(f"\n--- Testing different positive weights (with SPARSE occupancy) ---")
    for pw in [1.0, 16.0, 64.0, 128.0]:
        criterion_pw = OccupancyLoss(range_weighted=True, positive_weight=pw)
        loss_pw = criterion_pw(y_hat, y_true)
        print(f"  positive_weight={pw:6.1f}: loss={loss_pw.item():.6f}")

    print(f"\n--- Why positive_weight matters ---")
    print(f"With 50% occupancy (unrealistic): weights cancel out")
    print(f"With ~1.56% occupancy (realistic): positive_weight={64.0} makes occupied")
    print(f"  voxels contribute ~50% to loss (64*0.0156 ≈ 1.0), balancing the classes!")

    # Verify the formula manually for a simple case
    print(f"\n--- Manual verification ---")
    # Create simple case: 1 sample, 1 elevation, 1 azimuth, 2 range bins
    y_hat_simple = torch.tensor([[[[0.0, 1.0]]]])  # shape (1, 1, 1, 2)
    y_true_simple = torch.tensor([[[[0.0, 1.0]]]])  # shape (1, 1, 1, 2)

    # Compute manually following official implementation:
    # Range weights: r²=((bin+1)/nr)²
    #   Bin 0: ((0+1)/2)² = 0.25
    #   Bin 1: ((1+1)/2)² = 1.0
    # Class weights:
    #   Bin 0: y_true=0 -> weight=1.0
    #   Bin 1: y_true=1 -> weight=64.0
    # Total weights: 0.25*1.0 + 1.0*64.0 = 64.25
    # BCE losses:
    #   Bin 0: BCE(0.0, 0.0) = 0.693147
    #   Bin 1: BCE(1.0, 1.0) = 0.313262
    # Weighted sum: 0.25*1.0*0.693 + 1.0*64.0*0.313 = 20.222
    # Normalized: 20.222 / 64.25 = 0.315

    criterion_simple = OccupancyLoss(range_weighted=True, positive_weight=64.0)
    loss_simple = criterion_simple(y_hat_simple, y_true_simple)
    print(f"Simple test loss: {loss_simple.item():.6f}")

    # Compute manually to verify
    bce_0 = F.binary_cross_entropy_with_logits(torch.tensor([0.0]), torch.tensor([0.0]))
    bce_1 = F.binary_cross_entropy_with_logits(torch.tensor([1.0]), torch.tensor([1.0]))
    r0_sq = ((0 + 1) / 2) ** 2  # Using (bin+1)/nr as in official code
    r1_sq = ((1 + 1) / 2) ** 2
    w0 = r0_sq * 1.0  # unoccupied
    w1 = r1_sq * 64.0  # occupied
    total_weight = w0 + w1
    weighted_sum = w0 * bce_0 + w1 * bce_1
    manual_loss = weighted_sum / total_weight
    print(f"Manual calculation: {manual_loss.item():.6f}")
    print(f"Match: {abs(loss_simple.item() - manual_loss.item()) < 1e-5}")

    print(f"\n{'=' * 80}")
    print("✓ Loss function test completed!")
    print(f"{'=' * 80}")
