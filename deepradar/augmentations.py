import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import Resize, InterpolationMode

# import yaml

# with open("config.yaml", "r") as f:
#     config = yaml.load(f, Loader=yaml.FullLoader)

AZIMUTH_RESOLUTION = 128
ELEVATION_RESOLUTION = 64

resize_transform = Resize(
    size=[ELEVATION_RESOLUTION, AZIMUTH_RESOLUTION],
    interpolation=InterpolationMode.BILINEAR,
    antialias=True,
)


def translate_radar(radar_data):
    """
    Applies normalization to radar data after batching from dataloader.
    Called before passing data into the model.

    Args:
        radar_data: Batched radar tensor from dataloader
                   Shape: [B, 64, 8, 2, 256, 2] (batch, doppler, azimuth, elevation, range, channels)
                   - Channel 0: raw amplitude values
                   - Channel 1: phase normalized to [-1, 1] (divided by π)

    Returns:
        Processed radar tensor with same shape [B, 64, 8, 2, 256, 2]
        - Channel 0: sqrt(amplitude * 1e-3) for magnitude normalization
        - Channel 1: phase * π (converted back to radians [-π, π])
    """
    radar_mag = radar_data[..., 0]  # [B, 64, 8, 2, 256] - Extract raw amplitude
    radar_phase = radar_data[..., 1]  # [B, 64, 8, 2, 256] - Extract normalized phase

    # Normalize amplitude: scale then sqrt
    radar_mag_processed = torch.sqrt(radar_mag * 1e-6)

    # Convert phase back to radians: [-1, 1] -> [-π, π]
    radar_phase_processed = radar_phase * torch.pi

    # Stack channels back together: [B, 64, 8, 2, 256, 2]
    radar_data_translated = torch.stack(
        [radar_mag_processed, radar_phase_processed], dim=-1
    )
    return radar_data_translated


def resize_depth(depth_map, target_elevation=64, target_azimuth=128):
    """
    Resizes 2D depth map to match GRT output resolution.

    Args:
        depth_map: Batched depth tensor from dataloader
                  Shape: [B, 1, 128, 256] (batch, channels, height, width)
                  Values: normalized to [0, 1] range
        target_elevation: Target elevation resolution (default: 64)
        target_azimuth: Target azimuth resolution (default: 128)

    Returns:
        Resized depth map
        Shape: [B, target_elevation, target_azimuth]
        Values: normalized to [0, 1] range
    """
    # Resize from [B, 1, 128, 256] -> [B, 1, target_elevation, target_azimuth]
    # This matches the GRT output resolution (64 elevation × 128 azimuth)

    depth_map_resized = resize_transform(
        depth_map
    )  # [B, 1, target_elevation, target_azimuth]

    # Remove channel dimension: [B, 1, target_elevation, target_azimuth] -> [B, target_elevation, target_azimuth]
    depth_values = depth_map_resized.squeeze(1)

    return depth_values


def quantize_depth_to_occupancy(depth_values, num_range_bins=64):
    """
    Quantizes 2D depth values into 3D binary occupancy grid.

    Args:
        depth_values: Resized depth tensor
                     Shape: [B, elevation, azimuth]
                     Values: normalized to [0, 1] range
        num_range_bins: Number of range bins for quantization (default: 64)

    Returns:
        Binary 3D occupancy grid
        Shape: [B, elevation, azimuth, num_range_bins]
        Values: binary (0 or 1) indicating occupied bins
    """
    B, elevation, azimuth = depth_values.shape

    # Quantize normalized depth [0, 1] directly to range bins [0, num_range_bins-1]
    # Each bin represents 1/num_range_bins of the normalized depth range
    bin_indices = torch.floor(
        depth_values / (1.0 / num_range_bins)
    ).long()  # [B, elevation, azimuth]
    bin_indices = torch.clamp(
        bin_indices, 0, num_range_bins - 1
    )  # Handle edge case where depth_values = 1.0

    # Create binary 3D occupancy grid
    occupancy_grid = torch.zeros(
        B,
        elevation,
        azimuth,
        num_range_bins,
        dtype=torch.float32,
        device=depth_values.device,
    )  # [B, elevation, azimuth, num_range_bins]

    # Set occupied bins to 1
    # Use advanced indexing to mark the appropriate range bin for each (elevation, azimuth) cell
    batch_idx = torch.arange(B, device=depth_values.device)[:, None, None].expand(
        B, elevation, azimuth
    )
    elevation_idx = torch.arange(elevation, device=depth_values.device)[
        None, :, None
    ].expand(B, elevation, azimuth)
    azimuth_idx = torch.arange(azimuth, device=depth_values.device)[
        None, None, :
    ].expand(B, elevation, azimuth)

    occupancy_grid[batch_idx, elevation_idx, azimuth_idx, bin_indices] = 1.0

    return occupancy_grid  # [B, elevation, azimuth, num_range_bins]


def dequantize_depth(occupancy_grid):
    """
    Converts 3D binary occupancy grid back to 2D depth map.
    This is the inverse operation of quantize_depth_to_occupancy.

    Args:
        occupancy_grid: Binary 3D occupancy grid
                       Shape: [B, 64, 128, 64] (batch, elevation, azimuth, range)
                       Values: binary (0 or 1) or continuous (predicted probabilities)

    Returns:
        Reconstructed depth map
        Shape: [B, 1, 64, 128] (batch, channel, elevation, azimuth)
        Values: normalized to [0, 1] range
    """
    num_range_bins = occupancy_grid.shape[3]

    # Find the range bin with maximum value for each (elevation, azimuth) cell
    # For binary: finds the occupied bin
    # For continuous: finds the most likely bin
    bin_indices = torch.argmax(occupancy_grid, dim=3)  # [B, 64, 128]

    # Convert bin indices back to normalized depth values [0, 1]
    # Use bin center: (bin_idx + 0.5) / num_bins
    depth_values = (bin_indices.float() + 0.5) / num_range_bins  # [B, 64, 128]

    # Add channel dimension: [B, 64, 128] -> [B, 1, 64, 128]
    depth_map = depth_values.unsqueeze(1)  # [B, 1, 64, 128]

    return depth_map


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    print("=" * 80)
    print("Testing Depth <-> Occupancy Grid Conversion")
    print("=" * 80)

    # Generate random depth image
    B = 1
    H, W = 128, 256

    # Create synthetic depth map with some patterns
    # Add some structure (gradient patterns)
    x = torch.linspace(0, 1, W)[None, None, None, :]
    y = torch.linspace(0, 1, H)[None, None, :, None]
    depth_original = 0.3 + 0.4 * x + 0.3 * y  # Structured depth pattern

    print(f"\nOriginal depth map shape: {depth_original.shape}")
    print(
        f"Original depth range: [{depth_original.min():.4f}, {depth_original.max():.4f}]"
    )

    # Resize and convert to occupancy grid
    print("\n--- Resizing depth map ---")
    depth_resized = resize_depth(
        depth_original, target_elevation=64, target_azimuth=128
    )  # [B, 1, 64, 128]
    print(f"Resized depth shape: {depth_resized.shape}")

    print("\n--- Converting to occupancy grid ---")
    occupancy_grid = quantize_depth_to_occupancy(depth_resized, num_range_bins=64)
    print(f"Occupancy grid shape: {occupancy_grid.shape}")
    print(f"Occupancy grid sparsity: {(occupancy_grid == 0).float().mean():.2%} zeros")
    print(f"Number of occupied voxels: {(occupancy_grid > 0).sum().item()}")

    # Convert back to depth map
    print("\n--- Dequantizing occupancy grid back to depth ---")
    depth_reconstructed = dequantize_depth(occupancy_grid)
    print(f"Reconstructed depth map shape: {depth_reconstructed.shape}")
    print(
        f"Reconstructed depth range: [{depth_reconstructed.min():.4f}, {depth_reconstructed.max():.4f}]"
    )

    # Compute reconstruction error
    mse = torch.mean((depth_resized - depth_reconstructed) ** 2)
    mae = torch.mean(torch.abs(depth_resized - depth_reconstructed))
    print(f"\nReconstruction error (at [64, 128] resolution):")
    print(f"  MSE: {mse:.6f}")
    print(f"  MAE: {mae:.6f}")

    # Visualize
    print("\n--- Generating visualization ---")
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(20, 10))

    i = 0  # Show first sample

    # Top row: 2D visualizations
    # Resized depth [64, 128] - note: depth_resized is [B, 64, 128] without channel dim
    ax1 = plt.subplot(2, 3, 1)
    im = ax1.imshow(depth_resized[i].numpy(), cmap="viridis", vmin=0, vmax=1)
    ax1.set_title("Resized Depth [64x128]", fontsize=14, fontweight="bold")
    ax1.axis("off")
    plt.colorbar(im, ax=ax1, fraction=0.046)

    # Occupancy grid (sum over range dimension to visualize)
    ax2 = plt.subplot(2, 3, 2)
    occupancy_viz = occupancy_grid[i].sum(dim=2).numpy()  # [64, 128]
    im = ax2.imshow(occupancy_viz, cmap="hot", aspect="auto")
    ax2.set_title("Occupancy Grid (Range-summed)", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Azimuth")
    ax2.set_ylabel("Elevation")
    plt.colorbar(im, ax=ax2, fraction=0.046)

    # Reconstructed depth
    ax3 = plt.subplot(2, 3, 3)
    im = ax3.imshow(depth_reconstructed[i, 0].numpy(), cmap="viridis", vmin=0, vmax=1)
    ax3.set_title("Reconstructed Depth", fontsize=14, fontweight="bold")
    ax3.axis("off")
    plt.colorbar(im, ax=ax3, fraction=0.046)

    # Bottom row: 3D visualization of occupancy grid
    ax4 = plt.subplot(2, 3, (4, 6), projection="3d")

    # Get occupied voxel indices
    occupancy_np = occupancy_grid[
        i
    ].numpy()  # [64, 128, 64] (elevation, azimuth, range)
    occupied_indices = np.argwhere(
        occupancy_np > 0.5
    )  # Get (elevation, azimuth, range) tuples

    print(f"Plotting {len(occupied_indices)} occupied voxels in 3D...")

    if len(occupied_indices) > 0:
        elevation_coords = occupied_indices[:, 0]
        azimuth_coords = occupied_indices[:, 1]
        range_coords = occupied_indices[:, 2]

        # Create color based on depth (range) - closer is darker
        colors = plt.cm.viridis(range_coords / 64.0)

        # Plot as scatter (voxels)
        ax4.scatter(
            azimuth_coords,
            range_coords,
            elevation_coords,
            c=colors,
            marker="s",
            s=2,
            alpha=0.8,
        )

    ax4.set_xlabel("Azimuth", fontsize=12)
    ax4.set_ylabel("Range (depth)", fontsize=12)
    ax4.set_zlabel("Elevation", fontsize=12)
    ax4.set_title(
        "3D Occupancy Grid Visualization", fontsize=14, fontweight="bold", pad=20
    )

    # Set viewing angle for better perspective
    ax4.view_init(elev=20, azim=45)

    # Set axis limits
    ax4.set_xlim(0, 128)
    ax4.set_ylim(0, 64)
    ax4.set_zlim(0, 64)

    plt.tight_layout()
    plt.show()

    # Analyze quantization
    print("\n--- Quantization Analysis ---")
    unique_depths_original = len(torch.unique(depth_original))
    unique_depths_reconstructed = len(torch.unique(depth_reconstructed))
    print(f"Unique depth values (original): {unique_depths_original}")
    print(f"Unique depth values (reconstructed): {unique_depths_reconstructed}")
    print(f"Number of quantization bins: 64")

    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
