import os
import json
import numpy as np
import lzma
from scipy.ndimage import distance_transform_edt, gaussian_filter


def load_lzma_frame(data_path: str, index_path: str, frame_index: int, dtype, shape):
    """Helper function to load LZMA compressed frame data."""
    # Read byte offsets
    offsets = np.fromfile(index_path, dtype=np.int64)

    # Get start and end positions for this frame
    start_offset = offsets[frame_index]
    if frame_index + 1 < len(offsets):
        end_offset = offsets[frame_index + 1]
    else:
        # Last frame, read to end of file
        end_offset = os.path.getsize(data_path)

    # Read and decompress the frame data
    with open(data_path, "rb") as f:
        f.seek(start_offset)
        compressed_data = f.read(end_offset - start_offset)
        decompressed_data = lzma.decompress(compressed_data)

    # Convert to numpy array
    data = np.frombuffer(decompressed_data, dtype=dtype)
    if shape is not None:
        data = data.reshape(shape)

    return data


def process_lidar_range_data(subfolder_path: str, frame_index: int):
    """Load lidar range data for a specific frame."""
    # Load metadata to understand data format
    meta_path = os.path.join(subfolder_path, "lidar", "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # Load range data (rng)
    rng_data_path = os.path.join(subfolder_path, "lidar", "rng")
    rng_index_path = os.path.join(subfolder_path, "lidar", "rng_i")
    rng_shape = meta["rng"]["shape"]  # [128, 2048]
    rng_dtype = np.uint16 if meta["rng"]["type"] == "u2" else np.uint8

    return load_lzma_frame(
        rng_data_path, rng_index_path, frame_index, rng_dtype, rng_shape
    )


def range_to_pointcloud(range_data, lidar_config, apply_sensor_transform=True):
    """
    Convert range measurements to XYZ point cloud.

    Parameters:
    -----------
    range_data : numpy.ndarray
        Range measurements in millimeters, shape (128, 2048)
    lidar_config : dict
        LiDAR configuration from JSON
    apply_sensor_transform : bool
        If True, transform to sensor frame (X forward), else lidar frame (X backward)

    Returns:
    --------
    points : numpy.ndarray
        Point cloud in XYZ coordinates (mm), shape (N, 3) for valid points only
    ranges : numpy.ndarray
        Range values for valid points
    """
    # Extract beam angles
    beam_altitude_angles = np.array(
        lidar_config["beam_intrinsics"]["beam_altitude_angles"]
    )
    beam_azimuth_angles = np.array(
        lidar_config["beam_intrinsics"]["beam_azimuth_angles"]
    )

    n_beams, n_cols = range_data.shape

    # Convert angles to numpy arrays and radians
    altitude_angles = np.deg2rad(beam_altitude_angles)  # shape (128,)
    azimuth_offsets = np.deg2rad(beam_azimuth_angles)  # shape (128,)

    # Create azimuth angle for each column (0 to 360 degrees)
    col_azimuth = np.linspace(0, 2 * np.pi, n_cols, endpoint=False)  # shape (2048,)

    # Create meshgrid
    altitude_grid = np.tile(altitude_angles[:, np.newaxis], (1, n_cols))  # (128, 2048)
    azimuth_grid = (
        col_azimuth[np.newaxis, :] + azimuth_offsets[:, np.newaxis]
    )  # (128, 2048)

    # Filter valid points (range > 0)
    valid_mask = range_data > 0
    valid_range = range_data[valid_mask]
    valid_altitude = altitude_grid[valid_mask]
    valid_azimuth = azimuth_grid[valid_mask]

    # Convert spherical to Cartesian coordinates in LIDAR frame
    # In lidar frame: x points backward, y points left, z points up
    x = valid_range * np.cos(valid_altitude) * np.cos(valid_azimuth)
    y = valid_range * np.cos(valid_altitude) * np.sin(valid_azimuth)
    z = valid_range * np.sin(valid_altitude)

    points = np.column_stack([x, y, z])

    # Apply sensor transform: lidar frame -> sensor frame (X forward, Y left, Z up)
    if apply_sensor_transform:
        # Transform matrix from lidar_to_sensor_transform: rotates 180Â° around Z
        # New_X = -Old_X (backward becomes forward)
        # New_Y = -Old_Y
        # New_Z = Old_Z
        points[:, 0] = -points[:, 0]  # Flip X
        points[:, 1] = -points[:, 1]  # Flip Y

    return points, valid_range


def compute_optimal_resolution(lidar_config, h_fov=90.0, v_fov=90.0):
    """
    Compute optimal depth image resolution based on LiDAR specifications.

    Parameters:
    -----------
    lidar_config : dict
        LiDAR configuration from JSON
    h_fov : float
        Horizontal field of view in degrees
    v_fov : float
        Vertical field of view in degrees

    Returns:
    --------
    width : int
        Recommended width
    height : int
        Recommended height
    h_resolution : float
        Horizontal angular resolution in degrees
    v_resolution : float
        Vertical angular resolution in degrees
    """
    # Get LiDAR specs
    n_beams = len(lidar_config["beam_intrinsics"]["beam_altitude_angles"])  # 128
    n_cols = lidar_config["lidar_data_format"]["columns_per_frame"]  # 2048

    # Horizontal resolution: 360 degrees / 2048 columns = 0.1758 deg/column
    h_resolution = 360.0 / n_cols

    # Vertical resolution: FOV / number of beams
    beam_angles = np.array(lidar_config["beam_intrinsics"]["beam_altitude_angles"])
    v_fov_sensor = beam_angles.max() - beam_angles.min()  # ~91 degrees
    v_resolution = v_fov_sensor / n_beams  # ~0.711 deg/beam

    # Calculate optimal image dimensions
    # Width: number of columns needed to cover h_fov at native resolution
    width = int(np.ceil(h_fov / h_resolution))

    # Height: number of rows needed to cover v_fov at native resolution
    height = int(np.ceil(v_fov / v_resolution))

    return width, height, h_resolution, v_resolution


def process_lidar_depth_image(
    subfolder_path: str,
    frame_index: int,
    width: int = 256,
    height: int = 128,
    h_fov: float = 180.0,  # Horizontal field of view in degrees
    v_fov: float = 90.0,  # Vertical field of view in degrees
    max_range: float = 30000.0,
    return_pointcloud: bool = False,
    smoothing_method: str = "auto",  # "auto", "inpaint", "gaussian", "vignetting_correction", "adaptive", "none"
    smoothing_kernel_size: int = 3,
):
    """
    Convert lidar range data to front-view depth image for a specific frame.

    Parameters:
    -----------
    subfolder_path : str
        Path to the data subfolder
    frame_index : int
        Frame index to process
    width : int
        Width of output depth image
    height : int
        Height of output depth image
    h_fov : float
        Horizontal field of view in degrees (centered on front)
    v_fov : float
        Vertical field of view in degrees (centered on horizon)
    max_range : float
        Maximum range in millimeters
    return_pointcloud : bool
        If True, also return the point cloud
    smoothing_method : str
        Smoothing method: "auto" (chooses based on data density),
        "inpaint" (fills gaps only), "gaussian" (smooths all pixels),
        "vignetting_correction" (addresses LiDAR vignetting effects),
        "adaptive" (adjusts kernel size based on local data density), "none"
    smoothing_kernel_size : int
        Kernel size for Gaussian smoothing (larger = more smoothing)

    Returns:
    --------
    depth_image : numpy.ndarray
        Depth image with shape (height, width)
    points : numpy.ndarray (optional)
        Point cloud if return_pointcloud=True
    """
    # Load lidar intrinsics
    lidar_json_path = os.path.join(subfolder_path, "lidar", "lidar.json")
    with open(lidar_json_path, "r") as f:
        lidar_config = json.load(f)

    # Load range data
    range_data = process_lidar_range_data(subfolder_path, frame_index)

    # Convert to 3D point cloud in sensor frame (X forward)
    points, ranges = range_to_pointcloud(
        range_data, lidar_config, apply_sensor_transform=True
    )

    if len(points) == 0:
        result = np.zeros((height, width), dtype=np.float32)
        return (result, points) if return_pointcloud else result

    # Filter to front hemisphere (X > 0)
    front_mask = points[:, 0] > 0
    front_points = points[front_mask]
    front_ranges = ranges[front_mask]

    if len(front_points) == 0:
        result = np.zeros((height, width), dtype=np.float32)
        return (result, points) if return_pointcloud else result

    # Calculate spherical coordinates for projection
    x, y, z = front_points[:, 0], front_points[:, 1], front_points[:, 2]

    # Azimuth: angle in XY plane from X-axis
    # For front view: -90Â° to +90Â° (left to right)
    azimuth = np.arctan2(y, x)  # Returns [-pi, pi]

    # Elevation: angle from XY plane
    r_xy = np.sqrt(x**2 + y**2)
    elevation = np.arctan2(z, r_xy)  # Returns [-pi/2, pi/2]

    # Convert FOV to radians
    h_fov_rad = np.deg2rad(h_fov)
    v_fov_rad = np.deg2rad(v_fov)

    # Filter points within FOV
    h_min = -h_fov_rad / 2
    h_max = h_fov_rad / 2
    v_min = -v_fov_rad / 2
    v_max = v_fov_rad / 2

    fov_mask = (
        (azimuth >= h_min)
        & (azimuth <= h_max)
        & (elevation >= v_min)
        & (elevation <= v_max)
    )

    # Apply FOV filter
    azimuth = azimuth[fov_mask]
    elevation = elevation[fov_mask]
    depth_values = x[
        fov_mask
    ]  # Use X coordinate as depth (distance along viewing direction)

    if len(azimuth) == 0:
        result = np.zeros((height, width), dtype=np.float32)
        return (result, points) if return_pointcloud else result

    # Map to pixel coordinates
    # Azimuth: h_min to h_max -> 0 to width
    # Elevation: v_max to v_min -> 0 to height (top to bottom)
    u = ((azimuth - h_min) / h_fov_rad * width).astype(int)
    v = ((v_max - elevation) / v_fov_rad * height).astype(int)

    # Clip to valid range
    u = np.clip(u, 0, width - 1)
    v = np.clip(v, 0, height - 1)

    # Create depth image - initialize with infinity
    depth_image = np.full((height, width), np.inf, dtype=np.float32)

    # Assign depths (keep minimum/closest per pixel)
    for i in range(len(depth_values)):
        if depth_values[i] < depth_image[v[i], u[i]]:
            depth_image[v[i], u[i]] = depth_values[i]

    # Replace inf with 0 and clip to max_range
    depth_image[depth_image == np.inf] = 0
    depth_image = np.clip(depth_image, 0, max_range)

    # Apply smoothing based on method
    if smoothing_method == "auto":
        # Auto-select: Choose method based on data characteristics
        missing_pixels = np.sum(depth_image == 0)
        total_pixels = depth_image.size
        missing_ratio = missing_pixels / total_pixels

        if missing_ratio > 0.3:
            # Very sparse data - use vignetting correction for LiDAR-specific issues
            depth_image = smooth_depth_image(
                depth_image,
                method="vignetting_correction",
                kernel_size=smoothing_kernel_size,
            )
        elif missing_ratio > 0.1:
            # Moderately sparse data - use adaptive smoothing
            depth_image = smooth_depth_image(
                depth_image, method="adaptive", kernel_size=smoothing_kernel_size
            )
        elif missing_pixels > 0:
            # Has some missing pixels - use inpaint to fill gaps
            depth_image = smooth_depth_image(
                depth_image, method="inpaint", max_distance=None
            )
        else:
            # Dense data - use Gaussian smoothing to smooth depth values
            depth_image = smooth_depth_image(
                depth_image, method="gaussian", kernel_size=smoothing_kernel_size
            )
    elif smoothing_method == "inpaint":
        depth_image = smooth_depth_image(
            depth_image, method="inpaint", max_distance=None
        )
    elif smoothing_method == "gaussian":
        depth_image = smooth_depth_image(
            depth_image, method="gaussian", kernel_size=smoothing_kernel_size
        )
    elif smoothing_method == "vignetting_correction":
        depth_image = smooth_depth_image(
            depth_image,
            method="vignetting_correction",
            kernel_size=smoothing_kernel_size,
        )
    elif smoothing_method == "adaptive":
        depth_image = smooth_depth_image(
            depth_image, method="adaptive", kernel_size=smoothing_kernel_size
        )
    elif smoothing_method == "none":
        pass  # No smoothing
    else:
        raise ValueError(f"Unknown smoothing method: {smoothing_method}")

    if return_pointcloud:
        return depth_image, points
    return depth_image


def smooth_depth_image(depth_image, method="inpaint", max_distance=None, kernel_size=5):
    """Fill missing pixels in depth image using spatial smoothing."""
    # Get valid (non-zero) points
    valid_mask = depth_image > 0

    if method == "inpaint":
        # Use distance transform for nearest neighbor inpainting
        result = depth_image.copy()

        # Find invalid regions
        invalid_mask = ~valid_mask

        if not np.any(invalid_mask):
            return depth_image

        # Compute distance from valid pixels and get indices of nearest valid pixels
        distance, indices = distance_transform_edt(invalid_mask, return_indices=True)

        # Only fill pixels within max_distance (or all if max_distance is None)
        if max_distance is None:
            fill_mask = invalid_mask
        else:
            fill_mask = invalid_mask & (distance <= max_distance)

        # Get nearest valid pixel values
        result[fill_mask] = depth_image[indices[0][fill_mask], indices[1][fill_mask]]

        return result

    elif method == "gaussian":
        # Gaussian-weighted averaging of nearby valid pixels
        result = depth_image.copy()

        # Create a weight map (1 for valid, 0 for invalid)
        weights = valid_mask.astype(float)

        # Apply gaussian filter to both depth and weights
        smoothed_depth = gaussian_filter(result, sigma=kernel_size / 3)
        smoothed_weights = gaussian_filter(weights, sigma=kernel_size / 3)

        # Normalize by weights to get weighted average
        # Avoid division by zero
        result = np.where(
            smoothed_weights > 0.01, smoothed_depth / smoothed_weights, depth_image
        )

        # Only fill originally empty pixels
        result = np.where(valid_mask, depth_image, result)

        return result

    elif method == "vignetting_correction":
        # Specialized method to address LiDAR vignetting effects
        return smooth_depth_image_vignetting_correction(
            depth_image, kernel_size=kernel_size
        )

    elif method == "adaptive":
        # Adaptive smoothing that adjusts based on local data density
        return smooth_depth_image_adaptive(depth_image, kernel_size=kernel_size)

    else:
        return depth_image


def smooth_depth_image_vignetting_correction(depth_image, kernel_size=5):
    """
    Correct vignetting effects in LiDAR depth images.

    Vignetting in LiDAR occurs due to:
    1. Uneven beam density across elevation angles
    2. Spherical-to-rectangular projection artifacts
    3. Reduced data density at image edges

    This method uses adaptive smoothing that:
    - Applies stronger smoothing at edges where data is sparse
    - Preserves detail in center regions with dense data
    - Uses distance-weighted interpolation for missing pixels
    """
    result = depth_image.copy()
    valid_mask = depth_image > 0

    if not np.any(valid_mask):
        return depth_image

    height, width = depth_image.shape

    # Create distance map from center (where data is typically densest)
    center_y, center_x = height // 2, width // 2
    y_coords, x_coords = np.ogrid[:height, :width]
    distance_from_center = np.sqrt(
        (y_coords - center_y) ** 2 + (x_coords - center_x) ** 2
    )
    max_distance = np.sqrt(center_y**2 + center_x**2)
    normalized_distance = distance_from_center / max_distance

    # Create adaptive kernel size based on distance from center
    # Larger kernels at edges (where vignetting is worse)
    adaptive_kernel_size = kernel_size * (1 + 2 * normalized_distance)

    # Apply adaptive Gaussian smoothing
    for y in range(height):
        for x in range(width):
            if not valid_mask[y, x]:  # Only process invalid pixels
                # Get local kernel size
                local_kernel = int(adaptive_kernel_size[y, x])
                local_kernel = max(
                    3, min(local_kernel, 15)
                )  # Clamp to reasonable range

                # Create local window
                half_kernel = local_kernel // 2
                y_start = max(0, y - half_kernel)
                y_end = min(height, y + half_kernel + 1)
                x_start = max(0, x - half_kernel)
                x_end = min(width, x + half_kernel + 1)

                # Extract local window
                local_window = depth_image[y_start:y_end, x_start:x_end]
                local_valid = valid_mask[y_start:y_end, x_start:x_end]

                if np.any(local_valid):
                    # Use distance-weighted interpolation
                    local_y, local_x = np.ogrid[y_start:y_end, x_start:x_end]
                    distances = np.sqrt((local_y - y) ** 2 + (local_x - x) ** 2)

                    # Weight by inverse distance (closer points have higher weight)
                    weights = np.where(local_valid, 1.0 / (distances + 1e-6), 0)

                    if np.sum(weights) > 0:
                        result[y, x] = np.sum(local_window * weights) / np.sum(weights)

    return result


def smooth_depth_image_adaptive(depth_image, kernel_size=5):
    """
    Adaptive smoothing that adjusts based on local data density.

    This method:
    1. Analyzes local data density around each pixel
    2. Uses smaller kernels in dense regions (preserves detail)
    3. Uses larger kernels in sparse regions (fills gaps better)
    4. Applies distance-weighted interpolation for missing pixels
    """
    result = depth_image.copy()
    valid_mask = depth_image > 0

    if not np.any(valid_mask):
        return depth_image

    height, width = depth_image.shape

    # Compute local data density using a sliding window
    density_window_size = kernel_size * 2
    density_map = np.zeros_like(depth_image, dtype=float)

    for y in range(height):
        for x in range(width):
            y_start = max(0, y - density_window_size // 2)
            y_end = min(height, y + density_window_size // 2 + 1)
            x_start = max(0, x - density_window_size // 2)
            x_end = min(width, x + density_window_size // 2 + 1)

            local_valid = valid_mask[y_start:y_end, x_start:x_end]
            density_map[y, x] = np.sum(local_valid) / local_valid.size

    # Apply adaptive smoothing
    for y in range(height):
        for x in range(width):
            if not valid_mask[y, x]:  # Only process invalid pixels
                # Determine kernel size based on local density
                local_density = density_map[y, x]

                # Lower density = larger kernel (more aggressive smoothing)
                # Higher density = smaller kernel (preserve detail)
                adaptive_kernel = int(kernel_size * (2 - local_density))
                adaptive_kernel = max(
                    3, min(adaptive_kernel, 15)
                )  # Clamp to reasonable range

                # Create local window
                half_kernel = adaptive_kernel // 2
                y_start = max(0, y - half_kernel)
                y_end = min(height, y + half_kernel + 1)
                x_start = max(0, x - half_kernel)
                x_end = min(width, x + half_kernel + 1)

                # Extract local window
                local_window = depth_image[y_start:y_end, x_start:x_end]
                local_valid = valid_mask[y_start:y_end, x_start:x_end]

                if np.any(local_valid):
                    # Use Gaussian-weighted interpolation
                    local_y, local_x = np.ogrid[y_start:y_end, x_start:x_end]
                    distances = np.sqrt((local_y - y) ** 2 + (local_x - x) ** 2)

                    # Gaussian weights
                    sigma = adaptive_kernel / 3
                    weights = np.where(
                        local_valid, np.exp(-(distances**2) / (2 * sigma**2)), 0
                    )

                    if np.sum(weights) > 0:
                        result[y, x] = np.sum(local_window * weights) / np.sum(weights)

    return result
