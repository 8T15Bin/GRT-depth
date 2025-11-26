import numpy as np
import torch
from typing import Union


def iqiq_to_iiqq(iqiq: np.ndarray) -> np.ndarray:
    """Convert IQIQ data to IIQQ data.

    This function interleaves IQIQ data into IIQQ format, which is the reverse
    of the iqiq_from_iiqq function in generic.py.

    Args:
        iqiq: IQIQ data with shape (..., n, 2) where the last dimension is [I, Q]

    Returns:
        IIQQ data with shape (..., n*2) interleaved as I1,I2,Q1,Q2,I3,I4,Q3,Q4...
    """
    if iqiq.shape[-1] != 2:
        raise ValueError(f"Expected last dimension to be 2 (I,Q), got {iqiq.shape[-1]}")

    n = iqiq.shape[-2]
    iiqq = np.zeros((*iqiq.shape[:-2], n * 2), dtype=iqiq.dtype)

    # Interleave I and Q data: I1,I2,Q1,Q2,I3,I4,Q3,Q4...
    iiqq[..., 0::4] = iqiq[..., 0::2, 0]  # I1, I3, I5, ...
    iiqq[..., 1::4] = iqiq[..., 1::2, 0]  # I2, I4, I6, ...
    iiqq[..., 2::4] = iqiq[..., 0::2, 1]  # Q1, Q3, Q5, ...
    iiqq[..., 3::4] = iqiq[..., 1::2, 1]  # Q2, Q4, Q6, ...

    return iiqq


def iqiq_to_iq(iqiq: np.ndarray) -> np.ndarray:
    """Convert IQIQ data to IQ data.

    This function converts IQIQ data directly to complex IQ format.

    Args:
        iqiq: IQIQ data with shape (..., n, 2) where the last dimension is [I, Q]

    Returns:
        Complex IQ data with shape (..., n) as I + j*Q
    """
    if iqiq.shape[-1] != 2:
        raise ValueError(f"Expected last dimension to be 2 (I,Q), got {iqiq.shape[-1]}")

    # Convert to complex: I + j*Q
    iq = iqiq[..., 0] + 1j * iqiq[..., 1]
    return iq.astype(np.complex64)


def iq_reorg(iq: np.ndarray, tx: int = 3, rx: int = 4) -> np.ndarray:
    """Reorganize IQ data for AWR1843Boost MIMO virtual array.

    This function reorganizes IQ data according to the AWR1843Boost antenna
    configuration, creating a 2x8 virtual array from 3x4 TX-RX pairs.

    Args:
        iq: IQ data with shape (doppler, tx, rx, range)
        tx: Number of TX antennas (default: 3 for AWR1843Boost)
        rx: Number of RX antennas (default: 4 for AWR1843Boost)

    Returns:
        Reorganized IQ data with shape (doppler, elevation, azimuth, range)
        where elevation=2 and azimuth=8
    """
    if iq.shape[-3] != tx or iq.shape[-2] != rx:
        raise ValueError(
            f"Expected (tx, rx)=({tx}, {rx}), got ({iq.shape[-3]}, {iq.shape[-2]})"
        )

    # Create MIMO virtual array for AWR1843Boost
    # Pattern: 2x8 array with elevated middle elements
    doppler = iq.shape[-4]
    range_dim = iq.shape[-1]

    mimo = np.zeros((doppler, 2, 8, range_dim), dtype=np.complex64)

    # Map TX-RX pairs to virtual array positions
    # TX1-RX (1-1,1-2,1-3,1-4) -> elevation=1, azimuth=0:4
    mimo[:, 1, 0:4, :] = iq[:, 0, :, :]

    # TX2-RX (2-1,2-2,2-3,2-4) -> elevation=0, azimuth=2:6 (elevated)
    mimo[:, 0, 2:6, :] = iq[:, 1, :, :]

    # TX3-RX (3-1,3-2,3-3,3-4) -> elevation=1, azimuth=4:8
    mimo[:, 1, 4:8, :] = iq[:, 2, :, :]

    return mimo


def fft_iq(
    iq: np.ndarray,
    axes: Union[int, tuple] = -1,
    apply_window: bool = False,
    fft_size: int = None,
) -> np.ndarray:
    """Apply FFT to IQ data.

    Args:
        iq: Complex IQ data
        axes: Axes along which to compute FFT (default: last axis)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)

    Returns:
        FFT of the IQ data
    """
    if isinstance(axes, int):
        axes = (axes,)

    result = iq.copy()

    # Apply Hann window if requested
    if apply_window:
        for axis in axes:
            if axis < 0:
                axis = iq.ndim + axis
            hann = np.hanning(iq.shape[axis] + 2).astype(np.float32)[1:-1]
            hann = hann / np.mean(hann)  # Normalize
            broadcast_shape = [1] * iq.ndim
            broadcast_shape[axis] = iq.shape[axis]
            hann = hann.reshape(broadcast_shape)
            result = result * hann

    # Zero-padding if fft_size is specified
    if fft_size is not None:
        for axis in axes:
            if axis < 0:
                axis = iq.ndim + axis
            if fft_size > result.shape[axis]:
                pad_width = [(0, 0)] * result.ndim
                pad_width[axis] = (0, fft_size - result.shape[axis])
                result = np.pad(result, pad_width, mode="constant")
            elif fft_size < result.shape[axis]:
                slices = [slice(None)] * result.ndim
                slices[axis] = slice(0, fft_size)
                result = result[tuple(slices)]

    # Apply FFT
    if len(axes) == 1:
        result = np.fft.fft(result, axis=axes[0])
    else:
        # Apply FFT to each axis sequentially
        for axis in axes:
            result = np.fft.fft(result, axis=axis)

    # Apply fftshift to center zero frequency
    result = np.fft.fftshift(result, axes=axes)

    return result


def range_fft(
    iq: np.ndarray,
    apply_window: bool = False,
    fft_size: int = None,
    shift: bool = True,
) -> np.ndarray:
    """Apply FFT to the range dimension of IQ data.

    Args:
        iq: Complex IQ data with shape (..., range)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)
        shift: Whether to apply fftshift to center zero frequency

    Returns:
        Range FFT of the IQ data
    """
    return fft_iq(iq, axes=-1, apply_window=apply_window, fft_size=fft_size)


def doppler_fft(
    iq: np.ndarray,
    apply_window: bool = False,
    fft_size: int = None,
    shift: bool = True,
) -> np.ndarray:
    """Apply FFT to the doppler dimension of IQ data.

    Args:
        iq: Complex IQ data with shape (doppler, ...)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)
        shift: Whether to apply fftshift to center zero frequency

    Returns:
        Doppler FFT of the IQ data
    """
    # Find doppler axis (typically axis 0 in doppler, tx, rx, range format)
    doppler_axis = 0
    return fft_iq(iq, axes=doppler_axis, apply_window=apply_window, fft_size=fft_size)


def azimuth_fft(
    mimo: np.ndarray,
    apply_window: bool = False,
    fft_size: int = None,
    shift: bool = True,
) -> np.ndarray:
    """Apply FFT to the azimuth dimension of MIMO virtual array data.

    Args:
        mimo: MIMO virtual array data with shape (..., elevation, azimuth, range)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)
        shift: Whether to apply fftshift to center zero frequency

    Returns:
        Azimuth FFT of the MIMO data
    """
    # Azimuth is typically the second-to-last axis in MIMO data
    azimuth_axis = -2
    return fft_iq(mimo, axes=azimuth_axis, apply_window=apply_window, fft_size=fft_size)


def elevation_fft(
    mimo: np.ndarray,
    apply_window: bool = False,
    fft_size: int = None,
    shift: bool = True,
) -> np.ndarray:
    """Apply FFT to the elevation dimension of MIMO virtual array data.

    Args:
        mimo: MIMO virtual array data with shape (..., elevation, azimuth, range)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)
        shift: Whether to apply fftshift to center zero frequency

    Returns:
        Elevation FFT of the MIMO data
    """
    # Elevation is typically the third-to-last axis in MIMO data
    elevation_axis = -3
    return fft_iq(
        mimo, axes=elevation_axis, apply_window=apply_window, fft_size=fft_size
    )


def range_doppler_fft(
    iq: np.ndarray,
    window: dict[str, bool] = None,
    size: dict[str, int] = None,
) -> np.ndarray:
    """Apply FFT to both range and doppler dimensions.

    This implements the range-doppler processing commonly used in radar.

    Args:
        iq: Complex IQ data with shape (doppler, tx, rx, range)
        window: Dictionary specifying windowing for 'range' and 'doppler' axes
        size: Dictionary specifying FFT sizes for 'range' and 'doppler' axes

    Returns:
        Range-doppler spectrum
    """
    if window is None:
        window = {"range": False, "doppler": False}
    if size is None:
        size = {}

    result = iq.copy()

    # Apply windowing if specified
    if window.get("range", False):
        result = fft_iq(result, axes=-1, apply_window=True, fft_size=size.get("range"))
    else:
        result = fft_iq(result, axes=-1, apply_window=False, fft_size=size.get("range"))

    if window.get("doppler", False):
        result = fft_iq(result, axes=0, apply_window=True, fft_size=size.get("doppler"))
    else:
        result = fft_iq(
            result, axes=0, apply_window=False, fft_size=size.get("doppler")
        )

    return result


def elevation_azimuth_fft(
    mimo: np.ndarray,
    window: dict[str, bool] = None,
    size: dict[str, int] = None,
) -> np.ndarray:
    """Apply FFT to both elevation and azimuth dimensions.

    This implements the elevation-azimuth processing for MIMO virtual arrays.

    Args:
        mimo: MIMO virtual array data with shape (doppler, elevation, azimuth, range)
        window: Dictionary specifying windowing for 'elevation' and 'azimuth' axes
        size: Dictionary specifying FFT sizes for 'elevation' and 'azimuth' axes

    Returns:
        Elevation-azimuth spectrum
    """
    if window is None:
        window = {"elevation": False, "azimuth": False}
    if size is None:
        size = {}

    result = mimo.copy()

    # Apply windowing if specified
    if window.get("elevation", False):
        result = fft_iq(
            result, axes=1, apply_window=True, fft_size=size.get("elevation")
        )
    else:
        result = fft_iq(
            result, axes=1, apply_window=False, fft_size=size.get("elevation")
        )

    if window.get("azimuth", False):
        result = fft_iq(result, axes=2, apply_window=True, fft_size=size.get("azimuth"))
    else:
        result = fft_iq(
            result, axes=2, apply_window=False, fft_size=size.get("azimuth")
        )

    return result


def complete_radar_processing(
    iq: np.ndarray,
    window: dict[str, bool] = None,
    size: dict[str, int] = None,
) -> np.ndarray:
    """Complete radar processing pipeline: IQ -> Range-Doppler -> MIMO -> Elevation-Azimuth.

    This implements the full radar signal processing chain for AWR1843Boost.

    Args:
        iq: Complex IQ data with shape (doppler, tx, rx, range)
        window: Dictionary specifying windowing for each axis
        size: Dictionary specifying FFT sizes for each axis

    Returns:
        Complete radar spectrum with shape (doppler, elevation, azimuth, range)
    """
    if window is None:
        window = {
            "range": False,
            "doppler": False,
            "elevation": False,
            "azimuth": False,
        }
    if size is None:
        size = {}

    # Step 1: Range-Doppler processing
    rd_spectrum = range_doppler_fft(iq, window, size)

    # Step 2: MIMO virtual array reorganization
    mimo_array = iq_reorg(rd_spectrum)

    # Step 3: Elevation-Azimuth processing
    final_spectrum = elevation_azimuth_fft(mimo_array, window, size)

    return final_spectrum


def process_radar_spectrum(
    iiqq: np.ndarray,
    window: dict[str, bool] = None,
    size: dict[str, int] = None,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Process radar spectrum from IIQQ data to amplitude and phase.

    This function implements the complete radar processing pipeline:
    1. Uninterleave IIQQ data to IQIQ then convert to IQ (complex data)
    2. Reorganize for MIMO virtual array
    3. Apply range, doppler, azimuth, elevation FFT
    4. Return amplitude and phase of the FFT results

    Args:
        iiqq: Interleaved IIQQ data with shape (..., n) where n is even
        window: Dictionary specifying windowing for each axis
        size: Dictionary specifying FFT sizes for each axis
        verbose: Whether to print dtype information after each step

    Returns:
        Tuple of (amplitude, phase) where:
        - amplitude: Magnitude spectrum with shape (..., doppler, elevation, azimuth, range)
        - phase: Phase spectrum in radians with same shape as amplitude
    """
    if window is None:
        window = {
            "range": True,
            "doppler": True,
            "elevation": True,
            "azimuth": True,
        }
    if size is None:
        size = {}

    if verbose:
        print(f"Input IIQQ - Shape: {iiqq.shape}, Dtype: {iiqq.dtype}")

    # Step 1: Uninterleave IIQQ data to IQIQ then convert to IQ (complex data)
    # Convert IIQQ to IQIQ format
    n_samples = iiqq.shape[-1] // 2
    iqiq = np.zeros((*iiqq.shape[:-1], n_samples, 2), dtype=iiqq.dtype)
    iqiq[..., 0::2, 0] = iiqq[..., 0::4]  # I1, I3, I5, ...
    iqiq[..., 1::2, 0] = iiqq[..., 1::4]  # I2, I4, I6, ...
    iqiq[..., 0::2, 1] = iiqq[..., 2::4]  # Q1, Q3, Q5, ...
    iqiq[..., 1::2, 1] = iiqq[..., 3::4]  # Q2, Q4, Q6, ...

    if verbose:
        print(f"After IIQQ->IQIQ - Shape: {iqiq.shape}, Dtype: {iqiq.dtype}")

    # Convert IQIQ to complex IQ
    iq_complex = iqiq[..., 0] + 1j * iqiq[..., 1]
    iq_complex = iq_complex.astype(np.complex64)

    if verbose:
        print(f"After IQIQ->IQ - Shape: {iq_complex.shape}, Dtype: {iq_complex.dtype}")

    # Reshape to expected format: (doppler, tx, rx, range)
    # Assuming standard radar data format without batch dimension
    non_range_shape = iq_complex.shape[:-1]  # All dimensions except range
    range_samples = iq_complex.shape[-1]

    # For AWR1843Boost: assume doppler=64, tx=3, rx=4
    # If data doesn't match expected format, try to infer dimensions
    if len(non_range_shape) == 3:  # (doppler, tx, rx)
        iq_reshaped = iq_complex
    else:
        # Try to reshape assuming the last dimension is range
        # and the rest needs to be organized as (doppler, tx, rx)
        total_elements = np.prod(non_range_shape)
        # Common radar configurations: 64 doppler, 3 tx, 4 rx
        possible_configs = [
            (64, 3, 4),  # doppler, tx, rx
            (32, 3, 4),  # doppler, tx, rx
            (128, 3, 4),  # doppler, tx, rx
        ]

        # Find a valid configuration
        iq_reshaped = None
        for doppler, tx, rx in possible_configs:
            if doppler * tx * rx == total_elements:
                iq_reshaped = iq_complex.reshape(doppler, tx, rx, range_samples)
                break

        if iq_reshaped is None:
            # Fallback: try common radar configurations
            if total_elements % (3 * 4) == 0:  # tx=3, rx=4
                doppler = total_elements // (3 * 4)
                iq_reshaped = iq_complex.reshape(doppler, 3, 4, range_samples)
            else:
                raise ValueError(
                    f"Cannot automatically determine radar data dimensions. "
                    f"Expected format: (doppler, tx, rx, range) or "
                    f"data that can be reshaped to this format. "
                    f"Got shape: {iq_complex.shape}"
                )

    if verbose:
        print(f"After reshape - Shape: {iq_reshaped.shape}, Dtype: {iq_reshaped.dtype}")

    # Step 2: Reorganize for MIMO virtual array
    mimo_array = iq_reorg(iq_reshaped)

    if verbose:
        print(
            f"After MIMO reorganization - Shape: {mimo_array.shape}, Dtype: {mimo_array.dtype}"
        )

    # Step 3: Apply range, doppler, azimuth, elevation FFT
    # Use the complete radar processing pipeline
    final_spectrum = complete_radar_processing(iq_reshaped, window, size)

    if verbose:
        print(
            f"After complete FFT processing - Shape: {final_spectrum.shape}, Dtype: {final_spectrum.dtype}"
        )

    # Step 4: Return amplitude and phase of the FFT results
    amplitude = np.abs(final_spectrum)
    phase = np.angle(final_spectrum)

    if verbose:
        print(f"Final amplitude - Shape: {amplitude.shape}, Dtype: {amplitude.dtype}")
        print(f"Final phase - Shape: {phase.shape}, Dtype: {phase.dtype}")

    return amplitude, phase


if __name__ == "__main__":
    print("=== Testing process_radar_spectrum function with dtype tracking ===\n")

    # Test data dimensions: doppler=64, tx=3, rx=4, range=512
    doppler, tx, rx, range_samples = 64, 3, 4, 512

    # Generate test IIQQ data (interleaved format)
    print(f"Test 1: Standard processing with default parameters")
    print("-" * 60)
    iiqq = np.random.randint(
        -1000, 1000, (doppler, tx, rx, range_samples), dtype=np.int16
    )

    amplitude, phase = process_radar_spectrum(iiqq, verbose=True)

    print(f"\nFinal Results:")
    print(f"Amplitude - Shape: {amplitude.shape}, Dtype: {amplitude.dtype}")
    print(f"Phase - Shape: {phase.shape}, Dtype: {phase.dtype}")
    print(f"Amplitude range: [{amplitude.min():.2f}, {amplitude.max():.2f}]")
    print(f"Phase range: [{phase.min():.2f}, {phase.max():.2f}] radians")

    print("\n" + "=" * 60)
    print("Test 2: Processing with custom window and size parameters")
    print("-" * 60)
    amplitude2, phase2 = process_radar_spectrum(
        iiqq,
        window={"range": True, "doppler": False, "elevation": True, "azimuth": False},
        size={"range": 1024, "doppler": 128, "elevation": 8, "azimuth": 32},
        verbose=True,
    )

    print(f"\nFinal Results:")
    print(f"Amplitude - Shape: {amplitude2.shape}, Dtype: {amplitude2.dtype}")
    print(f"Phase - Shape: {phase2.shape}, Dtype: {phase2.dtype}")
    print(f"Amplitude range: [{amplitude2.min():.2f}, {amplitude2.max():.2f}]")
    print(f"Phase range: [{phase2.min():.2f}, {phase2.max():.2f}] radians")

    print("\n" + "=" * 60)
    print("Test 3: Processing with different input shape (auto-inference)")
    print("-" * 60)
    # Create flattened data to test auto-inference
    iiqq_flat = iiqq.reshape(-1, range_samples)
    amplitude3, phase3 = process_radar_spectrum(iiqq_flat, verbose=True)

    print(f"\nFinal Results:")
    print(f"Amplitude - Shape: {amplitude3.shape}, Dtype: {amplitude3.dtype}")
    print(f"Phase - Shape: {phase3.shape}, Dtype: {phase3.dtype}")
    print(f"Amplitude range: [{amplitude3.min():.2f}, {amplitude3.max():.2f}]")
    print(f"Phase range: [{phase3.min():.2f}, {phase3.max():.2f}] radians")

    print("\n✅ All process_radar_spectrum tests completed successfully!")
    print("Target radar: AWR1843Boost (3 TX × 4 RX → 2 × 8 virtual array)")
