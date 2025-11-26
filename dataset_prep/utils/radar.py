import numpy as np
import torch
from typing import Union


def fft_iq(
    iq: np.ndarray,
    axes: Union[int, tuple] = -1,
    apply_window: bool = False,
    fft_size: int = None,
    use_shift: bool = True,
) -> np.ndarray:
    """Apply FFT to IQ data.

    Args:
        iq: Complex IQ data
        axes: Axes along which to compute FFT (default: last axis)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)
        use_shift: Whether to apply fftshift to center zero frequency (default: True)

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

    # Apply fftshift to center zero frequency (if requested)
    if use_shift:
        result = np.fft.fftshift(result, axes=axes)

    return result


def range_fft(
    iq: np.ndarray,
    apply_window: bool = False,
    fft_size: int = None,
    shift: bool = False,
) -> np.ndarray:
    """Apply FFT to the range dimension of IQ data.

    Args:
        iq: Complex IQ data with shape (..., range)
        apply_window: Whether to apply Hann window before FFT
        fft_size: Target size for FFT (zero-padding if larger than input)
        shift: Whether to apply fftshift to center zero frequency (default: False for range)

    Returns:
        Range FFT of the IQ data (no fftshift applied by default for range)
    """
    return fft_iq(
        iq, axes=-1, apply_window=apply_window, fft_size=fft_size, use_shift=shift
    )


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
        shift: Whether to apply fftshift to center zero frequency (default: True for doppler)

    Returns:
        Doppler FFT of the IQ data (with fftshift applied by default)
    """
    # Find doppler axis (typically axis 0 in doppler, tx, rx, range format)
    doppler_axis = 0
    return fft_iq(
        iq,
        axes=doppler_axis,
        apply_window=apply_window,
        fft_size=fft_size,
        use_shift=shift,
    )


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
        shift: Whether to apply fftshift to center zero frequency (default: True for azimuth)

    Returns:
        Azimuth FFT of the MIMO data (with fftshift applied by default)
    """
    # Azimuth is typically the second-to-last axis in MIMO data
    azimuth_axis = -2
    return fft_iq(
        mimo,
        axes=azimuth_axis,
        apply_window=apply_window,
        fft_size=fft_size,
        use_shift=shift,
    )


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
        shift: Whether to apply fftshift to center zero frequency (default: True for elevation)

    Returns:
        Elevation FFT of the MIMO data (with fftshift applied by default)
    """
    # Elevation is typically the third-to-last axis in MIMO data
    elevation_axis = -3
    return fft_iq(
        mimo,
        axes=elevation_axis,
        apply_window=apply_window,
        fft_size=fft_size,
        use_shift=shift,
    )


def range_doppler_fft(
    iq: np.ndarray,
    window: dict[str, bool] = None,
    size: dict[str, int] = None,
    use_doppler: bool = True,
) -> np.ndarray:
    """Apply FFT to both range and doppler dimensions.

    This implements the range-doppler processing commonly used in radar.

    Args:
        iq: Complex IQ data with shape (doppler, tx, rx, range)
        window: Dictionary specifying windowing for 'range' and 'doppler' axes
        size: Dictionary specifying FFT sizes for 'range' and 'doppler' axes
        use_doppler: If False, only use the first doppler frame and skip doppler FFT,
                     keeping the doppler axis with size 1. Shape becomes (1, tx, rx, range)

    Returns:
        Range-doppler spectrum if use_doppler=True, shape (doppler, tx, rx, range)
        Range-only spectrum if use_doppler=False, shape (1, tx, rx, range)
    """
    if window is None:
        window = {"range": False, "doppler": False}
    if size is None:
        size = {}

    # If not using doppler, take only first frame along doppler axis and keep dimension
    if not use_doppler:
        result = iq[0:1, ...].copy()  # Keep dimension by using 0:1 instead of 0
        # Apply range FFT only (no shift for range)
        if window.get("range", False):
            result = fft_iq(
                result,
                axes=-1,
                apply_window=True,
                fft_size=size.get("range"),
                use_shift=False,
            )
        else:
            result = fft_iq(
                result,
                axes=-1,
                apply_window=False,
                fft_size=size.get("range"),
                use_shift=False,
            )
        return result

    # Standard doppler + range processing
    result = iq.copy()

    # Apply range FFT (no shift for range)
    if window.get("range", False):
        result = fft_iq(
            result,
            axes=-1,
            apply_window=True,
            fft_size=size.get("range"),
            use_shift=False,
        )
    else:
        result = fft_iq(
            result,
            axes=-1,
            apply_window=False,
            fft_size=size.get("range"),
            use_shift=False,
        )

    # Apply doppler FFT (with shift for doppler)
    if window.get("doppler", False):
        result = fft_iq(
            result,
            axes=0,
            apply_window=True,
            fft_size=size.get("doppler"),
            use_shift=True,
        )
    else:
        result = fft_iq(
            result,
            axes=0,
            apply_window=False,
            fft_size=size.get("doppler"),
            use_shift=True,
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

    # Apply elevation FFT (with shift)
    if window.get("elevation", False):
        result = fft_iq(
            result,
            axes=1,
            apply_window=True,
            fft_size=size.get("elevation"),
            use_shift=True,
        )
    else:
        result = fft_iq(
            result,
            axes=1,
            apply_window=False,
            fft_size=size.get("elevation"),
            use_shift=True,
        )

    # Apply azimuth FFT (with shift)
    if window.get("azimuth", False):
        result = fft_iq(
            result,
            axes=2,
            apply_window=True,
            fft_size=size.get("azimuth"),
            use_shift=True,
        )
    else:
        result = fft_iq(
            result,
            axes=2,
            apply_window=False,
            fft_size=size.get("azimuth"),
            use_shift=True,
        )

    return result


def complete_radar_processing(
    iq: np.ndarray,
    window: dict[str, bool] = None,
    size: dict[str, int] = None,
    use_doppler: bool = True,
) -> np.ndarray:
    """Complete radar processing pipeline: IQ -> Range-Doppler -> MIMO -> Elevation-Azimuth.

    This implements the full radar signal processing chain for AWR1843Boost.

    Args:
        iq: Complex IQ data with shape (doppler, tx, rx, range)
        window: Dictionary specifying windowing for each axis
        size: Dictionary specifying FFT sizes for each axis
        use_doppler: If False, only use the first doppler frame and skip doppler FFT

    Returns:
        Complete radar spectrum with shape (doppler, elevation, azimuth, range) if use_doppler=True
        Complete radar spectrum with shape (1, elevation, azimuth, range) if use_doppler=False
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

    # Step 1: Range-Doppler processing (or range-only if use_doppler=False)
    rd_spectrum = range_doppler_fft(iq, window, size, use_doppler=use_doppler)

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
    use_doppler: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Process radar spectrum from IIQQ data to amplitude and phase.

    This function implements the complete radar processing pipeline:
    1. Convert IIQQ data directly to IQ (complex data: I + 1j*Q)
    2. Reorganize for MIMO virtual array
    3. Apply range, doppler, azimuth, elevation FFT
    4. Return amplitude and phase of the FFT results

    Args:
        iiqq: Interleaved IIQQ data with shape (..., n) where n is even
        window: Dictionary specifying windowing for each axis
        size: Dictionary specifying FFT sizes for each axis
        verbose: Whether to print dtype information after each step
        use_doppler: If False, only use the first doppler frame and skip doppler FFT

    Returns:
        Tuple of (amplitude, phase) where:
        - amplitude: Magnitude spectrum with shape (..., doppler, elevation, azimuth, range) if use_doppler=True
                     or shape (..., 1, elevation, azimuth, range) if use_doppler=False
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

    # Step 1: Convert IIQQ data directly to IQ (complex data)
    # IIQQ format: Q[0] | Q[1] | I[0] | I[1] | Q[2] | Q[3] | I[2] | I[3] | ...
    # Output: I + 1j*Q
    shape = (*iiqq.shape[:-1], iiqq.shape[-1] // 2)
    iq_complex = np.zeros(shape, dtype=np.complex64)
    iq_complex[..., 0::2] = (
        iiqq[..., 2::4] + 1j * iiqq[..., 0::4]
    )  # I[0] + 1j*Q[0], I[2] + 1j*Q[2], ...
    iq_complex[..., 1::2] = (
        iiqq[..., 3::4] + 1j * iiqq[..., 1::4]
    )  # I[1] + 1j*Q[1], I[3] + 1j*Q[3], ...

    if verbose:
        print(f"After IIQQ->IQ - Shape: {iq_complex.shape}, Dtype: {iq_complex.dtype}")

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
    final_spectrum = complete_radar_processing(
        iq_reshaped, window, size, use_doppler=use_doppler
    )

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
