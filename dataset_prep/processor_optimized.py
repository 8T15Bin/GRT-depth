"""
Robust IQ1M Optimized Processor
- All metadata.json files are written atomically: first to .tmp, then renamed
- Frame-by-frame error handling: Each frame is processed in a try/except; errors are logged with context, but do not kill the sequence
- Multiprocessing strategy: Only small data (dicts, not numpy arrays) are returned from worker processes
- For massive dataset runs: recommend (externally or in job submission) to run only a few sequences in parallel jobs to avoid RAM/disk exhaustion
"""

import os
import json
import numpy as np
import torch
import logging
import argparse
from datetime import datetime
from PIL import Image
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial
import torch.nn.functional as F
import tempfile

# Import here to avoid issues with multiprocessing
from utils.lidar import process_lidar_depth_image, load_lzma_frame
from utils.radar import process_radar_spectrum


def process_single_frame(args):
    (
        subfolder_path,
        lidar_index,
        radar_index,
        camera_index,
        index,
        process_radar,
        process_lidar,
        process_camera,
        lidar_max_depth,
        lidar_output_size,
        radar_use_doppler,
    ) = args
    result = {
        "success": True,
        "index": index,
        "error": None,
        "lidar_index": lidar_index,
        "radar_index": radar_index,
        "camera_index": camera_index,
    }
    try:
        # Lidar
        if process_lidar:
            depth_image = process_lidar_depth_image(
                subfolder_path,
                lidar_index,
                max_range=lidar_max_depth,
                smoothing_method="auto",
                smoothing_kernel_size=5,
                width=256,
                height=128,
                h_fov=180.0,
                v_fov=90.0,
            )
            depth_normalized = depth_image.astype(np.float32) / lidar_max_depth
            depth_normalized = np.clip(depth_normalized, 0, 1)
            if lidar_output_size is not None:
                output_height, output_width = lidar_output_size
                depth_tensor = (
                    torch.from_numpy(depth_normalized).float().unsqueeze(0).unsqueeze(0)
                )
                depth_resized = F.interpolate(
                    depth_tensor,
                    size=(output_height, output_width),
                    mode="bilinear",
                    align_corners=False,
                )
                depth_normalized = depth_resized.squeeze(0).squeeze(0).numpy()
            result["lidar"] = depth_normalized.astype(np.float32)
        if process_radar:
            meta_path = os.path.join(subfolder_path, "radar", "meta.json")
            with open(meta_path, "r") as f:
                meta = json.load(f)
            iq_path = os.path.join(subfolder_path, "radar", "iq")
            iq_shape = meta["iq"]["shape"]
            iq_dtype = np.int16 if meta["iq"]["type"] == "i2" else np.int32
            frame_size = np.prod(iq_shape) * np.dtype(iq_dtype).itemsize
            offset = radar_index * frame_size
            with open(iq_path, "rb") as f:
                f.seek(offset)
                frame_data = f.read(frame_size)
                radar_iiqq = np.frombuffer(frame_data, dtype=iq_dtype).reshape(iq_shape)
            amplitude, phase = process_radar_spectrum(
                radar_iiqq, use_doppler=radar_use_doppler
            )
            phase_normalized = phase / np.pi
            result["radar_amp"] = amplitude.astype(np.float32)
            result["radar_phase"] = phase_normalized.astype(np.float32)
        if process_camera:
            camera_meta_path = os.path.join(subfolder_path, "_camera", "meta.json")
            with open(camera_meta_path, "r") as f:
                camera_meta = json.load(f)
            segment_shape = camera_meta["segment"]["shape"]
            segment_data_path = os.path.join(subfolder_path, "_camera", "segment")
            segment_index_path = os.path.join(subfolder_path, "_camera", "segment_i")
            segment = load_lzma_frame(
                segment_data_path, segment_index_path, camera_index, np.uint8, None
            )
            if len(segment.shape) == 1:
                segment = segment.reshape(segment_shape)
            elif len(segment.shape) == 2 and segment.shape != tuple(segment_shape):
                segment = segment.reshape(segment_shape)
            result["camera"] = segment.astype(np.uint8)
        return result
    except Exception as e:
        import traceback, logging

        tb_string = traceback.format_exc()
        logging.error(
            f"Frame processing failed (frame idx: {index}, subfolder: {subfolder_path}): {str(e)}\n{tb_string}"
        )
        # Only return a small dict; no arrays
        return {
            "success": False,
            "index": index,
            "error": f"{str(e)}\n{tb_string}",
            "lidar_index": lidar_index,
            "radar_index": radar_index,
            "camera_index": camera_index,
        }


def json_safe(obj):
    """Recursively convert numpy types to python types for JSON encoding."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    return obj


def atomic_json_save(data, path, logger=None):
    # Apply json_safe conversion before saving
    safe_data = json_safe(data)
    temp_dir = os.path.dirname(path)
    with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False) as f:
        json.dump(safe_data, f, indent=2)
        temp_path = f.name
    os.replace(temp_path, path)
    try:
        with open(path) as f:
            json.load(f)
    except Exception as e:
        if logger:
            logger.error(f"Atomic save failed (corrupt JSON): {path}: {e}")
        else:
            print(f"Atomic save failed (corrupt JSON): {path}: {e}")


class IQ1MProcessorOptimized:
    def __init__(
        self,
        split,
        output_root=None,
        num_processes=None,
        process_radar=True,
        process_lidar=True,
        process_camera=True,
        lidar_max_depth=11200.0,
        lidar_output_size=None,
        radar_use_doppler=True,
    ):
        """
        Initialize optimized processor with per-modality control.

        Args:
            split: Dataset split (e.g., "indoor")
            output_root: Output directory (default: processed_{split}_optimized)
            num_processes: Number of parallel processes
            process_radar: Whether to process radar data
            process_lidar: Whether to process lidar data
            process_camera: Whether to process camera data
            lidar_max_depth: Maximum depth for lidar normalization (mm)
            lidar_output_size: Target size for lidar depth (H, W), None = keep original
            radar_use_doppler: Whether to use doppler FFT in radar processing (default: True)
        """
        self.split = split
        self.structure = {}
        self.process_radar = process_radar
        self.process_lidar = process_lidar
        self.process_camera = process_camera
        self.lidar_max_depth = lidar_max_depth
        self.lidar_output_size = lidar_output_size
        self.radar_use_doppler = radar_use_doppler

        # Set output directory
        if output_root is None:
            output_root = os.path.join(
                os.path.dirname(__file__), f"processed_{self.split}_optimized"
            )
        self.output_dir = output_root
        os.makedirs(self.output_dir, exist_ok=True)

        self._setup_logging()

        # Multiprocessing configuration
        self.num_processes = num_processes or min(cpu_count(), 4)
        self.logger.info(
            f"Using {self.num_processes} processes for parallel processing"
        )

        # Log processing configuration
        self.logger.info("Processing configuration:")
        self.logger.info(f"  Radar: {self.process_radar}")
        if self.process_radar:
            self.logger.info(f"    - Use doppler: {self.radar_use_doppler}")
        self.logger.info(f"  Lidar: {self.process_lidar}")
        self.logger.info(f"  Camera: {self.process_camera}")
        if self.process_lidar:
            self.logger.info(f"  Lidar max depth: {self.lidar_max_depth} mm")
            self.logger.info(f"  Lidar output size: {self.lidar_output_size}")

        # Processing statistics
        self.processing_stats = {
            "total_sequences": 0,
            "total_subfolders": 0,
            "total_frames": 0,
            "successful_frames": 0,
            "failed_frames": 0,
            "errors": [],
        }

    def _read_structure(self, verbose=False):
        """Read sequences and build data structure"""
        root_dir = os.path.join(os.path.dirname(__file__), str(self.split))

        # Get all sequences (top-level directories)
        sequences = [
            f for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f))
        ]
        sequences.sort()

        # For each sequence, get its subfolders and store in structure
        for seq in sequences:
            sequence_path = os.path.join(root_dir, seq)
            if os.path.exists(sequence_path):
                subfolders = [
                    f
                    for f in os.listdir(sequence_path)
                    if os.path.isdir(os.path.join(sequence_path, f))
                ]
                self.structure[seq] = subfolders

        # Display the structure
        if verbose:
            print("Data Structure:")
            print("=" * 50)
            for sequence, subfolders in self.structure.items():
                print(f"{sequence}:")
                for subfolder in subfolders:
                    print(f"  - {subfolder}")
                print()

        return self.structure

    def _setup_logging(self):
        """Setup logging configuration"""
        # Create logs directory
        logs_dir = os.path.join(self.output_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)

        # Setup logging
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(logs_dir, f"processing_{timestamp}.log")

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )

        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Processing started for split: {self.split}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Log file: {log_file}")

    def process_all_sequences(self):
        """Process all sequences in the dataset"""
        self._read_structure()
        self.logger.info(f"Starting processing of {len(self.structure)} sequences")

        for sequence_name in self.structure.keys():
            self.logger.info(f"Processing sequence: {sequence_name}")
            self.processing_stats["total_sequences"] += 1

            for subfolder_name in self.structure[sequence_name]:
                self.logger.info(
                    f"Processing subfolder: {sequence_name}/{subfolder_name}"
                )
                self.processing_stats["total_subfolders"] += 1

                try:
                    self.process_sequence(sequence_name, subfolder_name)
                    self.logger.info(
                        f"Successfully completed: {sequence_name}/{subfolder_name}"
                    )
                except Exception as e:
                    error_msg = (
                        f"Failed to process {sequence_name}/{subfolder_name}: {str(e)}"
                    )
                    self.logger.error(error_msg)
                    self.processing_stats["errors"].append(
                        {
                            "sequence": sequence_name,
                            "subfolder": subfolder_name,
                            "error": str(e),
                            "timestamp": datetime.now().isoformat(),
                        }
                    )

        self._log_processing_summary()

    def process_specific_sequences(self, sequence_names):
        """
        Process specific sequences/buildings only

        Args:
            sequence_names: List of sequence names to process (e.g., ['baker', 'hunt'])
        """
        self._read_structure()

        # Filter structure to only include specified sequences
        filtered_structure = {
            seq: subfolders
            for seq, subfolders in self.structure.items()
            if seq in sequence_names
        }

        if not filtered_structure:
            self.logger.warning(f"No sequences found matching: {sequence_names}")
            self.logger.info(f"Available sequences: {list(self.structure.keys())}")
            return

        self.logger.info(
            f"Processing {len(filtered_structure)} specific sequences: {sequence_names}"
        )

        for sequence_name in filtered_structure.keys():
            self.logger.info(f"Processing sequence: {sequence_name}")
            self.processing_stats["total_sequences"] += 1

            for subfolder_name in filtered_structure[sequence_name]:
                self.logger.info(
                    f"Processing subfolder: {sequence_name}/{subfolder_name}"
                )
                self.processing_stats["total_subfolders"] += 1

                try:
                    self.process_sequence(sequence_name, subfolder_name)
                    self.logger.info(
                        f"Successfully completed: {sequence_name}/{subfolder_name}"
                    )
                except Exception as e:
                    error_msg = (
                        f"Failed to process {sequence_name}/{subfolder_name}: {str(e)}"
                    )
                    self.logger.error(error_msg)
                    self.processing_stats["errors"].append(
                        {
                            "sequence": sequence_name,
                            "subfolder": subfolder_name,
                            "error": str(e),
                            "timestamp": datetime.now().isoformat(),
                        }
                    )

        self._log_processing_summary()

    def _log_processing_summary(self):
        """Log final processing summary"""
        self.logger.info("=" * 80)
        self.logger.info("PROCESSING SUMMARY")
        self.logger.info("=" * 80)
        self.logger.info(
            f"Total sequences processed: {self.processing_stats['total_sequences']}"
        )
        self.logger.info(
            f"Total subfolders processed: {self.processing_stats['total_subfolders']}"
        )
        self.logger.info(
            f"Total frames processed: {self.processing_stats['total_frames']}"
        )
        self.logger.info(
            f"Successful frames: {self.processing_stats['successful_frames']}"
        )
        self.logger.info(f"Failed frames: {self.processing_stats['failed_frames']}")
        if self.processing_stats["total_frames"] > 0:
            self.logger.info(
                f"Success rate: {self.processing_stats['successful_frames']/max(1, self.processing_stats['total_frames'])*100:.2f}%"
            )

        if self.processing_stats["errors"]:
            self.logger.error(f"Total errors: {len(self.processing_stats['errors'])}")
            for error in self.processing_stats["errors"]:
                self.logger.error(
                    f"  - {error.get('sequence', 'unknown')}/{error.get('subfolder', 'unknown')}: {error['error']}"
                )
        else:
            self.logger.info("No errors occurred during processing")

        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info("Processing completed!")

    def _validate_subfolder_data(self, subfolder_path):
        """Validate that all required data files exist for a subfolder"""
        required_files = []
        # Lidar required files
        if self.process_lidar:
            required_files.extend(
                [
                    os.path.join(subfolder_path, "lidar", "ts"),
                    os.path.join(subfolder_path, "lidar", "rng"),
                    os.path.join(subfolder_path, "lidar", "rng_i"),
                ]
            )
        # Radar required files
        if self.process_radar:
            required_files.extend(
                [
                    os.path.join(subfolder_path, "radar", "ts"),
                    os.path.join(subfolder_path, "radar", "iq"),
                    os.path.join(subfolder_path, "radar", "valid"),
                ]
            )
        # Camera required files
        if self.process_camera:
            required_files.extend(
                [
                    os.path.join(subfolder_path, "camera", "ts"),
                    os.path.join(subfolder_path, "_camera", "segment"),
                    os.path.join(subfolder_path, "_camera", "segment_i"),
                ]
            )
        missing_files = []
        for file_path in required_files:
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        return missing_files

    def process_sequence(self, sequence_name, subfolder_name):
        """
        Process a single sequence, saving all frames as large shards.

        New structure: /modality/sequence_name/data.npy
        """
        sequence_path = os.path.join(
            os.path.dirname(__file__), str(self.split), sequence_name
        )
        subfolder_path = os.path.join(sequence_path, subfolder_name)

        # Create sequence identifier (building.sequence format)
        sequence_id = f"{sequence_name}.{subfolder_name}"

        # Validate data integrity before processing
        missing_files = self._validate_subfolder_data(subfolder_path)
        if missing_files:
            self.logger.warning(
                f"Skipping {sequence_id} due to missing files: {missing_files}"
            )
            self.processing_stats["errors"].append(
                {
                    "sequence": sequence_name,
                    "subfolder": subfolder_name,
                    "error": f"Missing required files: {missing_files}",
                    "timestamp": datetime.now().isoformat(),
                }
            )
            return

        # Align timestamps
        timestamps = self.align_multi_modality_timestamps(subfolder_path)

        frame_count = len(timestamps["lidar_indices"])
        if frame_count == 0:
            self.logger.warning(f"No aligned frames found for {sequence_id}")
            return

        self.processing_stats["total_frames"] += frame_count
        self.logger.info(f"Processing {frame_count} aligned frames for {sequence_id}")
        print(f"Processing {frame_count} aligned frames for {sequence_id}...")

        # Prepare arguments for multiprocessing
        frame_args = []
        for index, (lidar_index, radar_index, camera_index) in enumerate(
            zip(
                timestamps["lidar_indices"],
                timestamps["radar_indices"],
                timestamps["camera_indices"],
            )
        ):
            frame_args.append(
                (
                    subfolder_path,
                    lidar_index,
                    radar_index,
                    camera_index,
                    index,
                    self.process_radar,
                    self.process_lidar,
                    self.process_camera,
                    self.lidar_max_depth,
                    self.lidar_output_size,
                    self.radar_use_doppler,
                )
            )

        # Process frames in parallel
        self.logger.info(
            f"Processing {frame_count} frames using {self.num_processes} processes"
        )

        with Pool(processes=self.num_processes) as pool:
            results = list(
                tqdm(
                    pool.imap(process_single_frame, frame_args),
                    total=frame_count,
                    desc=f"{sequence_id}",
                    unit="frame",
                )
            )

        # Determine array shapes from first successful result
        sample_result = None
        for result in results:
            if result["success"]:
                sample_result = result
                break

        if sample_result is None:
            self.logger.error(f"No successful frames for {sequence_id}")
            self.processing_stats["failed_frames"] += frame_count
            return

        # Pre-allocate arrays based on what we're processing
        arrays = {}

        if self.process_radar:
            radar_amp_shape = sample_result["radar_amp"].shape
            radar_phase_shape = sample_result["radar_phase"].shape
            arrays["radar_amp"] = np.zeros(
                (frame_count, *radar_amp_shape), dtype=np.float32
            )
            arrays["radar_phase"] = np.zeros(
                (frame_count, *radar_phase_shape), dtype=np.float32
            )

        if self.process_lidar:
            lidar_shape = sample_result["lidar"].shape
            arrays["lidar"] = np.zeros((frame_count, *lidar_shape), dtype=np.float32)

        if self.process_camera:
            camera_shape = sample_result["camera"].shape
            arrays["camera"] = np.zeros((frame_count, *camera_shape), dtype=np.uint8)

        # Collect results into arrays
        for result in results:
            if result["success"]:
                idx = result["index"]
                if self.process_radar:
                    arrays["radar_amp"][idx] = result["radar_amp"]
                    arrays["radar_phase"][idx] = result["radar_phase"]
                if self.process_lidar:
                    arrays["lidar"][idx] = result["lidar"]
                if self.process_camera:
                    arrays["camera"][idx] = result["camera"]
                self.processing_stats["successful_frames"] += 1
            else:
                self.processing_stats["failed_frames"] += 1
                error_msg = (
                    f"Frame {result['index']} processing failed: {result['error']}"
                )
                self.logger.error(error_msg)

        # Save arrays with new structure: /modality/sequence_name/
        if self.process_radar:
            radar_output_dir = os.path.join(self.output_dir, "radar", sequence_id)
            os.makedirs(radar_output_dir, exist_ok=True)
            np.save(
                os.path.join(radar_output_dir, "amplitude.npy"), arrays["radar_amp"]
            )
            np.save(os.path.join(radar_output_dir, "phase.npy"), arrays["radar_phase"])
            self.logger.info(
                f"Saved radar data: {arrays['radar_amp'].shape} to {radar_output_dir}"
            )

        if self.process_lidar:
            lidar_output_dir = os.path.join(self.output_dir, "lidar", sequence_id)
            os.makedirs(lidar_output_dir, exist_ok=True)
            np.save(os.path.join(lidar_output_dir, "depth.npy"), arrays["lidar"])
            self.logger.info(
                f"Saved lidar data: {arrays['lidar'].shape} to {lidar_output_dir}"
            )

        if self.process_camera:
            camera_output_dir = os.path.join(self.output_dir, "camera", sequence_id)
            os.makedirs(camera_output_dir, exist_ok=True)
            np.save(os.path.join(camera_output_dir, "segment.npy"), arrays["camera"])
            self.logger.info(
                f"Saved camera data: {arrays['camera'].shape} to {camera_output_dir}"
            )

        # Save metadata for this sequence
        metadata = {
            "sequence_id": sequence_id,
            "building": sequence_name,
            "sequence": subfolder_name,
            "n_frames": frame_count,
            "lidar_indices": timestamps["lidar_indices"],
            "radar_indices": timestamps["radar_indices"],
            "camera_indices": timestamps["camera_indices"],
            "processed_modalities": {
                "radar": self.process_radar,
                "lidar": self.process_lidar,
                "camera": self.process_camera,
            },
            "normalization": {},
            "version": "shard_v2_optimized",
        }

        if self.process_radar:
            metadata["radar_shapes"] = {
                "amplitude": list(arrays["radar_amp"].shape),
                "phase": list(arrays["radar_phase"].shape),
            }
            metadata["normalization"]["radar"] = {
                "amplitude": "raw (no normalization)",
                "phase": "normalized to [-1, 1] by dividing by pi",
            }

        if self.process_lidar:
            metadata["lidar_shape"] = list(arrays["lidar"].shape)
            metadata["normalization"]["lidar"] = {
                "depth": f"normalized to [0, 1] by dividing by {self.lidar_max_depth} mm",
                "output_size": self.lidar_output_size,
            }

        if self.process_camera:
            metadata["camera_shape"] = list(arrays["camera"].shape)
            metadata["normalization"]["camera"] = {
                "segment": "raw uint8 (no normalization)"
            }

        # Save metadata to each modality directory
        if self.process_radar:
            metadata_path = os.path.join(radar_output_dir, "metadata.json")
            atomic_json_save(metadata, metadata_path, logger=self.logger)
        if self.process_lidar:
            metadata_path = os.path.join(lidar_output_dir, "metadata.json")
            atomic_json_save(metadata, metadata_path, logger=self.logger)
        if self.process_camera:
            metadata_path = os.path.join(camera_output_dir, "metadata.json")
            atomic_json_save(metadata, metadata_path, logger=self.logger)

        self.logger.info(f"Completed processing {sequence_id}")
        print(f"✓ Completed {sequence_id}")

    def align_multi_modality_timestamps(self, subfolder_path, tolerance_ms=50.0):
        """Align timestamps across camera, lidar, and radar modalities"""
        # Build paths to timestamp files
        lidar_ts_path = os.path.join(subfolder_path, "lidar", "ts")
        radar_ts_path = os.path.join(subfolder_path, "radar", "ts")
        camera_ts_path = os.path.join(subfolder_path, "camera", "ts")
        radar_valid_path = os.path.join(subfolder_path, "radar", "valid")

        # Load timestamps (raw binary format with double precision)
        lidar_timestamps = np.fromfile(lidar_ts_path, dtype=np.float64)
        radar_timestamps = np.fromfile(radar_ts_path, dtype=np.float64)
        camera_timestamps = np.fromfile(camera_ts_path, dtype=np.float64)
        radar_valid = np.fromfile(radar_valid_path, dtype=np.uint8)

        # Convert tolerance to seconds
        tolerance_sec = tolerance_ms / 1000.0

        aligned_indices = {
            "lidar_indices": [],
            "radar_indices": [],
            "camera_indices": [],
        }

        # For each lidar timestamp, find closest radar and camera timestamps
        for lidar_idx, lidar_ts in enumerate(lidar_timestamps):
            # Find closest radar timestamp
            radar_diffs = np.abs(radar_timestamps - lidar_ts)
            radar_idx = np.argmin(radar_diffs)
            radar_diff = radar_diffs[radar_idx]

            # Find closest camera timestamp
            camera_diffs = np.abs(camera_timestamps - lidar_ts)
            camera_idx = np.argmin(camera_diffs)
            camera_diff = camera_diffs[camera_idx]

            # Check if all timestamps are within tolerance and radar is valid
            if (
                radar_diff <= tolerance_sec
                and camera_diff <= tolerance_sec
                and radar_valid[radar_idx]
            ):
                aligned_indices["lidar_indices"].append(lidar_idx)
                aligned_indices["radar_indices"].append(radar_idx)
                aligned_indices["camera_indices"].append(camera_idx)

        print(
            f"Aligned {len(aligned_indices['lidar_indices'])} frames out of {len(lidar_timestamps)} lidar frames"
        )
        print(f"Tolerance: {tolerance_ms}ms")

        return aligned_indices


def main():
    parser = argparse.ArgumentParser(
        description="Optimized IQ1M Processor - Process multi-modal sensor data with per-modality control"
    )

    parser.add_argument(
        "--split",
        type=str,
        default="indoor",
        help="Dataset split to process (default: indoor)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (default: processed_{split}_optimized)",
    )

    parser.add_argument(
        "--sequences",
        type=str,
        nargs="+",
        default=None,
        help="Specific sequences to process (e.g., baker hunt). If not specified, process all.",
    )

    parser.add_argument(
        "--num-processes",
        type=int,
        default=None,
        help="Number of parallel processes (default: min(cpu_count, 8))",
    )

    # Modality control
    parser.add_argument(
        "--no-radar",
        action="store_true",
        help="Skip radar processing",
    )

    parser.add_argument(
        "--no-lidar",
        action="store_true",
        help="Skip lidar processing",
    )

    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Skip camera processing",
    )

    # Lidar options
    parser.add_argument(
        "--lidar-max-depth",
        type=float,
        default=11200.0,
        help="Maximum depth for lidar normalization in mm (default: 11200.0)",
    )

    parser.add_argument(
        "--lidar-output-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("HEIGHT", "WIDTH"),
        help="Resize lidar depth to specified size (H W), e.g., --lidar-output-size 64 128",
    )

    # Radar options
    parser.add_argument(
        "--no-doppler",
        action="store_true",
        help="Skip doppler FFT in radar processing (use only first doppler frame)",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("IQ1M OPTIMIZED PROCESSOR")
    print("=" * 80)
    print(f"Split: {args.split}")
    print(f"Output: {args.output or f'processed_{args.split}_optimized'}")
    print(f"Modalities:")
    print(f"  - Radar: {not args.no_radar}")
    print(f"  - Lidar: {not args.no_lidar}")
    print(f"  - Camera: {not args.no_camera}")
    if not args.no_lidar:
        print(f"Lidar settings:")
        print(f"  - Max depth: {args.lidar_max_depth} mm")
        print(f"  - Output size: {args.lidar_output_size}")
    print("=" * 80)

    # Create processor instance
    processor = IQ1MProcessorOptimized(
        split=args.split,
        output_root=args.output,
        num_processes=args.num_processes,
        process_radar=not args.no_radar,
        process_lidar=not args.no_lidar,
        process_camera=not args.no_camera,
        lidar_max_depth=args.lidar_max_depth,
        lidar_output_size=(
            tuple(args.lidar_output_size) if args.lidar_output_size else None
        ),
    )

    # Process sequences
    if args.sequences:
        processor.process_specific_sequences(args.sequences)
    else:
        processor.process_all_sequences()

    print("\n" + "=" * 80)
    print("PROCESSING COMPLETED")
    print("=" * 80)
    print(f"📁 Output directory: {processor.output_dir}")
    print("\n✅ All processing completed!")


if __name__ == "__main__":
    main()
