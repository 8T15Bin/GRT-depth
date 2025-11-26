import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import json
from typing import Dict, List, Tuple


class IQ1MDataset(Dataset):
    """IQ1M dataset with memory-mapped loading for efficient data access."""

    def __init__(
        self,
        data_root: str,
        split_type: str = "train",
        skip: int = 1,
    ):
        self.data_root = data_root
        self.split_type = split_type
        self.skip = skip

        # Load split config
        split_config = self._load_split_config()

        # Get sequences for split
        sequences = self._get_sequences_for_split(split_config)

        # Load all sequence data as memory-mapped arrays
        self.sequence_data = self._load_sequence_data(sequences)

        # Build sample list with frame-level indexing
        self.samples = self._build_sample_list()

        print(
            f"Loaded {len(self.samples)} samples from {len(sequences)} sequences ({split_type} set)"
        )

    def _load_split_config(self) -> Dict:
        split_file = "./split.json"

        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Split configuration not found: {split_file}")

        with open(split_file, "r") as f:
            split_config = json.load(f)

        return split_config

    def _get_sequences_for_split(self, split_config: Dict) -> List[str]:
        if self.split_type == "test":
            # Use sequences specified in split.json
            return split_config.get("test", [])

        elif self.split_type in ["train", "val"]:
            # Get all available sequences from the optimized structure
            all_sequences = self._find_all_available_sequences_optimized()

            # Remove test sequences
            test_sequences = set(split_config.get("test", []))
            train_val_sequences = [s for s in all_sequences if s not in test_sequences]

            # For both train and val, use the SAME sequences
            # We will split frames within each sequence later
            return train_val_sequences

        else:
            raise ValueError(
                f"Invalid split_type: {self.split_type}. Must be 'train', 'val', or 'test'"
            )

    def _find_all_available_sequences_optimized(self) -> List[str]:
        """Find sequences in the new optimized structure: /modality/sequence_id/"""
        sequences = []

        # Check radar directory structure
        radar_dir = os.path.join(self.data_root, "radar")
        if not os.path.exists(radar_dir):
            print(f"Warning: Radar directory not found at {radar_dir}")
            return sequences

        # Each subdirectory is a sequence_id
        for seq_id in os.listdir(radar_dir):
            seq_path = os.path.join(radar_dir, seq_id)
            if os.path.isdir(seq_path):
                # Verify required files exist
                amp_path = os.path.join(seq_path, "amplitude.npy")
                phase_path = os.path.join(seq_path, "phase.npy")
                if os.path.exists(amp_path) and os.path.exists(phase_path):
                    sequences.append(seq_id)
                else:
                    print(f"Warning: Skipping incomplete sequence {seq_id}")

        return sorted(sequences)

    def _load_sequence_data(self, sequences: List[str]) -> Dict:
        """Load all sequence data as memory-mapped numpy arrays."""
        sequence_data = {}

        for seq_id in sequences:
            seq_info = {"sequence_id": seq_id}

            # Load radar data (always required)
            radar_dir = os.path.join(self.data_root, "radar", seq_id)
            amp_path = os.path.join(radar_dir, "amplitude.npy")
            phase_path = os.path.join(radar_dir, "phase.npy")

            try:
                seq_info["radar_amp"] = np.load(amp_path, mmap_mode="r")
                seq_info["radar_phase"] = np.load(phase_path, mmap_mode="r")
                seq_info["n_frames"] = seq_info["radar_amp"].shape[0]

                # Detect lidar data (optional)
                lidar_dir = os.path.join(self.data_root, "lidar", seq_id)
                lidar_path = os.path.join(lidar_dir, "depth.npy")
                if os.path.exists(lidar_path):
                    seq_info["lidar_depth"] = np.load(lidar_path, mmap_mode="r")

                sequence_data[seq_id] = seq_info

            except Exception as e:
                print(f"Warning: Failed to load sequence {seq_id}: {e}")
                continue

        print(f"Loaded data for {len(sequence_data)} sequences")
        return sequence_data

    def _build_sample_list(self) -> List[Dict]:
        """Build sample list with frame-level indexing."""
        samples = []

        for seq_id, seq_info in self.sequence_data.items():
            n_frames = seq_info["n_frames"]

            # For train/val splits, split frames within each sequence
            if self.split_type in ["train", "val"]:
                # Use first 90% for train, last 10% for val
                num_train_frames = int(0.9 * n_frames)
                if self.split_type == "train":
                    frame_indices = list(range(0, num_train_frames, self.skip))
                else:  # val
                    frame_indices = list(range(num_train_frames, n_frames, self.skip))
            else:
                # Test uses all frames
                frame_indices = list(range(n_frames))

            # Add samples
            for frame_idx in frame_indices:
                sample = {
                    "sequence": seq_id,
                    "frame_idx": frame_idx,
                }
                samples.append(sample)

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        seq_id = sample["sequence"]
        frame_idx = sample["frame_idx"]

        seq_info = self.sequence_data[seq_id]

        # Load data from memory-mapped arrays (copy to make writable)
        radar_amp = torch.from_numpy(seq_info["radar_amp"][frame_idx].copy()).float()
        radar_phase = torch.from_numpy(
            seq_info["radar_phase"][frame_idx].copy()
        ).float()
        lidar_depth = (
            torch.from_numpy(seq_info["lidar_depth"][frame_idx].copy()).float()
            if "lidar_depth" in seq_info
            else None
        )

        # Combine radar amplitude + phase as last dimension
        # radar_amp/phase shape: [64, 2, 8, 256] (doppler, elevation, azimuth, range)
        # Stack to get channels as last dimension: [64, 2, 8, 256, 2]
        radar_combined = torch.stack([radar_amp, radar_phase], dim=-1)

        # Permute to match GRT expected order: (doppler, azimuth, elevation, range, channels)
        # [64, 2, 8, 256, 2] -> [64, 8, 2, 256, 2]
        radar_combined = radar_combined.permute(0, 2, 1, 3, 4)

        # Single channel depth map
        if lidar_depth is not None:
            lidar_depth = lidar_depth.unsqueeze(0)  # (1, H, W) - single channel

        result = {
            "radar_spectrum": radar_combined,  # [64, 8, 2, 256, 2] (doppler, azimuth, elevation, range, channels)
            "lidar_depth": lidar_depth,  # [1, H, W] (single channel) - for image reconstruction
            "sequence": sample["sequence"],
            "frame_idx": sample["frame_idx"],
        }

        return result


def create_dataloaders(
    data_root: str,
    batch_size: int = 8,
    num_workers: int = 0,
    skip: int = 1,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        data_root: Path to processed_indoor_optimized directory
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes
        skip: Step size for sampling frames in train/val splits (default: 1 for continuous)

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = IQ1MDataset(
        data_root=data_root,
        split_type="train",
        skip=skip,
    )

    val_dataset = IQ1MDataset(
        data_root=data_root,
        split_type="val",
        skip=skip,
    )

    test_dataset = IQ1MDataset(
        data_root=data_root,
        split_type="test",
    )

    # Create DataLoaders
    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": True if num_workers > 0 else False,
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **common_kwargs)

    val_loader = DataLoader(val_dataset, shuffle=True, **common_kwargs)

    test_loader = DataLoader(test_dataset, shuffle=True, **common_kwargs)

    return train_loader, val_loader, test_loader


def test_dataloader():
    """Test the dataloader."""
    print("=== Testing IQ1M Dataloader ===")

    # Test with optimized data structure
    data_root = os.path.join(
        os.path.dirname(__file__), ".", "processed_indoor_optimized"
    )

    if not os.path.exists(data_root):
        print(f"Warning: Data directory not found at {data_root}")
        print("Please run processor_optimized.py first to generate the data structure.")
        return

    # Create datasets
    print("\n--- Testing Train Split ---")
    train_dataset = IQ1MDataset(
        data_root=data_root,
        split_type="train",
    )

    print("\n--- Testing Validation Split ---")
    val_dataset = IQ1MDataset(
        data_root=data_root,
        split_type="val",
    )

    print("\n--- Testing Test Split ---")
    test_dataset = IQ1MDataset(
        data_root=data_root,
        split_type="test",
    )

    print(f"\n--- Dataset Sizes ---")
    print(f"Train: {len(train_dataset)} samples")
    print(f"Val: {len(val_dataset)} samples")
    print(f"Test: {len(test_dataset)} samples")

    if len(train_dataset) > 0:
        # Test single sample
        sample = train_dataset[0]
        print(f"\n--- Sample from Train Set ---")
        print(f"Sample keys: {sample.keys()}")
        print(f"Radar spectrum shape: {sample['radar_spectrum'].shape}")
        if sample["lidar_depth"] is not None:
            print(f"Lidar depth shape: {sample['lidar_depth'].shape}")
        print(f"Sequence: {sample['sequence']}")
        print(f"Frame index: {sample['frame_idx']}")

        # Test dataloader
        dataloader = DataLoader(train_dataset, batch_size=2, shuffle=False)

        for batch_idx, batch in enumerate(dataloader):
            print(f"\n--- Batch {batch_idx} ---")
            print(f"Radar spectrum batch shape: {batch['radar_spectrum'].shape}")
            print(
                f"Radar amplitude min: {torch.sqrt(batch['radar_spectrum'][..., 0].min()*1e-6)}"
            )
            print(
                f"Radar amplitude max: {torch.sqrt(batch['radar_spectrum'][..., 0].max()*1e-6)}"
            )
            print(
                f"Radar phase min: {batch['radar_spectrum'][..., 1].min() * torch.pi}"
            )
            print(
                f"Radar phase max: {batch['radar_spectrum'][..., 1].max() * torch.pi}"
            )

            if batch["lidar_depth"][0] is not None:
                print(f"Lidar depth batch shape: {batch['lidar_depth'].shape}")
            break  # Only test first batch

    print("\n[SUCCESS] Dataloader test completed!")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "--show-sequences":
            # Debug mode: show all available sequences
            def print_available_sequences(data_root: str):
                print(f"Available sequences ({data_root}):")
                radar_dir = os.path.join(data_root, "radar")
                if os.path.exists(radar_dir):
                    for seq_id in os.listdir(radar_dir):
                        seq_path = os.path.join(radar_dir, seq_id)
                        if os.path.isdir(seq_path):
                            print(f"  - {seq_id}")
                else:
                    print(f"  Radar directory not found: {radar_dir}")

            data_root = os.path.join(
                os.path.dirname(__file__), ".", "processed_indoor_optimized"
            )
            print_available_sequences(data_root)

        elif sys.argv[1] == "--test-skip":
            # Test skip parameter
            skip_value = int(sys.argv[2]) if len(sys.argv) > 2 else 2

            data_root = os.path.join(
                os.path.dirname(__file__), ".", "processed_indoor_optimized"
            )

            if not os.path.exists(data_root):
                print(f"Warning: Data directory not found at {data_root}")
                print(
                    "Please run processor_optimized.py first to generate the data structure."
                )
            else:
                print(f"=== Testing Skip Parameter (skip={skip_value}) ===\n")

                # Create datasets with skip
                train_dataset = IQ1MDataset(
                    data_root=data_root,
                    split_type="train",
                    skip=skip_value,
                )

                val_dataset = IQ1MDataset(
                    data_root=data_root,
                    split_type="val",
                    skip=skip_value,
                )

                # Create baseline datasets (skip=1)
                train_dataset_baseline = IQ1MDataset(
                    data_root=data_root,
                    split_type="train",
                    skip=1,
                )

                val_dataset_baseline = IQ1MDataset(
                    data_root=data_root,
                    split_type="val",
                    skip=1,
                )

                print(f"Train dataset sizes:")
                print(f"  - skip=1: {len(train_dataset_baseline)} samples")
                print(f"  - skip={skip_value}: {len(train_dataset)} samples")
                print(
                    f"  - Reduction: {len(train_dataset_baseline) - len(train_dataset)} samples ({(1 - len(train_dataset)/len(train_dataset_baseline))*100:.1f}%)"
                )

                print(f"\nVal dataset sizes:")
                print(f"  - skip=1: {len(val_dataset_baseline)} samples")
                print(f"  - skip={skip_value}: {len(val_dataset)} samples")
                print(
                    f"  - Reduction: {len(val_dataset_baseline) - len(val_dataset)} samples ({(1 - len(val_dataset)/len(val_dataset_baseline))*100:.1f}%)"
                )

                # Show sample frame indices from first sequence
                if len(train_dataset) > 0:
                    print(
                        f"\nSample frame indices from first sequence (train split, skip={skip_value}):"
                    )
                    first_seq = train_dataset.samples[0]["sequence"]
                    seq_samples = [
                        s["frame_idx"]
                        for s in train_dataset.samples
                        if s["sequence"] == first_seq
                    ][:10]
                    print(f"  First 10 frames: {seq_samples}")

                print("\n[SUCCESS] Skip parameter test completed!")

        else:
            print("Unknown argument.")
            print("Usage:")
            print("  python dataloader.py                    # Run default tests")
            print(
                "  python dataloader.py --show-sequences   # Show all available sequences"
            )
            print(
                "  python dataloader.py --test-skip [N]    # Test skip parameter (default N=2)"
            )
    else:
        # Test dataloader
        test_dataloader()
