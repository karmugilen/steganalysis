"""
split_dataset.py
Split cover and stego images into train/val/test sets (70/15/15)
Following standard academic practice for steganalysis experiments
"""
import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm
import argparse


def split_dataset(
    cover_dir: str,
    stego_dir: str,
    output_base: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    Split cover and stego images into train/val/test sets.
    Ensures same images are used for cover-stego pairs.
    """
    random.seed(seed)
    
    cover_path = Path(cover_dir)
    stego_path = Path(stego_dir)
    output_path = Path(output_base)
    
    # Get sorted list of images (ensures pairing)
    cover_images = sorted(list(cover_path.glob("*.png")))
    stego_images = sorted(list(stego_path.glob("*.png")))
    
    print(f"Found {len(cover_images)} cover images")
    print(f"Found {len(stego_images)} stego images")
    
    # Verify counts match
    assert len(cover_images) == len(stego_images), \
        f"Cover ({len(cover_images)}) and stego ({len(stego_images)}) counts must match!"
    
    n_total = len(cover_images)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    
    print(f"\nSplit: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Create indices and shuffle
    indices = list(range(n_total))
    random.shuffle(indices)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    # Create output directories
    splits = {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices
    }
    
    for split_name, split_indices in splits.items():
        # Create directories
        cover_out = output_path / split_name / "cover"
        stego_out = output_path / split_name / "stego"
        cover_out.mkdir(parents=True, exist_ok=True)
        stego_out.mkdir(parents=True, exist_ok=True)
        
        print(f"\nCreating {split_name} split ({len(split_indices)} pairs)...")
        
        for idx in tqdm(split_indices, desc=split_name):
            # Copy cover
            src_cover = cover_images[idx]
            dst_cover = cover_out / src_cover.name
            shutil.copy2(src_cover, dst_cover)
            
            # Copy stego (same filename)
            src_stego = stego_path / src_cover.name
            if src_stego.exists():
                dst_stego = stego_out / src_cover.name
                shutil.copy2(src_stego, dst_stego)
            else:
                print(f"Warning: No stego match for {src_cover.name}")
    
    print("\n" + "="*50)
    print("Dataset split complete!")
    print("="*50)
    for split_name in ['train', 'val', 'test']:
        cover_count = len(list((output_path / split_name / "cover").glob("*.png")))
        stego_count = len(list((output_path / split_name / "stego").glob("*.png")))
        print(f"{split_name}: {cover_count} cover, {stego_count} stego")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset for steganalysis training")
    parser.add_argument("--cover", type=str, default="./data/processed/BOSSbase_256",
                        help="Directory containing cover images")
    parser.add_argument("--stego", type=str, default="./data/stego/suniward_04",
                        help="Directory containing stego images")
    parser.add_argument("--output", type=str, default="./data",
                        help="Output base directory")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    split_dataset(
        cover_dir=args.cover,
        stego_dir=args.stego,
        output_base=args.output,
        seed=args.seed
    )
