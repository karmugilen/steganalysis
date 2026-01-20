"""
resize_images.py
Resize BOSSbase images from 512x512 to 256x256
Following standard academic practice for Y-Net, Xu-Net, SRNet training
"""
import os
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import argparse


def resize_images(input_dir: str, output_dir: str, size: tuple = (256, 256)):
    """Resize all images in input_dir and save to output_dir."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Support PGM, PNG, JPG
    extensions = ['*.pgm', '*.png', '*.jpg', '*.jpeg', '*.PGM', '*.PNG']
    images = []
    for ext in extensions:
        images.extend(input_path.glob(ext))
    
    print(f"Found {len(images)} images in {input_dir}")
    
    for img_path in tqdm(images, desc="Resizing"):
        img = Image.open(img_path).convert('L')  # Convert to Grayscale
        img_resized = img.resize(size, Image.Resampling.LANCZOS)
        
        # Save as PNG for consistency
        output_file = output_path / f"{img_path.stem}.png"
        img_resized.save(output_file)
    
    print(f"Saved {len(images)} images to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resize images for steganalysis training")
    parser.add_argument("--input", type=str, default="./data/raw/BOSSbase_1.01",
                        help="Input directory containing original images")
    parser.add_argument("--output", type=str, default="./data/processed/BOSSbase_256",
                        help="Output directory for resized images")
    parser.add_argument("--size", type=int, default=256,
                        help="Target size (images will be size x size)")
    
    args = parser.parse_args()
    
    resize_images(
        input_dir=args.input,
        output_dir=args.output,
        size=(args.size, args.size)
    )
