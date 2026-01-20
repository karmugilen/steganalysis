"""
generate_stego.py
Generate stego images using S-UNIWARD algorithm with parallel processing
Uses all CPU cores for maximum speed
"""
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import argparse
from scipy.ndimage import convolve
import multiprocessing as mp
from functools import partial
import warnings
warnings.filterwarnings('ignore')


def compute_cost_map(image: np.ndarray) -> np.ndarray:
    """
    Compute S-UNIWARD embedding cost map.
    Uses directional filters to identify complex texture regions.
    """
    # S-UNIWARD uses 3 directional filters
    filters = [
        np.array([[-1, 2, -1]]),  # Horizontal
        np.array([[-1], [2], [-1]]),  # Vertical
        np.array([[-1, 0, 0], [0, 2, 0], [0, 0, -1]]) / np.sqrt(2),  # Diagonal
    ]
    
    sigma = 1e-10  # Regularization term
    
    # Compute cost as sum of inverse residuals
    cost = np.zeros_like(image, dtype=np.float64)
    
    for f in filters:
        residual = np.abs(convolve(image.astype(np.float64), f, mode='reflect'))
        cost += 1.0 / (residual + sigma)
    
    return cost


def embed_message(image: np.ndarray, payload_rate: float, seed: int = None) -> np.ndarray:
    """
    Embed random message using S-UNIWARD-like embedding.
    Optimized for speed with vectorized operations.
    """
    rng = np.random.RandomState(seed)
    
    h, w = image.shape
    n_pixels = h * w
    n_changes = int(n_pixels * payload_rate)
    
    # Compute embedding cost
    cost = compute_cost_map(image)
    
    # Lower cost = higher probability of embedding
    prob = 1.0 / (cost + 1e-10)
    prob_flat = prob.flatten()
    prob_flat = prob_flat / prob_flat.sum()  # Normalize
    
    # Sample pixels to modify (weighted by inverse cost)
    change_indices = rng.choice(
        n_pixels,
        size=n_changes,
        replace=False,
        p=prob_flat
    )
    
    # Create stego image with vectorized operations
    stego = image.copy().astype(np.int16).flatten()
    
    # Generate all changes at once
    changes = rng.choice([-1, 1], size=n_changes)
    stego[change_indices] += changes
    
    # Clip to valid range
    stego = np.clip(stego, 0, 255).reshape(h, w).astype(np.uint8)
    
    return stego


def process_single_image(args):
    """Process a single image - used for parallel processing."""
    img_path, output_dir, payload_rate, seed = args
    
    try:
        # Load image
        img = Image.open(img_path).convert('L')
        img_array = np.array(img)
        
        # Generate stego
        stego_array = embed_message(img_array, payload_rate, seed=seed)
        
        # Save stego image
        stego_img = Image.fromarray(stego_array)
        output_file = output_dir / f"{img_path.stem}.png"
        stego_img.save(output_file)
        
        return True
    except Exception as e:
        return False


def generate_stego_images_parallel(
    input_dir: str,
    output_dir: str,
    payload_rate: float = 0.4,
    seed: int = 42,
    num_workers: int = None
):
    """Generate stego images using all CPU cores."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    extensions = ['*.png', '*.pgm', '*.jpg', '*.PNG', '*.PGM']
    images = []
    for ext in extensions:
        images.extend(input_path.glob(ext))
    images = sorted(images)
    
    # Determine number of workers
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    print(f"Found {len(images)} images")
    print(f"Payload rate: {payload_rate} bpp")
    print(f"Output directory: {output_dir}")
    print(f"Using {num_workers} CPU cores for parallel processing")
    
    # Check if some images already exist (resume capability)
    existing = set(p.stem for p in output_path.glob("*.png"))
    to_process = [(img, output_path, payload_rate, seed + i) 
                  for i, img in enumerate(images) 
                  if img.stem not in existing]
    
    if len(existing) > 0:
        print(f"Found {len(existing)} existing images, processing remaining {len(to_process)}")
    
    if len(to_process) == 0:
        print("All images already processed!")
        return
    
    # Process in parallel with progress bar
    with mp.Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_single_image, to_process),
            total=len(to_process),
            desc="Generating stego"
        ))
    
    success_count = sum(results)
    print(f"\nGenerated {success_count}/{len(to_process)} stego images in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate S-UNIWARD stego images (parallel)")
    parser.add_argument("--input", type=str, default="./data/processed/BOSSbase_256",
                        help="Input directory containing cover images")
    parser.add_argument("--output", type=str, default="./data/stego/suniward_04",
                        help="Output directory for stego images")
    parser.add_argument("--payload", type=float, default=0.4,
                        help="Payload rate in bits per pixel")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of worker processes (default: all CPU cores)")
    
    args = parser.parse_args()
    
    generate_stego_images_parallel(
        input_dir=args.input,
        output_dir=args.output,
        payload_rate=args.payload,
        seed=args.seed,
        num_workers=args.workers
    )
