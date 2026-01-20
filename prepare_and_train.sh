#!/bin/bash
#
# prepare_and_train.sh
# Master script to prepare dataset and train steganalysis models
# Following academic standards for security evaluation of steganography methods
#

set -e  # Exit on error

echo "=============================================="
echo "  Steganalysis Training Pipeline"
echo "  Academic Standard Implementation"
echo "=============================================="

# Configuration
PROJECT_DIR="/run/media/kar/Turbo/Map"
RAW_DATA_DIR="$PROJECT_DIR/data/raw/BOSSbase_1.01"
PROCESSED_DIR="$PROJECT_DIR/data/processed/BOSSbase_256"
STEGO_DIR="$PROJECT_DIR/data/stego/suniward_04"
PAYLOAD_RATE=0.4

cd "$PROJECT_DIR"

# Step 1: Resize images to 256x256
echo ""
echo "[Step 1/4] Resizing images to 256x256..."
echo "----------------------------------------------"
if [ -d "$PROCESSED_DIR" ] && [ "$(ls -A $PROCESSED_DIR 2>/dev/null)" ]; then
    echo "Processed images already exist in $PROCESSED_DIR"
    echo "Skipping resize step..."
else
    python scripts/resize_images.py \
        --input "$RAW_DATA_DIR" \
        --output "$PROCESSED_DIR" \
        --size 256
fi

# Verify
NUM_PROCESSED=$(ls "$PROCESSED_DIR"/*.png 2>/dev/null | wc -l)
echo "Processed images: $NUM_PROCESSED"

# Step 2: Generate S-UNIWARD stego images
echo ""
echo "[Step 2/4] Generating S-UNIWARD stego images (payload: $PAYLOAD_RATE bpp)..."
echo "----------------------------------------------"
if [ -d "$STEGO_DIR" ] && [ "$(ls -A $STEGO_DIR 2>/dev/null)" ]; then
    echo "Stego images already exist in $STEGO_DIR"
    echo "Skipping stego generation..."
else
    python scripts/generate_stego.py \
        --input "$PROCESSED_DIR" \
        --output "$STEGO_DIR" \
        --payload $PAYLOAD_RATE \
        --seed 42
fi

# Verify
NUM_STEGO=$(ls "$STEGO_DIR"/*.png 2>/dev/null | wc -l)
echo "Stego images: $NUM_STEGO"

# Step 3: Split dataset into train/val/test
echo ""
echo "[Step 3/4] Splitting dataset (70/15/15)..."
echo "----------------------------------------------"
if [ -d "$PROJECT_DIR/data/train/cover" ] && [ "$(ls -A $PROJECT_DIR/data/train/cover 2>/dev/null)" ]; then
    echo "Dataset splits already exist"
    echo "Skipping split step..."
else
    python scripts/split_dataset.py \
        --cover "$PROCESSED_DIR" \
        --stego "$STEGO_DIR" \
        --output "$PROJECT_DIR/data" \
        --seed 42
fi

# Verify splits
echo ""
echo "Dataset Statistics:"
echo "  Train Cover: $(ls $PROJECT_DIR/data/train/cover/*.png 2>/dev/null | wc -l)"
echo "  Train Stego: $(ls $PROJECT_DIR/data/train/stego/*.png 2>/dev/null | wc -l)"
echo "  Val Cover:   $(ls $PROJECT_DIR/data/val/cover/*.png 2>/dev/null | wc -l)"
echo "  Val Stego:   $(ls $PROJECT_DIR/data/val/stego/*.png 2>/dev/null | wc -l)"
echo "  Test Cover:  $(ls $PROJECT_DIR/data/test/cover/*.png 2>/dev/null | wc -l)"
echo "  Test Stego:  $(ls $PROJECT_DIR/data/test/stego/*.png 2>/dev/null | wc -l)"

# Step 4: Training
echo ""
echo "[Step 4/4] Ready to train models!"
echo "----------------------------------------------"
echo ""
echo "To train Y-Net:"
echo "  python yenet.py"
echo ""
echo "To train SRNet:"
echo "  python srnet.py"
echo ""
echo "To train Xu-Net:"
echo "  python xunet.py"
echo ""
echo "=============================================="
echo "  Pipeline Complete!"
echo "=============================================="
