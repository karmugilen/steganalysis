"""
config.py
Configuration for steganalysis model training
EXACT HYPERPARAMETERS FROM ORIGINAL PAPERS - FOR ACADEMIC INTEGRITY

References:
- Y-Net: Ye et al., "Deep Learning Hierarchical Representations for Image Steganalysis"
- Xu-Net: Xu et al., "Structural Design of CNNs for Steganalysis"  
- SRNet: Boroumand et al., "Deep Residual Network for Steganalysis"
"""

# ============================================================
# MODE CONFIGURATION
# ============================================================
mode = 'train'  # 'train' or 'test'

# ============================================================
# Y-NET HYPERPARAMETERS (Ye et al., 2017)
# ============================================================
yenet_config = {
    'optimizer': 'adadelta',  # Original paper uses Adadelta
    'lr': 0.4,                # Paper: initial LR = 0.4 (Adadelta adapts this)
    'rho': 0.95,              # Paper: momentum = 0.95
    'weight_decay': 5e-4,     # Paper: 5×10⁻⁴
    'batch_size': 16,         # Paper: 32 images = 16 cover-stego pairs
    'epochs': 100,            # Paper: 100+ epochs until convergence
}

# ============================================================
# XU-NET HYPERPARAMETERS (Xu et al., 2016)
# ============================================================
xunet_config = {
    'optimizer': 'adam',
    'lr': 5e-4,               # Paper: 5×10⁻⁴
    'lr_decay': 0.91,         # Paper: decay by 0.91 every 1000 batches
    'lr_decay_step': 1000,    # batches
    'weight_decay': 1e-5,     # Paper: L2 = 1×10⁻⁵
    'batch_size': 16,         # Paper: 16 pairs
    'epochs': 200,            # Until convergence (~400 max)
}

# ============================================================
# SRNET HYPERPARAMETERS (Boroumand et al., 2019)
# ============================================================
srnet_config = {
    'optimizer': 'adamax',    # Paper uses Adamax
    'lr': 1e-3,               # Paper: 1×10⁻³
    'weight_decay': 0,        # Not specified, use 0
    'batch_size': 16,         # Paper: 16 cover-stego pairs
    'epochs': 200,            # Paper trains for ~200k iterations
}

# ============================================================
# SHARED SETTINGS (compatible with existing training scripts)
# ============================================================
# These are read by the training scripts
epochs = 200                 # Maximum epochs
lr = 0.4                     # Will be overridden per model
weight_decay = 5e-4          # Will be overridden per model
gamma = 0.1                  # LR decay factor (for step scheduler)
weight_decay_step = 80       # LR decay step

# Batch sizes (reduced for RTX 3050 ~4GB VRAM)
# Original papers use 16 pairs, but may need 8 for smaller GPU
train_batch_size = 16        # 16 pairs = 32 images
val_batch_size = 16
test_batch_size = 16

# ============================================================
# CHECKPOINT SETTINGS
# ============================================================
save_freq = 10               # Save checkpoint every N epochs
val_freq = 1                 # Validate every epoch
strat_save_epoch = 1         # Start saving from epoch 1

# ============================================================
# DATA DIRECTORIES
# ============================================================
train_data_dir = './data/train'
val_data_dir = './data/val'
test_data_dir = './data/test'

# ============================================================
# IMAGE SETTINGS
# ============================================================
stego_img_height = 256       # 256×256 (standard)
stego_img_channel = 1        # Grayscale

# ============================================================
# PRE-TRAINED MODEL PATHS
# ============================================================
pre_trained_srnet_path = 'checkpoints/SRNet/best_model.pt'
pre_trained_yenet_path = 'checkpoints/YeNet/best_model.pt'
pre_trained_xunet_path = 'checkpoints/XuNet/best_model.pt'
pre_trained_stegnet_path = 'checkpoints/StegNet/best_model.pt'
pre_trained_siastegnet_path = 'checkpoints/SiaStegNet/best_model.pt'
pre_trained_zhunet_path = 'checkpoints/ZhuNet/best_model.pt'

# ============================================================
# EXPECTED RESULTS (from papers, for verification)
# ============================================================
# S-UNIWARD 0.4 bpp on BOSSbase 256×256:
#   Y-Net:  80-85%
#   Xu-Net: 82-87%
#   SRNet:  85-90%
