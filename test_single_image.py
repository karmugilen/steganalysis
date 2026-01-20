"""
Test a single image with trained steganalysis models (YeNet, XuNet, SRNet)
Academic-style output: Shows P(Stego) - probability of being stego
  - 50% = Random guessing (detector can't distinguish)
  - >50% = More likely stego
  - <50% = More likely cover
"""
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import sys

# Import models
from models.YeNet import Model as YeNet
from models.XuNet import XuNet
from models.SRNet import Model as SRNet

def load_image(image_path):
    """Load and preprocess image for model input - matching training preprocessing"""
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 255.0),  # Scale to [0, 255] like training!
    ])
    image = Image.open(image_path)
    image = transform(image).unsqueeze(0)  # Add batch dimension
    return image

def get_interpretation(p_stego):
    """Get interpretation based on P(Stego)"""
    if p_stego > 55:
        return "STEGO"
    elif p_stego < 45:
        return "COVER"
    else:
        return "UNCERTAIN"

def test_image(image_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\nTesting: {image_path}")
    print("=" * 70)
    print(f"{'Model':<10} {'P(Stego)':<12} {'Interpretation':<15} {'Note'}")
    print("-" * 70)
    
    # Load image with proper preprocessing
    image = load_image(image_path).to(device)
    
    results = []
    
    # Test with YeNet
    try:
        yenet = YeNet().to(device)
        yenet.load_state_dict(torch.load('checkpoints/YeNet/best_model.pt', map_location=device, weights_only=True))
        yenet.eval()
        with torch.no_grad():
            output = yenet(image)
            probs = F.softmax(output, dim=1)
            p_stego = probs[0][1].item() * 100  # Probability of stego class
            interp = get_interpretation(p_stego)
            note = "" if 45 <= p_stego <= 55 else ""
            if p_stego > 55:
                note = "Likely contains hidden data"
            elif p_stego < 45:
                note = "Likely clean/original"
            else:
                note = "Cannot distinguish (≈random)"
            print(f"{'YeNet':<10} {p_stego:>6.2f}%      {interp:<15} {note}")
            results.append(p_stego)
    except Exception as e:
        print(f"{'YeNet':<10} Error: {e}")
    
    # Test with XuNet
    try:
        xunet = XuNet().to(device)
        xunet.load_state_dict(torch.load('checkpoints/XuNet/best_model.pt', map_location=device, weights_only=True))
        xunet.eval()
        with torch.no_grad():
            output = xunet(image)
            probs = F.softmax(output, dim=1)
            p_stego = probs[0][1].item() * 100
            interp = get_interpretation(p_stego)
            if p_stego > 55:
                note = "Likely contains hidden data"
            elif p_stego < 45:
                note = "Likely clean/original"
            else:
                note = "Cannot distinguish (≈random)"
            print(f"{'XuNet':<10} {p_stego:>6.2f}%      {interp:<15} {note}")
            results.append(p_stego)
    except Exception as e:
        print(f"{'XuNet':<10} Error: {e}")
    
    # Test with SRNet
    try:
        srnet = SRNet().to(device)
        srnet.load_state_dict(torch.load('checkpoints/SRNet/best_model.pt', map_location=device, weights_only=True))
        srnet.eval()
        with torch.no_grad():
            output = srnet(image)
            probs = F.softmax(output, dim=1)
            p_stego = probs[0][1].item() * 100
            interp = get_interpretation(p_stego)
            if p_stego > 55:
                note = "Likely contains hidden data"
            elif p_stego < 45:
                note = "Likely clean/original"
            else:
                note = "Cannot distinguish (≈random)"
            print(f"{'SRNet':<10} {p_stego:>6.2f}%      {interp:<15} {note}")
            results.append(p_stego)
    except Exception as e:
        print(f"{'SRNet':<10} Error: {e}")
    
    print("-" * 70)
    
    # Average P(Stego)
    if results:
        avg_p_stego = sum(results) / len(results)
        avg_interp = get_interpretation(avg_p_stego)
        print(f"{'AVERAGE':<10} {avg_p_stego:>6.2f}%      {avg_interp:<15}")
        
        # Final verdict explanation
        print("\n" + "=" * 70)
        if avg_p_stego > 55:
            print(f"VERDICT: High probability of STEGO ({avg_p_stego:.1f}% > 50%)")
        elif avg_p_stego < 45:
            print(f"VERDICT: High probability of COVER ({avg_p_stego:.1f}% < 50%)")
        else:
            print(f"VERDICT: UNCERTAIN - Detection rate near random ({avg_p_stego:.1f}% ≈ 50%)")
            print("         This suggests good steganographic security!")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_image(sys.argv[1])
    else:
        print("Usage: python test_single_image.py <image_path>")
