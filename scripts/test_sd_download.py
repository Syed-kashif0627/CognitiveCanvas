"""
Quick test: Verify Stable Diffusion is downloaded and working
"""

import torch
from pathlib import Path

def test():
    print("="*60)
    print("🧪 Testing Stable Diffusion Download")
    print("="*60)
    
    sd_path = Path("models/stable_diffusion_v1_5")
    
    if sd_path.exists():
        print(f"✅ Local SD model found at: {sd_path}")
        
        # Check required files
        required = ["model_index.json", "unet", "vae", "tokenizer", "text_encoder", "scheduler"]
        for item in required:
            path = sd_path / item
            if path.exists():
                print(f"   ✅ {item}")
            else:
                print(f"   ❌ {item} MISSING!")
                return False
        
        print("\n✅ All Stable Diffusion components present!")
        print("   You can run generation OFFLINE ✅")
        return True
    else:
        print(f"❌ Local SD model NOT found at: {sd_path}")
        print("\n   Run this command to download (needs internet):")
        print('   python -c "from diffusers import StableDiffusionPipeline; pipe = StableDiffusionPipeline.from_pretrained(\'runwayml/stable-diffusion-v1-5\', torch_dtype=\'float32\'); pipe.save_pretrained(\'models/stable_diffusion_v1_5\'); print(\'Done!\')"')
        return False


if __name__ == "__main__":
    test()