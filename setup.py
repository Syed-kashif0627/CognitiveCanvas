"""
CognitiveCanvas Setup Script
Run this to set up your environment
"""

import subprocess
import sys
import os
from pathlib import Path

def print_banner():
    print("""
╔════════════════════════════════════════════════════════════════╗
║                                                                ║
║           🧠 CognitiveCanvas Project Setup 🖼️                  ║
║                                                                ║
║   Reconstructing Visual Stimuli from EEG Signals using        ║
║              Latent Diffusion Models                           ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
""")

def check_python_version():
    """Check if Python version is 3.8 or higher"""
    print("\n[1/5] Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
    return True

def create_virtual_environment():
    """Create virtual environment"""
    print("\n[2/5] Creating virtual environment...")
    
    if Path("venv").exists():
        print("⚠️  Virtual environment already exists. Skipping...")
        return True
    
    try:
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✅ Virtual environment created: venv/")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False

def get_pip_command():
    """Get the correct pip command based on OS"""
    if sys.platform == "win32":
        return os.path.join("venv", "Scripts", "pip.exe")
    else:
        return os.path.join("venv", "bin", "pip")

def install_dependencies():
    """Install Python dependencies"""
    print("\n[3/5] Installing dependencies...")
    print("⏳ This may take several minutes...")
    
    pip_cmd = get_pip_command()
    
    try:
        # Upgrade pip
        subprocess.run([pip_cmd, "install", "--upgrade", "pip"], check=True)
        
        # Install requirements
        subprocess.run([pip_cmd, "install", "-r", "requirements.txt"], check=True)
        
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        print("\n💡 Try manually:")
        print(f"   {pip_cmd} install -r requirements.txt")
        return False

def verify_installation():
    """Verify key packages are installed"""
    print("\n[4/5] Verifying installation...")
    
    python_cmd = sys.executable if not Path("venv").exists() else (
        os.path.join("venv", "Scripts", "python.exe") if sys.platform == "win32" 
        else os.path.join("venv", "bin", "python")
    )
    
    packages = ["torch", "numpy", "mne", "diffusers", "transformers"]
    
    for package in packages:
        try:
            result = subprocess.run(
                [python_cmd, "-c", f"import {package}; print({package}.__version__)"],
                capture_output=True,
                text=True,
                check=True
            )
            version = result.stdout.strip()
            print(f"✅ {package}: {version}")
        except subprocess.CalledProcessError:
            print(f"❌ {package}: Not found")
            return False
    
    return True

def display_next_steps():
    """Display next steps for the user"""
    print("\n[5/5] Setup Complete! 🎉")
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    
    if sys.platform == "win32":
        activate_cmd = ".\\venv\\Scripts\\activate"
    else:
        activate_cmd = "source venv/bin/activate"
    
    print(f"""
1. Activate virtual environment:
   {activate_cmd}

2. Download dataset:
   python data/DOWNLOAD_GUIDE.py --generate
   (This creates synthetic data for testing)

3. Test the setup:
   cd notebooks
   python 01_quick_start.py

4. Start development:
   - Phase 1: Data preprocessing
   - Phase 2: Train EEG encoder
   - Phase 3: Train image decoder
   - Phase 4: Full reconstruction pipeline

5. Check documentation:
   - README.md: Project overview
   - configs/config.yaml: Configuration settings
   - data/DOWNLOAD_GUIDE.py: Dataset information

═══════════════════════════════════════════════════════════════
                     RESOURCES
═══════════════════════════════════════════════════════════════

📚 Documentation:
   - Project README: README.md
   - Configuration: configs/config.yaml

🔧 Key Scripts:
   - Preprocessing: src/preprocessing/eeg_preprocessor.py
   - Model: src/models/encoders/eegnet.py
   - Training: src/training/train_encoder.py

📊 Notebooks:
   - Quick Start: notebooks/01_quick_start.py

═══════════════════════════════════════════════════════════════
                  Good luck with your MTech! 🎓
═══════════════════════════════════════════════════════════════
""")

def main():
    """Main setup function"""
    print_banner()
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create virtual environment
    if not create_virtual_environment():
        print("\n⚠️  Continuing without virtual environment...")
    
    # Install dependencies
    if not install_dependencies():
        print("\n⚠️  Please install dependencies manually")
        sys.exit(1)
    
    # Verify installation
    if not verify_installation():
        print("\n⚠️  Some packages may not be installed correctly")
    
    # Display next steps
    display_next_steps()

if __name__ == "__main__":
    main()
