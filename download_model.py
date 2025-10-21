"""
Qwen2.5-7B-Instruct Model Download Script

This script downloads the Qwen2.5-7B-Instruct model from Hugging Face
for local fine-tuning, with proper authentication setup.
"""

import os
from pathlib import Path
from huggingface_hub import HfApi, HfFolder, snapshot_download,hf_hub_download, login
import wandb

# ----------------------------
# Configuration
# ----------------------------
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_MODEL_PATH = "./models/Qwen2.5-7B-Instruct"
WANDB_PROJECT = "Qwen2.5-FineTune"

# ----------------------------
# Authentication Setup
# ----------------------------
def setup_authentication():
    """
    Setup HuggingFace and Weights & Biases authentication.
    Reads tokens from environment variables.
    """
    # HuggingFace Authentication
    try:
        HF_TOKEN = os.environ.get('HF_TOKEN')
        HfFolder.save_token(HF_TOKEN)
        login(token=HF_TOKEN)
        print("✓ Successfully logged in to HuggingFace Hub")
    except Exception as e:
        print(f"⚠ HuggingFace login failed: {e} Check if HF_TOKEN is set correctly.")
        return False

    # Weights & Biases Authentication
    try:
        WANDB_API_KEY = os.environ.get('WANDB_API_KEY')
        wandb.login(key=WANDB_API_KEY)
        print("✓ Successfully logged in to Weights & Biases")
    except Exception as e:
        print(f"⚠ W&B login failed: {e}, Check if WANDB_API_KEY is set correctly.")
        return False

    return True



def download_model(model_name: str, local_path: str):
    """
    Download model from HuggingFace Hub to local directory.
    
    Args:
        model_name: HuggingFace model repository ID
        local_path: Local directory path to save the model
    """
    try:
        print(f"\n{'='*60}")
        print(f"Downloading model: {model_name}")
        print(f"Target directory: {local_path}")
        print(f"{'='*60}\n")

        # Create local directory if it doesn't exist
        Path(local_path).mkdir(parents=True, exist_ok=True)

        # Download the entire model repository
        # This includes model weights, tokenizer, config, etc.
        snapshot_download(
            repo_id=model_name,
            local_dir=local_path,
            local_dir_use_symlinks=False,  # Create actual copies instead of symlinks
            resume_download=True,  # Resume if download was interrupted
            ignore_patterns=["*.msgpack", "*.h5", "*.ot"],  # Skip unnecessary files
        )

        print(f"\n✓ Successfully downloaded {model_name} to {local_path}")
        print(f"\nModel files:")
        for file in Path(local_path).rglob("*"):
            if file.is_file():
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"  - {file.name} ({size_mb:.2f} MB)")

        return True

    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("\nTroubleshooting tips:")
        print("1. Check your internet connection")
        print("2. Verify your HuggingFace token has access to the model")
        print("3. Ensure you have enough disk space (~15GB for Qwen2.5-7B)")
        print("4. Check if the model name is correct")
        return False


def verify_model_files(local_path: str):
    """
    Verify that essential model files are present.
    
    Args:
        local_path: Local directory path where model is saved
    """
    essential_files = [
        "config.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",  # or pytorch_model.bin
    ]

    print(f"\nVerifying model files in {local_path}...")
    all_present = True

    for file_name in essential_files:
        file_path = Path(local_path) / file_name
        if file_path.exists():
            print(f"  ✓ {file_name}")
        else:
            print(f"  ✗ {file_name} (missing)")
            all_present = False

    if all_present:
        print("\n✓ All essential files are present")
    else:
        print("\n⚠ Some files are missing. Download may be incomplete.")

    return all_present


def main():
    """Main execution function"""
    print("="*60)
    print("Qwen2.5-7B-Instruct Model Download Script")
    print("="*60)

    # Step 1: Setup authentication
    print("\n[Step 1/3] Setting up authentication...")
    if not setup_authentication():
        print("\n⚠ Warning: Authentication setup incomplete.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            return

    # Step 2: Download model
    print("\n[Step 2/3] Downloading model...")
    print("⏳ This may take a while depending on your internet speed...")
    success = download_model(MODEL_NAME, LOCAL_MODEL_PATH)

    if not success:
        print("\nDownload failed. Please check the error messages above.")
        return

    # Step 3: Verify download
    print("\n[Step 3/3] Verifying downloaded files...")
    verify_model_files(LOCAL_MODEL_PATH)

    print("\n" + "="*60)
    print("Download process completed!")
    print("="*60)
    print(f"\nModel location: {Path(LOCAL_MODEL_PATH).absolute()}")



if __name__ == "__main__":
    main()