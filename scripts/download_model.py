"""One-time explicit network setup; runtime inference uses local files only."""
import os
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET'] = '1'
from huggingface_hub import snapshot_download

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    path = snapshot_download('depth-anything/Depth-Anything-V2-Small-hf',
        local_dir=root/'data/models/depth-anything-v2-small',
        allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors', 'README.md', 'LICENSE*'])
    print(f'Model ready: {path}')
