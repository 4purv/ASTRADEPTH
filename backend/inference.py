import threading
import json
import numpy as np
from PIL import Image
from .config import MODEL, DEVICE

_lock = threading.Lock()
_model = None
_device = None


def predict(rgb, quality='standard'):
    """Real Depth Anything V2 inference; never substitutes synthetic depth."""
    global _model, _device
    import torch
    from transformers import AutoModelForDepthEstimation
    with _lock:
        if _model is None:
            if not (MODEL / 'config.json').exists():
                raise ValueError('Model weights are missing. Run: .venv\\Scripts\\python scripts\\download_model.py')
            _device = ('cuda' if torch.cuda.is_available() else 'cpu') if DEVICE == 'auto' else DEVICE
            torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
            _model = AutoModelForDepthEstimation.from_pretrained(str(MODEL), local_files_only=True,
                                                               use_safetensors=True).to(_device).eval()
        if quality not in ('standard', 'detail'):
            raise ValueError('Unknown inference quality')
        if quality == 'detail':
            from .detail import multiscale
            result, details = multiscale(rgb, _predict_image)
        else:
            result, details = _predict_image(rgb), {'tiles': 0, 'rejected_tiles': 0}
        training_file = MODEL / 'training_info.json'
        trained = json.loads(training_file.read_text()).get('trained', True) if training_file.exists() else False
        return result, {'backbone': 'Depth Anything V2 Small', 'device': _device,
                        'model_path': str(MODEL), 'quality': quality, **details,
                        'fine_tuned': trained,
                        'prediction': 'relative feature; fine-tuned models learn height orientation'}


def _predict_image(rgb):
        import torch
        # ImageNet normalization and multiple-of-14 aspect-preserving resize.
        h, w = rgb.shape[:2]
        scale = min(518/min(h, w), 1036/max(h, w))
        size = (max(14, round(w*scale/14)*14), max(14, round(h*scale/14)*14))
        a = np.array(Image.fromarray(rgb).resize(size, Image.Resampling.BICUBIC), dtype='float32') / 255
        a = (a - np.array([.485, .456, .406], dtype='float32')) / np.array([.229, .224, .225], dtype='float32')
        tensor = torch.from_numpy(a.transpose(2, 0, 1).copy()).unsqueeze(0).to(_device)
        with torch.inference_mode():
            depth = _model(pixel_values=tensor).predicted_depth
            depth = torch.nn.functional.interpolate(depth[:, None], size=(h, w), mode='bicubic', align_corners=False)[0, 0]
        result = depth.float().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError('Model produced nonfinite predictions.')
        return result
