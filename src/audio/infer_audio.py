
import torch, numpy as np
from .model_cnn import SirenCNN

class AudioDetector:
    def __init__(self, weights="artifacts/siren_cnn.pt", device=None):
        self.model = SirenCNN()
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def infer_mel(self, mel_np: np.ndarray) -> float:
        with torch.no_grad():
            x = torch.tensor(mel_np[None,None,...], dtype=torch.float32).to(self.device)
            return float(self.model(x).item())
