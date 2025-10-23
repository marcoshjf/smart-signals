
import torch, torch.nn as nn, torch.optim as optim, glob
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
from .make_mels import wav_to_mel
from .model_cnn import SirenCNN

class SirenDataset(Dataset):
    def __init__(self, files, label):
        self.files = files; self.label = label
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        mel = wav_to_mel(self.files[i])[None,...]
        y = np.array([self.label], dtype=np.float32)
        return torch.tensor(mel), torch.tensor(y)

def main():
    siren = glob.glob("data/audio/siren/*.wav")
    non   = glob.glob("data/audio/non_siren/*.wav")

    dataset = ConcatDataset([SirenDataset(siren,1), SirenDataset(non,0)])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = SirenCNN()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCELoss()

    for epoch in range(30):
        model.train(); loss_sum=0
        for X,y in loader:
            X,y = X.to(device), y.to(device)
            opt.zero_grad()
            out = model(X)
            loss = crit(out, y)
            loss.backward(); opt.step()
            loss_sum += loss.item()*X.size(0)
        print(f"Epoch {epoch+1}: loss={loss_sum/len(loader.dataset):.4f}")

    import os
    os.makedirs("artifacts", exist_ok=True)
    torch.save(model.state_dict(), "artifacts/siren_cnn.pt")

if __name__ == "__main__":
    main()
