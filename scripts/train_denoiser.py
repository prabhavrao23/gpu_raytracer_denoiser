
# I include this training stub so I can fine-tune the denoiser on my own noisy renders.
# In a time-limited interview setting, I would skip long training and use random noise augmentation.
import argparse, os, random
from glob import glob
from PIL import Image
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from denoise import DnSmall

def to_tensor(img):
    x = torch.from_numpy(np.array(img).astype('float32')/255.0).permute(2,0,1)
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='folder with clean PNG/JPGs')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--out', default='denoiser.pt')
    args = ap.parse_args()

    files = glob(os.path.join(args.data_dir, '*'))
    model = DnSmall()
    opt = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()

    for ep in range(args.epochs):
        random.shuffle(files)
        tot=0; n=0
        for fp in files:
            img = Image.open(fp).convert('RGB')
            clean = to_tensor(img).unsqueeze(0)
            # I add synthetic noise to simulate Monte Carlo variance
            noise = torch.randn_like(clean)*0.05
            noisy = (clean + noise).clamp(0,1)
            pred = model(noisy)
            loss = loss_fn(pred, clean)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n+=1
        print(f"epoch {ep+1}: loss={tot/max(1,n):.4f}")
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")

if __name__ == '__main__':
    main()
