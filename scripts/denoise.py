
# I wrote this denoiser to be tiny but illustrative: a 5-layer CNN that takes a noisy RGB image
# and predicts a residual which I subtract from the input (DnCNN-style idea).
import argparse, sys
from PIL import Image
import numpy as np
import torch
import torch.nn as nn

class DnSmall(nn.Module):
    def __init__(self):
        super().__init__()
        ch = 32
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 3, 3, padding=1)
        )
    def forward(self, x):
        res = self.net(x)
        return x - res  # residual learning

def read_ppm(path):
    with open(path, 'rb') as f:
        magic = f.readline().strip()
        if magic != b'P6': raise ValueError('PPM must be P6')
        dims = f.readline()
        while dims.startswith(b'#'):
            dims = f.readline()
        w,h = map(int, dims.split())
        maxv = int(f.readline())
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(h,w,3)
        return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--weights', default=None, help='optional .pt weights file')
    args = ap.parse_args()

    img = None
    if args.input.lower().endswith('.ppm'):
        img = read_ppm(args.input)
    else:
        img = np.array(Image.open(args.input).convert('RGB'))
    x = torch.from_numpy(img).float().permute(2,0,1).unsqueeze(0)/255.0

    model = DnSmall()
    if args.weights:
        state = torch.load(args.weights, map_location='cpu')
        model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        y = model(x).clamp(0,1)
    out = (y.squeeze(0).permute(1,2,0).numpy()*255.0).astype(np.uint8)
    Image.fromarray(out).save(args.output)
    print(f"Wrote {args.output}")

if __name__ == '__main__':
    main()
