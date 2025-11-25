import argparse
import os
import random
import numpy as np
import torch
from dataset import Dataset
from torch.utils.data import DataLoader
from utils import load_net
from tqdm import tqdm


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-epochs', type=int, default=160)
    parser.add_argument('-batch_size', type=int, default=1)
    parser.add_argument('-lr', type=float, default=0.0001)
    parser.add_argument('-net', type=str, default='Unet')
    parser.add_argument('-seed', type=int, help='path to best model saving path')
    args = parser.parse_args()
    seed_value = args.seed

    os.environ['PYTHONHASHSEED'] = str(seed_value)

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    net, loss_func = load_net(net_name=args.net)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = Dataset(Phase='Train')
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    weights_save_path = f'weights/{args.net}/{seed_value}'
    os.makedirs(weights_save_path, exist_ok=True)

    best_value = float('inf')

    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(args.epochs):
        net.train()
        train_loss_epoch = 0.
        train_loop = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch + 1}")
        for batch_idx, (data, target, _) in train_loop:
            data = data.to(device).float()
            target = target.to(device).int()

            optimizer.zero_grad()

            with  torch.amp.autocast('cuda'):
                out = net.forward(data)
                loss, derivatives_loss = loss_func(out, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_epoch += loss.item()
        print('*' * 50)
        print(f'epoch {epoch}, mean train loss {train_loss_epoch / len(train_set)}')
