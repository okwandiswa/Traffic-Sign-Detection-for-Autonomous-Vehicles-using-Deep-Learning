# -*- coding: utf-8 -*-
"""
Created on Wed Aug 27 13:40:06 2025

@author: ArVrStudent
"""

# ============ 05_train_ssd.py ============
"""
Train the SSD model on the prepared (VOC-style) GTSDB split.
Implements the paper's schedule:
- batch size 10
- initial LR 1e-3
- exponential decay factor 0.94 every 100 iterations
"""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from config import VOC_ROOT, BATCH_SIZE, BASE_LR, LR_GAMMA, LR_DECAY_ITERS, NUM_EPOCHS, SEED
from dataset_voc import VOCDataset, collate_fn
from transforms import TrainTransform, EvalTransform
from build_model import build_model
from utils import seed_everything

def make_loaders():
    ds_train = VOCDataset("train", transforms=TrainTransform())
    ds_val   = VOCDataset("test",  transforms=EvalTransform())
    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=collate_fn, drop_last=True)
    val_loader   = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)
    return train_loader, val_loader

def main():
    seed_everything(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(load_detection_pretrain=True).to(device)
    model.train()

    train_loader, val_loader = make_loaders()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = SGD(params, lr=BASE_LR, momentum=0.9, weight_decay=5e-4)

    iters_done = 0

    for epoch in range(NUM_EPOCHS):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", ncols=100)
        running = {"loss": 0.0, "bbox": 0.0, "cls": 0.0}
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Ensure float32 [0,1] no matter what
            images = [
                (img.float() / 255.0) if img.dtype == torch.uint8 else img.float()
                for img in images
            ]


            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            opt.step()

            iters_done += 1
            new_lr = BASE_LR * (LR_GAMMA ** (iters_done / float(LR_DECAY_ITERS)))
            for g in opt.param_groups:
                g["lr"] = new_lr

            running["loss"] += float(loss.item())
            running["bbox"] += float(loss_dict["bbox_regression"].item())
            running["cls"]  += float(loss_dict["classification"].item())
            pbar.set_postfix(loss=f"{running['loss']/(pbar.n or 1):.3f}", lr=f"{new_lr:.5f}")

        # quick sanity check on val after each epoch
        model.eval()
        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                
                images = [
                    (img.float() / 255.0) if img.dtype == torch.uint8 else img.float()
                    for img in images
                ]
                
                out = model(images)
                break
        model.train()

    ckpt_path = Path(VOC_ROOT) / "ssd512_vgg16_gtsdb.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f" Saved checkpoint to {ckpt_path}")

if __name__ == "__main__":
    main()
