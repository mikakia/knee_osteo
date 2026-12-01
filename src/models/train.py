import random
import numpy as np
import torch
import sys
from dataclasses import replace
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.config import Config
from src.datafunctions.dataset import get_loaders
from base_model import build_model
from trainer import Trainer

def main():
    cfg = Config()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    loaders = get_loaders(cfg)

    model = build_model(cfg.num_classes, freeze_backbone=True)

    model_path = Path(cfg.model_path)
    history_path = Path(cfg.history_path)
    head_cfg = replace(
        cfg,
        model_path=model_path.with_name(f"{model_path.stem}_head{model_path.suffix}"),
        history_path=history_path.with_name(f"{history_path.stem}_head{history_path.suffix}"),
        freeze_backbone=True,
    )

    head_optimizer = torch.optim.AdamW(
        [{"params": model.classifier.parameters(), "lr": cfg.learning_rate, "name": "head"}],
        weight_decay=1e-4,
    )
    head_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        head_optimizer, mode="min", factor=0.2, patience=2, min_lr=1e-7
    )
    
    Trainer(model, loaders, head_optimizer, head_cfg, device, scheduler=head_scheduler).fit()

    model.load_state_dict(torch.load(head_cfg.model_path, map_location=device))

    fine_tune_entire_backbone = cfg.fine_tune_entire_model

    if fine_tune_entire_backbone:
        for p in model.features.parameters():
            p.requires_grad = True

        optimizer = torch.optim.AdamW([
            {"params": model.classifier.parameters(), "lr": cfg.learning_rate, "name": "head"},
            {"params": model.features.parameters(), "lr": cfg.learning_rate * 0.1, "name": "backbone"},
        ], weight_decay=1e-4)
        
    else:
        for p in model.features.denseblock4.parameters():
            p.requires_grad = True
        for p in model.features.norm5.parameters():
            p.requires_grad = True

        optimizer = torch.optim.AdamW([
            {"params": model.classifier.parameters(), "lr": cfg.learning_rate, "name": "head"},
            {"params": model.features.denseblock4.parameters(), "lr": cfg.learning_rate * 0.1, "name": "denseblock4"},
            {"params": model.features.norm5.parameters(), "lr": cfg.learning_rate * 0.1, "name": "norm5"},
        ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=2, min_lr=1e-7
    )

    Trainer(model, loaders, optimizer, cfg, device, scheduler=scheduler).fit()

if __name__ == "__main__":
    main()
