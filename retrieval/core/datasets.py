from __future__ import annotations

from pathlib import Path

from nycguessr_results import DIRECTIONS


class PlaceDS:
    def __init__(self, frame, split_dir, transform):
        import pandas as pd

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a DataFrame")
        self.df = frame.reset_index(drop=True)
        self.root = Path(split_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        import torch
        from PIL import Image

        row = self.df.iloc[idx]
        sid = int(row["sample_id"])
        views = []
        for d in DIRECTIONS:
            with Image.open(self.root / f"img_{sid:06d}_{d}.jpg") as im:
                views.append(self.transform(im.convert("RGB")))
        return torch.stack(views, 0), idx
