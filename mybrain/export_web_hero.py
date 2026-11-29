#!/usr/bin/env python3
"""Copy the full-rate glass-cortex loops and export a matching still poster."""
from pathlib import Path
import shutil
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "mybrain/outputs"
DEST = ROOT / "assets"
DEST.mkdir(exist_ok=True)
shutil.copy2(SOURCE / "brain_glass_viridis_360.webp", DEST / "brain-rotation.webp")
shutil.copy2(SOURCE / "brain_glass_viridis_360.gif", DEST / "brain-rotation.gif")
with Image.open(SOURCE / "brain_glass_viridis_360.webp") as image:
    image.seek(0)
    image.convert("RGBA").resize((600, 600), Image.Resampling.LANCZOS).save(
        DEST / "brain-poster.png", optimize=True
    )
print("Exported original 200-frame transparent loops at 50 ms per frame and a 600px poster.")
