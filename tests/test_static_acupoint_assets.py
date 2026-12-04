# -*- coding: utf-8 -*-
"""Verify that every scheme uses its new static anatomical PNG and no GIF remains."""
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "1": ("scheme_1_wei_qi.png", (973, 2000)),
    "2": ("scheme_2_zang_organ.png", (1270, 2000)),
    "3": ("scheme_3_heart.png", (1305, 2000)),
}

config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
assert config["app"]["version"] == "v2.4-english-sci-static-diagrams-20261204"

for scheme, (filename, dimensions) in EXPECTED.items():
    relative = config["acupoint_images"][scheme]
    assert relative == f"assets/acupoint/{filename}"
    path = ROOT / relative
    assert path.is_file(), path
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == dimensions
        assert getattr(image, "n_frames", 1) == 1
        assert image.mode == "RGBA"

assert not list((ROOT / "assets/acupoint").glob("*.gif"))
for source_name in ("app.py", "ui.py", "config.yaml"):
    source = (ROOT / source_name).read_text(encoding="utf-8").lower()
    assert ".gif" not in source
    assert "image/gif" not in source

ui_source = (ROOT / "ui.py").read_text(encoding="utf-8")
assert "transition:" not in ui_source
assert "scroll-behavior:smooth" not in ui_source
assert 'raise ValueError("Acupoint diagrams must be static PNG files.")' in ui_source
print("PASS: three complete static PNG diagrams; no GIF assets, references, or interface motion effects.")
