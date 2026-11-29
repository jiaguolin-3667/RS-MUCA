"""RGB mask decoding with nearest-palette matching and an ignore index.

Two levels of decoding are provided:

* ``decode_palette_index``: RGB -> index into the palette colour list. This does
  not depend on which class name each colour means, so it can be used for split
  statistics before the class mapping is verified.
* ``Palette.decode``: RGB -> internal class ID via the (editable) YAML mapping.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


class UnverifiedMappingError(RuntimeError):
    pass


def decode_palette_index(mask_rgb: np.ndarray, colors: np.ndarray, max_distance: float,
                         min_margin: float, ignore_index: int = 255) -> np.ndarray:
    """Map an (H, W, 3) uint8 RGB mask to palette indices (H, W) uint8.

    Pixels farther than ``max_distance`` from every palette colour, or whose two
    nearest colours are within ``min_margin`` of each other, get ``ignore_index``.
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] < 3:
        raise ValueError(f"Expected an RGB mask of shape (H, W, 3), got {mask_rgb.shape}")
    px = mask_rgb[..., :3].astype(np.int32)
    cols = np.asarray(colors, dtype=np.int32)
    # (K, H, W) squared distances; K = 8 so this stays small for crops.
    d2 = ((px[None] - cols[:, None, None, :]) ** 2).sum(-1).astype(np.float32)
    order = np.argsort(d2, axis=0)
    nearest = order[0]
    d_first = np.sqrt(np.take_along_axis(d2, order[:1], 0)[0])
    d_second = np.sqrt(np.take_along_axis(d2, order[1:2], 0)[0])
    out = nearest.astype(np.uint8)
    ambiguous = (d_first > max_distance) | ((d_second - d_first) < min_margin)
    out[ambiguous] = ignore_index
    return out


@dataclass
class Palette:
    colors: np.ndarray                    # (K, 3) uint8, palette order
    color_to_class: np.ndarray            # (K,) class ID per palette entry
    class_names: dict[int, str]
    ignore_index: int = 255
    max_distance: float = 60.0
    min_margin: float = 20.0
    verified: bool = False
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Palette":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Palette config not found: {path}")
        cfg = yaml.safe_load(path.read_text())
        colors = np.array([c["rgb"] for c in cfg["colors"]], dtype=np.uint8)
        c2c = np.array([int(c["class_id"]) for c in cfg["colors"]], dtype=np.int64)
        names = {int(k): str(v) for k, v in cfg["classes"].items()}
        pal = cls(colors=colors, color_to_class=c2c, class_names=names,
                  ignore_index=int(cfg.get("ignore_index", 255)),
                  max_distance=float(cfg.get("decode", {}).get("max_distance", 60.0)),
                  min_margin=float(cfg.get("decode", {}).get("min_margin", 20.0)),
                  verified=bool(cfg.get("verified", False)),
                  meta={k: cfg.get(k, "") for k in ("verified_by", "verification_source")})
        pal.validate()
        return pal

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def validate(self) -> None:
        n = self.num_classes
        if sorted(self.class_names) != list(range(n)):
            raise ValueError(f"Class IDs must be 0..{n - 1}, got {sorted(self.class_names)}")
        if len(self.colors) != n:
            raise ValueError(f"Expected {n} palette colours, got {len(self.colors)}")
        if sorted(self.color_to_class.tolist()) != list(range(n)):
            raise ValueError("Each class ID must be assigned to exactly one palette colour; "
                             f"got class_ids {self.color_to_class.tolist()}")
        if len({tuple(c) for c in self.colors.tolist()}) != n:
            raise ValueError("Palette colours must be unique")
        if self.ignore_index < n:
            raise ValueError("ignore_index must not collide with a class ID")

    def require_verified(self, what: str = "this operation") -> None:
        if not self.verified:
            raise UnverifiedMappingError(
                f"Refusing to run {what}: the RGB colour -> class mapping in configs/palette.yaml "
                "is marked `verified: false`. Verify it with verify_masks.ipynb, correct the "
                "`class_id` entries, then set `verified: true`.")

    def decode_index(self, mask_rgb: np.ndarray) -> np.ndarray:
        return decode_palette_index(mask_rgb, self.colors, self.max_distance, self.min_margin,
                                    self.ignore_index)

    def decode(self, mask_rgb: np.ndarray) -> np.ndarray:
        """RGB mask -> class-ID mask (uint8), ignore_index for ambiguous pixels."""
        idx = self.decode_index(mask_rgb)
        lut = np.full(256, self.ignore_index, dtype=np.uint8)
        lut[: len(self.color_to_class)] = self.color_to_class.astype(np.uint8)
        return lut[idx]

    def class_color(self, class_id: int) -> tuple[int, int, int]:
        k = int(np.where(self.color_to_class == class_id)[0][0])
        return tuple(int(v) for v in self.colors[k])

    def colorize(self, class_mask: np.ndarray, ignore_rgb=(255, 255, 255)) -> np.ndarray:
        """Class-ID mask -> RGB visualisation in the mask's own palette."""
        lut = np.zeros((256, 3), dtype=np.uint8)
        lut[:] = ignore_rgb
        for k, cid in enumerate(self.color_to_class):
            lut[cid] = self.colors[k]
        return lut[class_mask]
