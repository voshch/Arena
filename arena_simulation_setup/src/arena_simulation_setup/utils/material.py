import functools
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import attrs
import colourings
import yaml
from PIL import Image

ANNOTATION_NAME = 'annotation.yaml'
TILE_M = 1.0
"""Side a material image covers on walls, floors and ceilings unless its annotation says otherwise, in meters."""

_logger = logging.getLogger(__name__)


def Color(color: str) -> colourings.Color:
    """Convert a color representation to a Colourings Color object.

    Args:
        color (str): Color representation (e.g., hex string, RGB tuple).

    Returns:
        colourings.Color: Corresponding Colourings Color object.
    """
    try:
        return colourings.Color(color)
    except Exception as e:
        exc = e

    try:
        t, c = color.split('(', 1)
        return colourings.Color(**{t: tuple(map(float, c.rstrip(')').split(',')))})  # type: ignore
    except BaseException:
        raise exc from None


class ImgUtil:
    @classmethod
    def tint(cls, img: Path | Image.Image, tint: str) -> Image.Image:
        """Apply a tint to an image.

        Args:
            img (Path | Image.Image): Image or path to image.
            tint (str): Tint color, channels from 0 to 255, its opacity from 0 to 1 as the strength.

        Returns:
            Image.Image: Tinted image, RGB unless the source carries a non-uniform alpha channel.
        """

        if isinstance(img, Path):
            img = Image.open(img)
        if img.mode in ("P", "PA"):
            img = img.convert("RGBA")

        *channels, opacity = Color(tint).get_rgba()
        strength = min(opacity, 1.0)
        orig_alpha = img.getchannel("A") if "A" in img.getbands() else None
        base_rgb = img.convert("RGB")
        overlay_rgb = Image.new("RGB", img.size, tuple(round(channel) for channel in channels))
        blended_rgb = Image.blend(base_rgb, overlay_rgb, strength)

        if orig_alpha is None or orig_alpha.getextrema() == (255, 255):
            return blended_rgb
        return Image.merge("RGBA", (*blended_rgb.split(), orig_alpha))


class MdlUtil:
    """.mdl material helper"""

    def __init__(self, path: Path):
        self.path = path

    def _texture_paths(self, slot: str) -> Iterator[Path]:
        """Yields paths to texture files bound to the given OmniPBR slot (e.g. 'diffuse_texture')."""
        pattern = re.compile(rf'{slot}:\s*texture_2d\("([^"]+)"')
        with open(self.path) as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    yield self.path.parent / Path(match.group(1))

    def texture(self, slot: str) -> Path | None:
        """First texture bound to the given slot, or None if the slot is empty/absent."""
        return next(self._texture_paths(slot), None)

    @property
    def diffuse_texture_paths(self) -> Iterator[Path]:
        """Yields paths to diffuse texture files referenced by the .mdl file.

        Yields:
            Path: Path to a texture file.
        """
        return self._texture_paths('diffuse_texture')


def stated_look(directory: Path) -> dict:
    """The annotation of a material when it states its look with a `texture` or a `color`, else empty."""
    path = directory / ANNOTATION_NAME
    stated = yaml.safe_load(path.read_text()) or {} if path.is_file() else {}
    return stated if 'texture' in stated or 'color' in stated else {}


@attrs.frozen
class Look:
    """What a material shows: a picture, its color where it has none, and the factor on the picture where it has both, sRGB from 0 to 1."""

    texture: Path | None = None
    normal_texture: Path | None = None
    color: tuple[float, float, float] | None = None
    texture_size: tuple[float, float] = (TILE_M, TILE_M)

    @property
    def linear_color(self) -> tuple[float, float, float] | None:
        """`color` as light, the form in which it multiplies."""
        if self.color is None:
            return None
        red, green, blue = (channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4 for channel in self.color)
        return red, green, blue

    def existing(self) -> 'Look':
        """This look without the pictures that are not on disk."""
        texture, normal_texture = (path if path is not None and path.is_file() else None for path in (self.texture, self.normal_texture))
        return attrs.evolve(self, texture=texture, normal_texture=normal_texture)

    @classmethod
    def of(cls, mdl_path: Path) -> 'Look | None':
        """What the material's annotation states, else the pictures its .mdl binds as diffuse and normal map, None when neither says how it looks."""
        stated = stated_look(mdl_path.parent)
        if stated:
            width, height = stated.get('texture_size', (TILE_M, TILE_M))
            return cls(
                texture=mdl_path.parent / stated['texture'] if 'texture' in stated else None,
                normal_texture=mdl_path.parent / stated['normal_texture'] if 'normal_texture' in stated else None,
                color=Color(stated['color']).get_rgbf() if 'color' in stated else None,
                texture_size=(float(width), float(height)),
            )
        mdl = MdlUtil(mdl_path)
        texture = mdl.texture('diffuse_texture')
        if texture is None:
            _log_unstated(mdl_path.stem)
            return None
        return cls(texture=texture, normal_texture=mdl.texture('normalmap_texture'))


@functools.cache
def _log_unstated(name: str) -> None:
    _logger.warning("material %r states no look, its annotation.yaml needs a `texture` or a `color`", name)
