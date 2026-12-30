"""Shared read-only access to the optional backpack icon pack."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache, lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from zipfile import BadZipFile

import cv2
import numpy as np

from maapetit.agent.img_types import Frame
from maapetit.agent.runtime_paths import data_directory
from maapetit.paths import app_root

# The disc behind an item, by quality 1 to 5 (white, blue, purple, gold, shimmering), BGR. The
# last one runs through pale colours all the time: its value here only stands for them, the real
# colour is always taken from the picture (``shimmer``).
DISC_COLOURS = np.array(((196, 202, 203), (186, 184, 137), (162, 128, 155), (66, 167, 205), (225, 190, 194)), np.float32)

BAG_LIST = app_root() / "resource" / "data" / "bag_items.json"
LIVING_LIST = app_root() / "resource" / "data" / "living_items.json"
LIVING_ALIKE = app_root() / "resource" / "data" / "living_alike.json"
# The BWIKI has these icons under another name than the handbook has the item.
ICON_NAMES = {"三角眉": "三角簇眉"}
COMPLETE = 0.98  # of the icons: a few items have none anywhere
LIVING_SECTIONS = ("furniture", "clothing")
PACK_SECTIONS = (*LIVING_SECTIONS, "goods")  # as numbered in the pack


def _downloaded(*parts: str) -> Path:
    """Where the client keeps what it downloads. It can lie outside the program's folder, so it is
    looked up when it is needed."""
    return data_directory(app_root()).joinpath("cache", *parts)


def living_pack() -> Path:
    """The optional icon pack, once the user has installed it."""
    return _downloaded("resource-packs", "living-icons.npz")


def client_icons() -> Path:
    """The single icons the client downloaded."""
    return _downloaded("aggregator", "icons")


def _read_only(array: Frame) -> Frame:
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class LivingItems:
    """All furniture, or all clothing, of the game in the backpack's default order: best quality
    first, then by the game's id, walls and floors last. Or its other goods, in no such order
    (``ordered``). Nothing in it changes."""

    names: tuple[str, ...]  # as the handbook has them
    quality: Frame  # 1 to 5, one per name; 0 for goods whose quality is not known here
    # Where the icon of each is: the picture itself from an atlas or the pack, a file the client
    # downloaded, or nowhere on this computer.
    pictures: tuple[Frame | bytes | Path | None, ...]
    complete: bool = True  # whether (nearly) all icons are here, from the pack or one by one
    # Items of one quality whose icons are nearly the same: place -> the others' places, and how
    # alike the icons are (as ``item_matching.likeness`` measures it).
    alike: Mapping[int, tuple[tuple[int, float], ...]] = field(default_factory=dict)
    ordered: bool = True  # whether the backpack lists them this way by default
    shared: frozenset[str] = frozenset()  # names of items whose picture another one can have, too
    ids: tuple[int, ...] = ()  # the game's, one per entry of ``names``; none for furniture and clothing

    def number(self, name: str, quality: int) -> int | None:
        """The game's id of the item ``name`` on a disc of ``quality``. None when it is not listed.
        Two things of one name are told apart by their quality (竹子 is a wood and a plant)."""
        for number, listed, known in zip(self.ids, self.names, self.quality.tolist()):
            if listed == name and known in (0, quality):
                return number
        return None

    def icons(self) -> Iterator[Frame | None]:
        """The RGBA icon of every item, unpacked while the caller goes through them."""
        for picture in self.pictures:
            yield _icon(picture)


def _icon(picture: Frame | bytes | Path | None) -> Frame | None:
    """An RGBA icon; None when there is none, or none that can be read."""
    if picture is not None and not isinstance(picture, (bytes, Path)):
        return picture
    try:
        data = picture.read_bytes() if isinstance(picture, Path) else picture
    except OSError:
        return None
    icon = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data is not None and len(data) > 0 else None
    return icon if icon is not None and icon.ndim == 3 and icon.shape[2] == 4 else None


@cache
def _living_list(path: Path) -> Mapping[str, tuple[tuple[str, ...], Frame]]:
    listed = json.loads(path.read_bytes())
    return MappingProxyType({key: (tuple(name for name, _ in listed[key]),
                                   _read_only(np.array([quality for _, quality in listed[key]], np.uint8)))
                             for key in LIVING_SECTIONS})


@cache
def _living_alike(path: Path, listed: Path) -> Mapping[str, Mapping[int, tuple[tuple[int, float], ...]]]:
    pairs, sections = json.loads(path.read_bytes()), _living_list(listed)
    result = {}
    for key in LIVING_SECTIONS:
        places = {name: place for place, name in enumerate(sections[key][0])}
        alike: dict[int, list[tuple[int, float]]] = {}
        for one, other, percent in pairs[key]:
            if one in places and other in places:
                alike.setdefault(places[one], []).append((places[other], percent / 100))
                alike.setdefault(places[other], []).append((places[one], percent / 100))
        result[key] = MappingProxyType({place: tuple(others) for place, others in alike.items()})
    return MappingProxyType(result)


@lru_cache(maxsize=2)  # a pack installed anew takes the place of the one before
def _living_pack(path: Path, _changed: int) -> Mapping[tuple[str, str], bytes]:
    with np.load(path, allow_pickle=False) as data:
        sections, names = data["section"].tolist(), data["names"].tolist()
        ends, pictures = data["ends"].tolist(), data["pictures"].tobytes()
    if not len(sections) == len(names) == len(ends) or [0, *ends] != sorted([0, *ends]) or ends[-1:] != [len(pictures)]:
        raise ValueError(f"{path.name} is not an icon pack")
    return MappingProxyType({(PACK_SECTIONS[section], name): pictures[start:end]
                             for section, name, start, end in zip(sections, names, [0, *ends], ends)})


def _installed(pack: Path) -> Mapping[tuple[str, str], bytes]:
    """The icons of the pack by section and name, read again when the file changed. None of them when
    it is not installed, or not usable."""
    try:
        return _living_pack(pack.resolve(), pack.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, IndexError, BadZipFile):
        return MappingProxyType({})


def _single_icons(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if folder.is_dir():
        found.update((path.stem, path) for path in folder.glob("*.png"))
    return found


@cache
def _bag_list(path: Path) -> tuple[tuple[int, str, int, int], ...]:
    return tuple((int(number), str(name), int(quality), int(shared))
                 for number, name, quality, shared in json.loads(path.read_bytes()))


def goods_icons(pack: Path | None = None, icons: Path | None = None) -> dict[str, bytes | Path]:
    """Use the goods section of the installed pack, with the client's single-icon fallback."""
    packed = _installed(pack or living_pack())
    goods: dict[str, bytes | Path] = {**_single_icons(icons or client_icons())}
    goods.update((name, image) for (section, name), image in packed.items() if section == "goods" and image)
    return goods


def living_items(listed: Path = LIVING_LIST, pack: Path | None = None, icons: Path | None = None,
                 alike: Path = LIVING_ALIKE) -> Mapping[str, LivingItems]:
    """``furniture`` and ``clothing``. The list comes with the program, the icons do not: they are in
    ``pack`` (``living_pack``) when the user has installed it (read again when the file changed), and
    what it lacks may be among the single icons the client downloaded into ``icons``
    (``client_icons``) for its own pages."""
    pack, icons = pack or living_pack(), icons or client_icons()
    packed = _installed(pack)
    listed = Path(listed).resolve()
    look_alikes = _living_alike(Path(alike).resolve(), listed)
    single = _single_icons(icons)
    found = {}
    for key, (names, quality) in _living_list(listed).items():
        pictures = tuple(packed.get((key, name)) or single.get(ICON_NAMES.get(name, name)) for name in names)
        complete = sum(picture is not None for picture in pictures) >= COMPLETE * len(names)
        found[key] = LivingItems(names, quality, pictures, complete, look_alikes[key])
    return MappingProxyType(found)
