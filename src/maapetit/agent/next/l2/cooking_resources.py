"""Read-only pictures the components match against, loaded once per agent process.

Each loader reads its file on the first call and hands every later call, from any task, the same
object. Its arrays are read-only (``flags.writeable = False``), so no component can change what
another one sees. Everything that changes during a run (the adapter, observations, readings,
counters, templates scaled to one window) still belongs to the components built for one callback.

The wiring entries call these and pass the result to the components they build; no component
opens a resource file of its own.

- ``ingredient_pictures()``: ``cuisine_ingredient_icons.npz`` as an ``IngredientAtlas`` plus the
  RGBA icons by name (ingredient list, ``RankMatcher``, slot picker).
- ``dish_icons()``: ``cuisine_dish_icons.npz`` by dish name (recipe cards, ``DishAtlas``).
- ``living_items()``: ``living_items.json``, all furniture and clothing, with their icons from the
  optional icon pack or from what the client downloaded (backpack, ``ItemMatcher``).
- ``bag_goods()``: ``bag_items.json``, everything else the backpack holds, tab by tab, with the
  pictures of the two atlases above, and the rest from the icon pack or what the client downloaded.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from maapetit.agent.img_types import Frame
from maapetit.agent.living_icons import (
    COMPLETE, ICON_NAMES, LIVING_ALIKE, LIVING_LIST, LIVING_SECTIONS, PACK_SECTIONS, LivingItems,
    _installed, _read_only, _single_icons, client_icons, living_items, living_pack,
)
from maapetit.paths import app_root

from .cooking_ingredients import IngredientAtlas

INGREDIENT_ATLAS = app_root() / "resource" / "data" / "cuisine_ingredient_icons.npz"
DISH_ATLAS = app_root() / "resource" / "data" / "cuisine_dish_icons.npz"
BAG_LIST = app_root() / "resource" / "data" / "bag_items.json"
# The tab that shows the goods of a group of ids (their thousands). Goods of any other group may be
# in each of these tabs but 生物, which holds only its own.
GOODS_TABS = ("consumables", "planting", "creatures", "others")
TAB_OF_GROUP = {
    **dict.fromkeys((25, 111, 112, 1110, 1111, 2010, 2040, 2110, 2140, 11140, 11145, 11150), "consumables"),
    **dict.fromkeys((50, 51, 52, 53, 56, 122, 2000), "planting"),
    **dict.fromkeys((41, 43, 44, 48), "creatures"),
    **dict.fromkeys((90, 201), "others"),
}


@dataclass(frozen=True, eq=False)
class IngredientPictures:
    """The ingredient atlas, shared by every task of the process. Nothing in it changes."""

    atlas: IngredientAtlas  # names an icon (``identify``), its arrays read-only
    names: tuple[str, ...]
    icons: Frame  # RGBA, one per name, read-only
    by_name: Mapping[str, Frame]  # name -> its row of ``icons``


def _crop_qualities(prices: Path) -> dict[str, int]:
    """Quality rank of every crop by name; empty when there is no price table beside the atlas."""
    if not prices.is_file():
        return {}
    return {item["name"]: item["quality"] for item in json.loads(prices.read_bytes())["items"]
            if item["category"] == "crop"}


@cache
def _ingredient_pictures(path: Path) -> IngredientPictures:
    with np.load(path, allow_pickle=False) as data:
        names = tuple(str(name) for name in data["names"])
        icons = _read_only(np.asarray(data["icons"]))
    atlas = IngredientAtlas(names, icons, _crop_qualities(path.with_name("material_prices.json")))
    for template in atlas.templates:
        _read_only(template)
    for background in atlas.backgrounds.values():
        _read_only(background)
    return IngredientPictures(atlas, names, icons, MappingProxyType(dict(zip(names, icons))))


@cache
def _dish_icons(path: Path) -> Mapping[str, Frame]:
    with np.load(path, allow_pickle=False) as data:
        icons = _read_only(np.asarray(data["icons"]))
        return MappingProxyType({str(name): icon for name, icon in zip(data["names"], icons)})


def ingredient_pictures(path: Path = INGREDIENT_ATLAS) -> IngredientPictures:
    """The ingredient atlas at ``path``, read on the first call of the process."""
    return _ingredient_pictures(Path(path).resolve())


def dish_icons(path: Path = DISH_ATLAS) -> Mapping[str, Frame]:
    """Dish name -> RGBA picture from the dish atlas at ``path``, read on the first call of the
    process. A file that cannot be read raises (``OSError``, ``ValueError``, ``KeyError``) and is
    tried again on the next call."""
    return _dish_icons(Path(path).resolve())


@cache
def _bag_list(path: Path) -> tuple[tuple[int, str, int, int], ...]:
    return tuple((int(number), str(name), int(quality), int(shared))
                 for number, name, quality, shared in json.loads(path.read_bytes()))


def bag_goods(listed: Path = BAG_LIST, icons: Path | None = None,
              pack: Path | None = None) -> Mapping[str, LivingItems]:
    """What the backpack holds besides furniture and clothing, for each of ``GOODS_TABS``. All of them
    list all goods, as a card may name any, but have pictures only of what the tab can show. The
    atlases have the ingredients and dishes; the rest is in ``pack`` (``living_pack``) when the user
    has installed it, or among what the client downloaded into ``icons`` (``client_icons``)."""
    pack, icons = pack or living_pack(), icons or client_icons()
    rows = _bag_list(Path(listed).resolve())
    packed = {name: picture for (section, name), picture in _installed(pack).items() if section == "goods" and picture}
    drawn = {**_single_icons(icons), **packed, **dish_icons(), **ingredient_pictures().by_name}
    names = tuple(name for _, name, _, _ in rows)
    first = {name: number for number, name, _, _ in reversed(rows)}  # of two with one name, the picture is this one's
    quality = _read_only(np.array([quality for _, _, quality, _ in rows], np.uint8))
    ids, shared = tuple(number for number, *_ in rows), frozenset(name for _, name, _, shared in rows if shared)

    def shows(tab: str, number: int) -> bool:
        own = TAB_OF_GROUP.get(number // 1000)
        return own == tab or own is None and tab != "creatures"

    found = {}
    for tab in GOODS_TABS:
        pictures = tuple(drawn.get(name) if shows(tab, number) and first[name] == number else None
                         for number, name in zip(ids, names))
        missing = [name for number, name, picture in zip(ids, names, pictures)
                   if picture is None and name not in shared and shows(tab, number)]
        complete = len(missing) <= (1 - COMPLETE) * sum(shows(tab, number) for number in ids)
        found[tab] = LivingItems(names, quality, pictures, complete=complete, ordered=False, shared=shared, ids=ids)
    return MappingProxyType(found)
