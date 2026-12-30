"""Resident inventory logic with synthetic frames, no game or network."""

import json
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import cv2
import numpy as np
import pytest

from maapetit.agent.item_labels.inventory import Collection, FlowerScan, Flowers
from maapetit.agent.item_labels import vision as r
from maapetit.agent.item_labels.session import Session, layouts
from maapetit.agent.item_labels.resident import ResidentLabels
from maapetit.agent.living_icons import living_items

ROOT = Path(__file__).resolve().parents[1]


class FlowerScanTests(unittest.TestCase):
    def setUp(self):
        self.memory = Collection(ROOT)
        self.scan = FlowerScan(Flowers(ROOT / "resource/data"))
        self.memory.flowers = self.scan
        self.view = np.zeros((700, 1280, 3), np.uint8)
        self.memory.counts.bag = self.memory.counts.build = lambda v, x, y: int(v[y + 20, x + 20, 0]) or None
        self.tick = 0

    def read(self, items, mode="E", offset=0, repeats=3, tab=None, step=0.15):
        labels = []
        self.view.fill(0)
        if tab is not None:
            self.view[285:291, 778:818] = (96, 213, 251)
            cv2.circle(self.view, (tab, 331), 24, (96, 228, 251), -1)
        for i, (name, qty) in enumerate(items):
            x, y = 70 + i * 87 + offset, 405
            labels.append((x, y, name))
            self.view[y + 20, x + 20] = qty
        for _ in range(repeats):
            self.tick += step
            self.memory.observe(self.view, mode, labels, now=self.tick)

    def test_separate_sources_and_stack_updates(self):
        items = [
            ("粉月季", 8),
            ("粉月季株", 3),
            ("粉月季花苞", 4),
            ("粉月季种子", 15),
            ("粉月季盆栽", 23),
            ("菠萝种子", 60),
            ("丰硕茄子株", 17),
        ]
        self.read(items, "B")
        self.assertEqual(self.scan.counts, {"粉月季种子": 15})
        self.read(items)
        self.assertEqual(self.scan.counts, {"粉月季株": 3, "粉月季花苞": 4, "粉月季种子": 15})
        self.assertTrue(self.scan.changed)
        self.scan.changed = False
        self.read(items, "S")
        self.assertFalse(self.scan.changed)
        self.read([("粉月季株", 2)])
        self.read([("粉月季株", 1)], repeats=1)
        self.assertEqual(self.scan.counts["粉月季株"], 2)
        self.read([("粉月季株", 1)])
        self.assertEqual(self.scan.counts["粉月季株"], 1)
        self.read([("粉月季株", 99), ("粉月季株", 7)])
        self.assertEqual(self.scan.counts["粉月季株"], 106)
        self.memory.clear()
        self.assertFalse(self.scan.counts)
        self.assertTrue(self.scan.changed)

    def test_closing_gap_and_offscreen(self):
        a, b, c, d = ("白百合株", 10), ("青百合花苞", 1), ("黄百合株", 3), ("红帝王花株", 2)
        self.read([a, b, c, d])
        self.read([b, c, d])
        self.assertEqual(self.scan.counts[a[0]], 10)
        self.read([a, b, c, d])
        self.read([a, c, d])
        self.assertEqual(self.scan.counts[b[0]], 0)
        self.assertEqual(self.memory.known[b[0]], 1)
        self.read([a, b, c, d])
        self.assertEqual(self.scan.counts[b[0]], 1)

    def test_gap_after_placement_and_unreadable_neighbours(self):
        a, b, c = ("杉树", 20), ("青百合花苞", 1), ("竹子", 7)
        self.read([a, b, c])
        # Placing an item can hide the toolbar and reset the tracker.
        r.Tracker(None, self.memory).reset()
        self.read([("杉树", 0), ("竹子", 0)], offset=2)
        self.assertEqual(self.scan.counts[b[0]], 0)
        self.assertEqual(self.memory.known[b[0]], 1)
        self.assertTrue(self.scan.changed)
        self.read([a, b, c])
        self.assertEqual(self.scan.counts[b[0]], 1)

    def test_last_stack_pending_and_recovery(self):
        a, b = ("白百合株", 5), ("青百合花苞", 1)
        self.read([a, b])
        self.scan.changed = False
        self.read([a], repeats=2)
        self.assertFalse(self.scan.changed)  # one stable sample is insufficient
        self.read([a], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], -1)
        self.assertEqual(self.memory.known[b[0]], 1)
        self.read([a, b])
        self.assertEqual(self.scan.counts[b[0]], 1)
        self.read([a, (b[0], 0)], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], 1)
        self.read([a, (b[0], 0)], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], -1)
        self.read([a, (b[0], 4)])
        self.assertEqual(self.scan.counts[b[0]], 4)

    def test_scroll_and_category_are_not_depletion(self):
        a, b, c = ("白百合株", 1), ("青百合花苞", 1), ("黄百合株", 2)
        self.read([a, b, c], "S")
        self.read([b, c], "S")
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([a, b, c])
        self.read([a, b], offset=14)
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([a, b, c], tab=55)
        self.read([a, c], tab=264)
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([], tab=55)
        self.assertEqual(self.scan.counts, dict([a, b, c]))
        self.read([a, b, c], tab=264)
        self.read([b, c], tab=264)
        self.assertEqual(self.scan.counts[a[0]], -1)  # horizontal change on vertical list

    def test_lone_stack(self):
        a = ("黄百合株", 2)
        self.read([a], tab=264)
        self.read([], tab=264, repeats=1)
        self.assertEqual(self.scan.counts[a[0]], 2)
        self.read([], tab=264)
        self.assertEqual(self.scan.counts[a[0]], -1)
        self.read([a], tab=264)
        self.assertEqual(self.scan.counts[a[0]], 2)
        self.memory.clear()
        self.read([], tab=264)
        self.assertFalse(self.scan.counts)

    def test_last_pair_rechecked_quickly(self):
        a, b = ("白百合株", 10), ("青百合花苞", 3)
        self.read([a, b])
        self.read([a, (b[0], 2)], repeats=1)
        self.assertEqual(self.scan.counts[b[0]], 3)
        self.assertTrue(self.scan.rechecking)
        self.read([a, (b[0], 2)], repeats=1, step=0.06)
        self.assertEqual(self.scan.counts[b[0]], 2)
        self.assertFalse(self.scan.rechecking)
        self.read([a], step=0.06)
        self.assertEqual(self.scan.counts[b[0]], -1)

    def test_motion_does_not_write_shop(self):
        for offset in (10, 16, 20, 28, 40):
            self.read([("白冰凌花苞", 3), ("白冰凌花株", 6)], "S", offset, 1)
        self.assertEqual(self.scan.counts, {"白冰凌花苞": 3, "白冰凌花株": 6})
        self.assertFalse(self.memory.known)


def test_native_and_tall():
    assert len(list(layouts(3840, 2160))) == 1
    assert any((area.width, area.height) == (1280, 800) for area in layouts(2560, 1600))
    assert any(area.width == 1280 for area in layouts(3440, 1440))


def test_no_living_pack(tmp_path):
    groups = living_items(pack=tmp_path / "missing.npz", icons=tmp_path)
    engine = r.Matcher(ROOT, living=groups)
    assert not engine.complete
    assert engine.card(np.full((720, 1280, 3), 230, np.uint8), 200.0, 200.0) is None
    session = Session(ROOT, None, engine, False)
    assert session.memory.flowers is None
    assert session.read(np.zeros((720, 1280, 3), np.uint8))[1] == []
    assert "银杏树" in engine.flowers.plant_names
    assert "黄百合种子" in engine.seeds.names


def test_latest_frame_and_worker_failure():
    worker = ResidentLabels(1, False)
    worker.submit("old")
    worker.submit("new")
    assert worker.latest is not None and worker.latest[1] == "new"
    worker.failure = ValueError("bad pack")
    with pytest.raises(RuntimeError):
        worker.check()
    with patch("maapetit.agent.item_labels.resident.report") as send:
        worker.close()
        send.assert_called_once_with(None)


@pytest.mark.parametrize("group", ["plants", "seeds", "crops"])
def test_label_sources(group):
    sources = json.loads((ROOT / "build/item-labels.lock.json").read_bytes())[group]
    with np.load(ROOT / f"resource/data/label_{group}.npz", allow_pickle=False) as atlas:
        assert atlas["names"].tolist() == [name for name, _, _ in sources]
        assert atlas["icons"].shape == (len(sources), 48, 48, 4)
        assert atlas["icons"].dtype == np.uint8
    for _, url, digest in sources:
        assert url.startswith("https://patchwiki.biligame.com/images/xbgd/")
        assert len(bytes.fromhex(digest)) == 32


def test_resident_keeps_the_visible_grid_while_typing_but_hides_on_focus_loss():
    # Feed a single slot, let Ctrl+D toggle the client, focus the search box
    # for longer than the stale-frame timeout, then switch to another app.
    worker = ResidentLabels(1, True)
    worker.latest = (10.0, np.zeros((720, 1280, 3), np.uint8))
    scanner = Mock(mode="S")
    scanner.memory.unsaved = False
    scanner.memory.flowers.counts = {"青月季株": 2}
    scanner.read.return_value = ("area", [(70, 650, "青月季株")])
    engine = Mock(complete=True)
    window = Mock(paused=False, hover=False, conflicts=set(), editor=None)
    window.active.side_effect = (True, True, False)

    def pump(mode, pairs, clear):
        assert mode == "S" and pairs
        window.editor = 2 if window.pump.call_count == 2 else None
        return window.pump.call_count == 1

    window.pump.side_effect = pump
    with (
        patch.object(worker.stop, "wait", side_effect=[False, False, False, True]),
        patch("maapetit.agent.item_labels.resident.time.monotonic", side_effect=[10.1, 11.0, 11.4]),
        patch("maapetit.agent.item_labels.resident.report") as send,
    ):
        worker._serve(scanner, window, engine)
    scanner.read.assert_called_once()
    assert window.paint.call_count == 2
    window.hide.assert_called_once()
    assert [(p.args[0]["state"], p.args[0]["toggle"], p.args[0]["labels"]) for p in send.call_args_list] == [
        ("S", 1, 1),
        ("background", 1, 0),
    ]
    assert send.call_args.args[0]["stock"] == {"青月季株": 2}
