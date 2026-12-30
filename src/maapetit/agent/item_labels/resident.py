"""One bounded latest-frame mailbox. Never capture, focus or operate the game here."""

from __future__ import annotations

import json
import logging
from threading import Event, Lock, Thread
import time

from maapetit.agent.client_events import _write_event_line
from maapetit.agent.runtime_paths import data_directory
from maapetit.paths import app_root

from .session import Session
from .vision import Matcher


def report(data):
    # One stdout record, demultiplexed by the resident client before logging.
    # No frames, account or search text leave the worker.
    _write_event_line("__MAAPETIT_LABELS_V1__" + json.dumps(data, ensure_ascii=False, separators=(",", ":")))


class ResidentLabels:
    def __init__(self, hwnd: int, pairs: bool):
        self.hwnd = hwnd
        self.pairs = pairs
        self.interval = 0.20
        self.stop = Event()
        self.lock = Lock()
        self.latest = None
        self.failure = None
        self.thread = Thread(target=self._run, name="resident-labels", daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.latest = (time.monotonic(), frame)

    def check(self):
        if self.failure:
            raise RuntimeError("物品名识别已停止，请检查图标包和窗口设置") from self.failure

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
        if self.thread.is_alive():
            logging.warning("物品名识别正在结束上一次图像处理")
        report(None)

    def _run(self):
        try:
            from .window import Window
            from maapetit.agent.recipe_hint_window import configure_dpi, restore_dpi

            root = app_root()
            engine = Matcher(root)
            path = data_directory(root) / "config/item-labels-collection.json"
            scanner = Session(root, path, engine, self.pairs)
            if self.stop.is_set():
                return
            dpi = configure_dpi()
            try:
                window = Window(self.hwnd)
                try:
                    self._serve(scanner, window, engine)
                finally:
                    window.close()
            finally:
                restore_dpi(dpi)
        except Exception as exc:
            self.failure = exc
            logging.exception("物品名浮窗异常")

    def _serve(self, scanner, window, engine):
        memory = scanner.memory
        last = None
        published = fresh = 0.0
        toggle = 0
        view = None
        while not self.stop.wait(0.012):
            now = time.monotonic()
            if window.pump(scanner.mode, self.pairs, memory.clear):
                toggle += 1
            with self.lock:
                incoming, self.latest = self.latest, None
            focused = window.active()
            if not focused or window.paused:
                view = None
            elif window.editor:
                # The controller no longer has focus. Filter the last visible
                # labels as the user types, without observing another frame.
                pass
            elif incoming is not None:
                fresh, frame = incoming
                if frame is None:
                    view = None
                else:
                    area, tags = scanner.read(frame)
                    view = area, (frame.shape[1], frame.shape[0]), tags
            if not window.editor and now - fresh > 0.55:
                view = None
            if view is None or self.stop.is_set():
                if scanner.mode != "-":
                    scanner.suspend()
                window.hide()
            else:
                area, size, tags = view
                window.paint(area, size, scanner.mode, tags, engine.flowers.colors)
            self.interval = 0.04 if scanner.mode != "-" else 0.20
            if self.stop.is_set() or now - published < 0.16:
                continue
            state = (
                "paused"
                if window.paused
                else "background"
                if not focused
                else "waiting"
                if view is None
                else scanner.mode
            )
            packet = dict(
                state=state,
                toggle=toggle,
                labels=len(view[2]) if view else 0,
                complete=engine.complete,
                unsaved=memory.unsaved,
                keys=sorted(window.conflicts),
                hover=window.hover,
                stock=memory.flowers.counts.copy() if memory.flowers else None,
            )
            if packet != last or now - published >= 3:
                report(packet)
                published, last = now, packet
