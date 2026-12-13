"""LOCAL COMMIT: ``kanban.notify_artifacts`` decides which files a card's completion or
hand-off ping uploads to the subscriber's chat.

The owner's chat filled with probe logs (``*.out``) and notes (``*.md``) a review had declared
as artifacts, files nobody opens there. ``all`` keeps upstream's behaviour, ``media`` keeps
pictures/video/audio (the music and film deliverables) and drops logs, notes, scripts and diffs,
``none`` sends nothing.
"""
from __future__ import annotations

import asyncio

import pytest

from gateway import kanban_watchers as kw
from gateway.platforms.base import BasePlatformAdapter


class _Adapter:
    def __init__(self):
        self.documents, self.videos, self.images = [], [], []

    def extract_local_files(self, text):
        return [w for w in text.split() if w.startswith("/")], text

    async def send_document(self, *, chat_id, file_path, metadata=None):
        self.documents.append(file_path)

    async def send_video(self, *, chat_id, video_path, metadata=None):
        self.videos.append(video_path)

    async def send_multiple_images(self, *, chat_id, images, metadata=None):
        self.images.extend(url for url, _ in images)

    def sent(self):
        return sorted(p.rsplit("/", 1)[-1] for p in [*self.documents, *self.videos, *self.images])


@pytest.fixture
def files(tmp_path, monkeypatch):
    # The path validator is the media-delivery policy's job, tested elsewhere; here every real
    # file passes so only notify_artifacts decides.
    monkeypatch.setattr(BasePlatformAdapter, "filter_local_delivery_paths", staticmethod(lambda paths, session_key="": list(paths)))
    names = ["dmrun-rev7_t_x-102820.out", "pr24_body_r2.md", "probe.py", "shot.png", "clip.mp4", "take.mp3"]
    paths = []
    for name in names:
        p = tmp_path / name
        p.write_text("x")
        paths.append(str(p))
    return paths


def _deliver(monkeypatch, policy_cfg, paths, summary=""):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: policy_cfg)
    adapter = _Adapter()
    runner = kw.GatewayKanbanWatchersMixin()
    asyncio.run(runner._deliver_kanban_artifacts(
        adapter=adapter, chat_id="c", metadata={},
        event_payload={"artifacts": paths, "summary": summary}, task=None))
    return adapter


def test_default_sends_every_declared_file(monkeypatch, files):
    adapter = _deliver(monkeypatch, {"kanban": {}}, files)
    assert adapter.sent() == sorted(f.rsplit("/", 1)[-1] for f in files)


def test_media_drops_logs_notes_and_scripts(monkeypatch, files):
    adapter = _deliver(monkeypatch, {"kanban": {"notify_artifacts": "media"}}, files)
    assert adapter.sent() == ["clip.mp4", "shot.png", "take.mp3"]
    assert adapter.documents and all(p.endswith(".mp3") for p in adapter.documents)


def test_media_also_filters_paths_named_in_the_summary(monkeypatch, files):
    out_file, png = files[0], files[3]
    adapter = _deliver(monkeypatch, {"kanban": {"notify_artifacts": "media"}}, [], summary=f"see {out_file} and {png}")
    assert adapter.sent() == ["shot.png"]


@pytest.mark.parametrize("value", ["none", False, "NONE "])
def test_none_sends_nothing(monkeypatch, files, value):
    adapter = _deliver(monkeypatch, {"kanban": {"notify_artifacts": value}}, files)
    assert adapter.sent() == []


def test_unknown_value_sends_nothing(monkeypatch, files):
    adapter = _deliver(monkeypatch, {"kanban": {"notify_artifacts": "pictures"}}, files)
    assert adapter.sent() == []


@pytest.mark.parametrize("cfg,expected", [
    ({}, "all"), ({"kanban": None}, "all"), ({"kanban": {"notify_artifacts": None}}, "all"),
    ({"kanban": {"notify_artifacts": True}}, "all"), ({"kanban": {"notify_artifacts": "Media"}}, "media"),
])
def test_policy_reading(cfg, expected):
    assert kw._kanban_artifact_policy(cfg) == expected
