"""Reports and scorecards: safe, complete, and only from saved answers."""

from __future__ import annotations

import re
import struct
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
from conftest import until

from modellab import render
from modellab.bench import pack as packs
from modellab.bench import pages, report
from modellab.inference.base import EngineError
from modellab.services import Services

EVIL = '<script>alert(1)</script><img src=x onerror="alert(2)">'
NEEDS_BROWSER = pytest.mark.skipif(render.find_browser() is None, reason="no Edge or Chrome here")


def add_model(lab: Services, gguf_file: Path, n: int) -> str:
    copy = gguf_file.with_name(f"Model-{n}.gguf")
    copy.write_bytes(gguf_file.read_bytes() + b"\0" * n)
    return lab.library.add_path(copy, name=f"Model {n} {EVIL}")["id"]


async def a_run(
    lab: Services, gguf_file: Path, scripted, pack: packs.Pack | None = None, models: int = 2
) -> str:
    sha256 = lab.packs.offered()[0]["sha256"]
    if pack:
        lab.packs.keep(pack, origin="own")
        sha256 = pack.sha256
    ids = [add_model(lab, gguf_file, n) for n in range(models)]
    run_id = lab.bench.create(pack_sha256=sha256, model_ids=ids)
    await until(lambda: lab.db.one("SELECT state FROM runs WHERE id = ?", (run_id,))["state"] == "done")
    return run_id


def large_pack(questions: int) -> packs.Pack:
    categories = [
        {
            "id": f"c{n}",
            "name": f"Subject {n}",
            "group": f"Area {n % 3}",
            "prefix": "",
            "suffix": "=",
            "stop": ["\n"],
        }
        for n in range(20)
    ]
    items = [
        {
            "id": f"q{n}",
            "category": f"c{n % 20}",
            "text": f"{n} {EVIL}",
            "grader": "number",
            "expected": n % 2,
        }
        for n in range(questions)
    ]
    raw = {"schema": packs.SCHEMA, "id": "big", "version": "1.0.0", "name": "Big", "categories": categories}
    source = {"name": "A public set", "url": "https://example.org/?a=1&b=2", "revision": "1"}
    return packs.parse({**raw, "items": items, "source": source, "authors": ["A", "B", "C", "D"]})


def make(lab: Services, run_id: str) -> tuple[str, str]:
    detail = report.run_detail(lab.db, lab.packs, run_id)
    return (
        pages.report_page(detail, report.answers_by_question(lab.db, lab.packs, run_id)),
        pages.card_page(detail),
    )


class Tags(HTMLParser):
    """Collects what a browser would see, and checks that every tag is closed."""

    EMPTY = {"meta", "img", "br"}

    def __init__(self, html: str):
        super().__init__()
        self.seen: list[tuple[str, dict]] = []
        self.open: list[str] = []
        self.text = ""
        self.feed(html)
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        self.seen.append((tag, dict(attrs)))
        if tag not in self.EMPTY:
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text += data


async def test_everything_untrusted_stays_text(lab: Services, gguf_file: Path, scripted):
    scripted.answer = staticmethod(lambda prompt: EVIL)
    run_id = await a_run(lab, gguf_file, scripted, large_pack(40))
    for html in make(lab, run_id):
        page = Tags(html)
        assert not {tag for tag, _ in page.seen} & {"script", "iframe", "object", "link", "form"}
        assert not any(name.startswith("on") for _, attrs in page.seen for name in attrs)
        assert all(attrs["src"].startswith("data:") for tag, attrs in page.seen if tag == "img")
        assert "<script>alert(1)" in page.text  # shown as the text that it is
        assert "default-src 'none'" in html
        assert not re.search(r"url\((?!data:)", html)


async def test_a_report_has_what_is_needed_to_judge_and_repeat_it(lab: Services, gguf_file: Path, scripted):
    run_id = await a_run(lab, gguf_file, scripted)
    detail = report.run_detail(lab.db, lab.packs, run_id)
    text = Tags(make(lab, run_id)[0]).text
    for needed in (
        detail["headline"],
        detail["pack"]["sha256"][:16],
        detail["models"][0]["model"]["fingerprint"],
        "CAS Core Check 1.0.0, all 60 questions",
        "temperature 0",
        "4,096 tokens of context",
        "Wilson",
        "McNemar",
        "only large differences",
        "scripted 1, on the processor",
        "Which element has the atomic number 26?",
    ):
        assert needed in text, needed
    assert str(gguf_file.parent) not in text


async def test_a_model_without_answers_is_named_and_not_scored(
    lab: Services, gguf_file: Path, scripted, monkeypatch
):
    real = scripted.load

    async def load(self, options):
        if len(scripted.instances) == 1:
            raise EngineError("There wasn't enough memory.")
        return await real(self, options)

    monkeypatch.setattr(scripted, "load", load)
    run_id = await a_run(lab, gguf_file, scripted, large_pack(40))
    detail = report.run_detail(lab.db, lab.packs, run_id)
    html, card = make(lab, run_id)
    text = Tags(html).text
    assert f"Model 0 {EVIL} is not in this report, because it gave no answers. There wasn't enough" in text
    assert html.count('<div class="strip" ') == card.count('<div class="strip" ') == 1
    assert "0 of 0" not in text
    assert len(detail["models"]) == 2  # the result itself still has both


async def test_long_runs_stay_readable(lab: Services, gguf_file: Path, scripted):
    scripted.answer = staticmethod(lambda prompt: "1" if len(scripted.instances) == 1 else "0")
    run_id = await a_run(lab, gguf_file, scripted, large_pack(1000))
    detail = report.run_detail(lab.db, lab.packs, run_id)
    assert detail["questions"]["per_column"] == 9
    assert [g["name"] for g in detail["questions"]["groups"]] == ["Area 0", "Area 1", "Area 2"]
    html = make(lab, run_id)[0]
    page = Tags(html)
    assert "All 20 subjects" in page.text
    assert "100 of 1,000" in page.text  # the questions that tell the two models apart, not all of them
    assert "A, B and C and others" in page.text
    assert len(html) < 400_000


async def test_the_strip_heights_are_the_share_of_right_answers(lab: Services, gguf_file: Path, scripted):
    scripted.answer = staticmethod(lambda prompt: "1")
    run_id = await a_run(lab, gguf_file, scripted, large_pack(240), models=1)
    detail = report.run_detail(lab.db, lab.packs, run_id)
    html = pages.strips(detail, pages.COLORS)
    shares = [float(s) for s in re.findall(r"--share:([\d.]+)", html)]
    empty = html.count("<i></i>")
    assert len(shares) + empty == sum(-(-g["count"] // 2) for g in detail["questions"]["groups"])
    assert sum(shares) * 2 == pytest.approx(detail["models"][0]["score"]["passed"], abs=2)


@NEEDS_BROWSER
async def test_pdf_and_picture(lab: Services, gguf_file: Path, scripted):
    page, card = make(lab, await a_run(lab, gguf_file, scripted))
    pdf = render.pdf(page, "letter")
    assert pdf.startswith(b"%PDF") and b"/MediaBox [0 0 612 792]" in pdf
    png = render.picture(card, *pages.CARD_SIZE)
    assert struct.unpack(">II", png[16:24]) == (2400, 1260)


def test_without_a_browser_there_is_a_way_out(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(render, "find_browser", lambda: None)
    with pytest.raises(render.RenderError, match="Save the report as a web page"):
        render.pdf("<p>", "a4")


def test_a_browser_that_does_not_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    broken = tmp_path / "browser"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    monkeypatch.setattr(render, "find_browser", lambda: broken)
    with pytest.raises(render.RenderError, match="could not create the file"):
        render.pdf("<p>", "a4")


def test_a_crashed_browser_leaves_nothing_running(tmp_path: Path):
    profile = tmp_path / "modellab-a1b2c3"
    waiting = [sys.executable, "-c", "import time; time.sleep(60)"]
    helper = subprocess.Popen([*waiting, f"--user-data-dir={profile}"])
    stranger = subprocess.Popen(waiting)
    try:
        render._end_helpers(profile)
        assert helper.wait(5) is not None
        assert stranger.poll() is None
    finally:
        helper.kill()
        stranger.kill()
