"""Turn public benchmarks into Model Lab packs.

    uv run --no-project --with pyarrow --with httpx python scripts/make-public-packs.py

The sources are pinned to a revision and a hash, so everybody gets the same files. The questions and the
correct answers are unchanged. What this script decides is the prompt around them, which
docs/BENCHMARK_METHODOLOGY.md describes. Run the backend's tests afterwards: they check the index of hashes
that this script writes.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as parquet

PACKS = Path(__file__).resolve().parent.parent / "backend" / "src" / "modellab" / "packs"
LETTERS = "ABCDEFGHIJ"

PARQUET = "-00000-of-00001.parquet"
SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453"),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe"),
}
HASHES = {
    "main/train": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    "main/test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "ARC-Challenge/train": "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
    "ARC-Challenge/test": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    "all/dev": "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f",
    "all/test": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
}

# The four areas of MMLU, as its authors group the subjects (categories.py in github.com/hendrycks/test).
MMLU_AREAS = {
    "STEM": """abstract_algebra astronomy college_biology college_chemistry college_computer_science
        college_mathematics college_physics computer_security conceptual_physics electrical_engineering
        elementary_mathematics high_school_biology high_school_chemistry high_school_computer_science
        high_school_mathematics high_school_physics high_school_statistics machine_learning""",
    "Humanities": """formal_logic high_school_european_history high_school_us_history
        high_school_world_history international_law jurisprudence logical_fallacies moral_disputes
        moral_scenarios philosophy prehistory professional_law world_religions""",
    "Social sciences": """econometrics high_school_geography high_school_government_and_politics
        high_school_macroeconomics high_school_microeconomics high_school_psychology human_sexuality
        professional_psychology public_relations security_studies sociology us_foreign_policy""",
    "Health, business and other": """anatomy business_ethics clinical_knowledge college_medicine
        global_facts human_aging management marketing medical_genetics miscellaneous nutrition
        professional_accounting professional_medicine virology""",
}


def rows(source: str, part: str) -> list[dict[str, Any]]:
    repo, revision = SOURCES[source]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{part}{PARQUET}"
    raw = httpx.get(url, follow_redirects=True, timeout=120).raise_for_status().content
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HASHES[part]:
        raise SystemExit(f"{url} has the hash {digest}, not the expected one.")
    return parquet.read_table(io.BytesIO(raw)).to_pylist()


def origin(source: str) -> dict[str, str]:
    repo, revision = SOURCES[source]
    return {"name": repo, "url": f"https://huggingface.co/datasets/{repo}", "revision": revision}


def options(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {' '.join(choice.split())}" for i, choice in enumerate(choices))


# -- GSM8K --------------------------------------------------------------------------------------------


def gsm8k() -> dict[str, Any]:
    def solve(row: dict[str, Any]) -> tuple[str, float]:
        steps, final = row["answer"].split("####")
        lines = [" ".join(line.split()) for line in re.sub(r"<<.*?>>", "", steps).strip().splitlines()]
        text = " ".join(line if line[-1] in ".!?:" else f"{line}." for line in lines if line)
        return f"{text} The answer is {final.strip()}.", float(final.replace(",", ""))

    examples = "".join(
        f"Question: {' '.join(row['question'].split())}\nAnswer: {solve(row)[0]}\n\n"
        for row in rows("gsm8k", "main/train")[:5]
    )
    items = []
    for number, row in enumerate(rows("gsm8k", "main/test"), 1):
        value = solve(row)[1]
        items.append(
            {
                "id": f"gsm8k-{number:04}",
                "category": "math",
                "text": " ".join(row["question"].split()),
                "grader": "number",
                "expected": int(value) if value.is_integer() else value,
            }
        )
    return {
        "schema": "modellab.pack/1",
        "id": "gsm8k",
        "version": "1.0.0",
        "name": "GSM8K",
        "license": "MIT",
        "authors": ["Karl Cobbe and others, OpenAI"],
        "source": origin("gsm8k"),
        "description": "Grade-school math word problems that take two to eight steps. The model writes out "
        "its steps, and the final number counts.",
        "categories": [
            {
                "id": "math",
                "name": "Math word problems",
                "group": "Math",
                "prefix": examples + "Question: ",
                "suffix": "\nAnswer:",
                "stop": ["\nQuestion:", "\n\n"],
                "max_tokens": 400,
            }
        ],
        "items": items,
    }


# -- ARC ----------------------------------------------------------------------------------------------


def arc() -> dict[str, Any]:
    def ask(row: dict[str, Any]) -> tuple[str, str]:
        labels = row["choices"]["label"]
        text = f"{' '.join(row['question'].split())}\n{options(row['choices']['text'])}"
        return text, LETTERS[labels.index(row["answerKey"])]  # some questions count from 1 instead of A

    worked = []
    for row in rows("arc", "ARC-Challenge/train")[:5]:
        text, letter = ask(row)
        worked.append(f"Question: {text}\nAnswer: {letter}\n\n")
    items = []
    for number, row in enumerate(rows("arc", "ARC-Challenge/test"), 1):
        text, letter = ask(row)
        items.append(
            {
                "id": f"arc-{number:04}",
                "category": "science",
                "text": text,
                "grader": "choice",
                "expected": letter,
            }
        )
    return {
        "schema": "modellab.pack/1",
        "id": "arc-challenge",
        "version": "1.0.0",
        "name": "ARC-Challenge",
        "license": "CC-BY-SA-4.0",
        "authors": ["Peter Clark and others, Allen Institute for AI"],
        "source": origin("arc"),
        "description": "Science questions from school exams that simple word matching gets wrong. "
        "Multiple choice.",
        "categories": [
            {
                "id": "science",
                "name": "Science questions",
                "group": "Science",
                "prefix": "".join(worked) + "Question: ",
                "suffix": "\nAnswer:",
                "stop": ["\n"],
                "max_tokens": 4,
            }
        ],
        "items": items,
    }


# -- MMLU ---------------------------------------------------------------------------------------------


def mmlu() -> dict[str, Any]:
    def ask(row: dict[str, Any]) -> tuple[str, str]:
        return f"{row['question'].strip()}\n{options(row['choices'])}", LETTERS[row["answer"]]

    dev = rows("mmlu", "all/dev")
    test = rows("mmlu", "all/test")
    categories, items = [], []
    for area, subjects in MMLU_AREAS.items():
        for subject in sorted(subjects.split()):
            title = subject.replace("_", " ").replace(" us ", " US ")
            title = title.replace("us foreign", "US foreign")
            worked = "".join("{}\nAnswer: {}\n\n".format(*ask(r)) for r in dev if r["subject"] == subject)
            categories.append(
                {
                    "id": subject.replace("_", "-"),
                    "name": title[0].upper() + title[1:],
                    "group": area,
                    "prefix": "The following are multiple choice questions (with answers) about "
                    f"{subject.replace('_', ' ')}.\n\n{worked}",
                    "suffix": "\nAnswer:",
                    "stop": ["\n"],
                    "max_tokens": 4,
                }
            )
            for number, row in enumerate((r for r in test if r["subject"] == subject), 1):
                text, letter = ask(row)
                items.append(
                    {
                        "id": f"{subject.replace('_', '-')}-{number:04}",
                        "category": subject.replace("_", "-"),
                        "text": text,
                        "grader": "choice",
                        "expected": letter,
                    }
                )
    assert len(categories) == 57 and len(items) == len(test), (len(categories), len(items), len(test))
    return {
        "schema": "modellab.pack/1",
        "id": "mmlu",
        "version": "1.0.0",
        "name": "MMLU",
        "license": "MIT",
        "authors": ["Dan Hendrycks and others"],
        "source": origin("mmlu"),
        "description": "Knowledge questions from 57 subjects, from elementary mathematics to professional "
        "law. Multiple choice, with five worked examples per subject.",
        "categories": categories,
        "items": items,
    }


def main() -> None:
    for build in (gsm8k, arc, mmlu):
        pack = build()
        path = PACKS / f"{pack['id']}-{pack['version']}.json"
        head = {k: v for k, v in pack.items() if k != "items"}
        # One question per line, so that a change to one shows up as one changed line.
        lines = ",\n".join(json.dumps(item, ensure_ascii=False) for item in pack["items"])
        text = json.dumps(head, ensure_ascii=False, indent=1)[:-2] + f',\n "items": [\n{lines}\n ]\n}}\n'
        assert json.loads(text) == pack
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{path.name}: {len(pack['items'])} questions, {path.stat().st_size / 1e6:.1f} MB")
    index = {}
    for path in sorted(PACKS.glob("*-*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        index[path.name] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    (PACKS / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
