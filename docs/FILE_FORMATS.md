# File formats

All files are UTF-8. Nothing in them is ever executed.

## Benchmarks

A benchmark is a JSON file with the schema `modellab.pack/1`. Create one in the Benchmark Creator and export it, or write it by hand
and import it there.

```json
{
  "schema": "modellab.pack/1",
  "id": "my-pack",
  "version": "1.0.0",
  "name": "My pack",
  "description": "What it tests",
  "license": "CC-BY-4.0",
  "authors": ["Your name"],
  "categories": [
    {
      "id": "facts",
      "name": "Facts",
      "group": "Knowledge",
      "prefix": "Question: What is the capital of Canada?\nAnswer: Ottawa\n\nQuestion: ",
      "suffix": "\nAnswer:",
      "stop": ["\n"],
      "max_tokens": 24
    }
  ],
  "items": [
    {
      "id": "facts-0001",
      "category": "facts",
      "text": "Who painted The Night Watch?",
      "grader": "text",
      "expected": ["Rembrandt", "Rembrandt van Rijn"]
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `id` | Lowercase letters, digits and hyphens. Stays the same for every version |
| `version` | Three numbers. Different content needs a different version |
| `license`, `authors`, `source` | Who wrote the questions and what others may do with them. `source` has `name`, `url` and `revision` |
| `categories[].group` | The area that a category belongs to, for example Reasoning |
| `prefix`, `suffix` | The model gets `prefix + text + suffix`, and nothing else |
| `stop` | Up to four texts that end an answer |
| `max_tokens` | The longest possible answer, up to 8,192 |
| `grader` | How the answer is checked, see below |

| `grader` | `expected` |
| --- | --- |
| `text` | A list of accepted answers |
| `number` | A number |
| `choice` | One capital letter. The options are part of `text`, one per line, for example `A. Mars` |
| `output` | A text that has to match exactly |

[BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) explains the four rules.

### Fingerprint

A benchmark is identified by the SHA-256 of its content: the JSON with sorted keys, without spaces between parts, and with characters
written as they are instead of as `\u` codes. Formatting doesn't matter, every word does. In Python:

```python
import hashlib, json
text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
hashlib.sha256(text.encode("utf-8")).hexdigest()
```

Every result stores this value, so a score always points at the exact questions behind it.

## Tables

The Benchmark Creator also imports CSV. The first line names the columns. Commas, semicolons and tabs work as separators.

```
question,answer,category
Capital of Peru?,Lima,Geography
What is 12 * 12?,144,Math
```

| Column | Meaning |
| --- | --- |
| `question` | Needed |
| `answer` | Needed. Several accepted answers are separated by `\|` |
| `category` | Sorts the questions into categories |
| `A`, `B`, `C` … | Options. They make a question multiple choice, and `answer` is a letter or the text of an option |
| `grader` | One of the four above. Without it, numbers are checked as numbers and everything else as a short answer |
| `id` | Your own name for a question |

## Results

The JSON export of a run has the schema `modellab.run/1`. It is meant to be enough to check a result or to repeat it.

| Part | Content |
| --- | --- |
| `run.pack` | The benchmark with its version and fingerprint |
| `run.settings` | Sample (`per_category`, null for everything), context, temperature, seed, version of the grading rules |
| `run.hardware` | Processor, memory, graphics cards, driver, system |
| `run.app_version` | The version of Model Lab |
| `run.questions` | Every prompt exactly as it was sent, and the expected answer |
| `run.models[].model` | Name, repository, revision, file fingerprint, precision, license, kind |
| `run.models[].engine` | Engine, version, device, context and everything the engine said about itself |
| `run.models[].results` | Every answer with its grade, token counts and times |
| `run.models[].score`, `categories`, `areas`, `speed` | Computed from the results |
| `run.pairs`, `run.differences` | Comparisons of two models, and conditions that weren't the same |

Folder names are left out, because they can contain user and server names. `gen_tps` and `prompt_tps` are tokens per second for writing
and reading, and times end in `_ms` for milliseconds.

The file fingerprint starts with `quick-sha256:`. It covers the size, the beginning and the end of each weight file, so that large models
don't have to be read completely.

The CSV export has one line per answer. Cells that a spreadsheet would run as a formula begin with an apostrophe.

## Conversations

The playground saves conversations as Markdown. Through the local API they are also available as JSON with the schema
`modellab.conversation/1`.
