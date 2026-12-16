# How scores are made

## The benchmarks

| Benchmark | Questions | What is asked | Where it comes from |
| --- | --- | --- | --- |
| CAS Core Check 1.0.0 | 60 | Short questions on knowledge, reading, math, logic, patterns and code | Written for Model Lab |
| ARC-Challenge 1.0.0 | 1,172 | Science questions from school exams, multiple choice | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), test set |
| GSM8K 1.0.0 | 1,319 | Math word problems that take two to eight steps | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), test set |
| MMLU 1.0.0 | 14,042 | Knowledge from 57 subjects, multiple choice | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), test set |

`scripts/make-public-packs.py` builds the last three from fixed revisions of these datasets and checks the hash of every file it
reads. The wording of the questions is unchanged. Options are always lettered A, B, C and so on, while some ARC questions count from 1.
The worked examples come from the datasets' own training or development sets.

The automated tests recompute the math and pattern answers of the CAS Core Check, run its ten programs, and confirm that its two
puzzles have exactly one solution.

## How a model is asked

Every model gets exactly the same text, as plain completion, without a chat template.

| Benchmark | Before the question | The answer ends |
| --- | --- | --- |
| CAS Core Check | Two or three worked examples | At the end of the line. Math: at an empty line or the next question, after 256 tokens at most |
| ARC-Challenge | Five examples | At the end of the line, after 4 tokens at most |
| GSM8K | Five examples with their steps | At an empty line or the next question, after 400 tokens at most |
| MMLU | Five examples from the same subject | At the end of the line, after 4 tokens at most |

- The most likely token is always taken (temperature 0), so a run can be repeated.
- All other sampling settings are switched off explicitly. Engines and model repositories ship their own defaults, and those would
  otherwise differ from model to model.
- Each question is answered from scratch. Nothing is reused from the question before it.
- One practice answer is discarded before the first question, so loading effects don't count.

Servers you add yourself keep some control. Ollama reuses the beginning of earlier prompts, which shortens its time to the first
token. A server that only knows the OpenAI API may apply a repetition penalty of its own. The result page lists what applies to a
run.

Instruction-tuned models can do worse here than in their own chat format. Compare them with each other, not with base models. The
app points this out when both kinds are in one run.

Greedy answers are repeatable on the same engine, build and device. Another device or build can round differently and change an
answer now and then.

### Published scores differ

Scores for MMLU, GSM8K and ARC depend on the prompt, the number of examples and the way of reading the answer. Many published
numbers compare the probability of each option and never let the model write. Model Lab lets every model write its answer. So compare
models within Model Lab, and don't expect the same number as in a paper.

## Samples

A run can use all questions or the first few of each category. The choice of questions is fixed, and a smaller sample is always part
of a larger one. That is why the leaderboard can compare a long run with a short one, on the questions they share.

## How an answer is graded

Four rules, in `backend/src/modellab/bench/grade.py`. The same output always gets the same grade.

- **Short answer.** Only the first line counts. Case, accents, quotation marks, a leading “the”, “a” or “an” and punctuation at the
  ends are ignored. The answer is right if it is one of the accepted answers or starts with one: “Kepler, in 1609” passes for
  “Kepler”. “60” does not pass for “6”.
- **Number.** The number after the last “the answer is”, or the last number if the phrase is missing.
- **Multiple choice.** The letter that the first line begins with, if it stands alone: “B”, “(B)” and “B. Paris” are B. “The answer
  is B” counts as well. In “A dog barks”, the A is not a choice.
- **Exact output.** Case-sensitive. Only spacing between parts is ignored.

An answer that reaches the length limit is graded as it stands, and the app marks it as cut off. Every run stores the version of these
rules.

## What the numbers mean

- **Score.** Correct answers out of all questions asked. Every question counts the same, in the total and in each area.
- **Likely range.** A 95% Wilson interval. It says how far the score could be from the model's true rate on questions like these.
- **Chance.** For two models, an exact McNemar test on the questions where only one of them was right. The app says that a gap may be
  chance unless that probability is below 5%. With several models this is checked for each pair without a correction, so a single low
  value among many pairs is weak evidence.
- **Speed.** The median over all answers, as the engine reports it.
- **Memory.** What the model took on the graphics card, or the memory of its process if it ran on the processor.

| Questions | Accurate to about |
| --- | --- |
| 60 | 13 points |
| 250 | 6 points |
| 1,000 | 3 points |
| 14,042 | 1 point |

A question without an answer, because the engine failed, counts as missing and not as wrong. The totals then cover different
questions, and the app says so.

## The leaderboard

It lists the newest complete result of every model on every engine. Two results are in the same table only if they answer the same
questions, identified by the hash of the benchmark and the sample. Runs with unanswered questions are left out and counted below the
table. For every model behind the first one, the app says whether the gap may be chance.

## Blind comparisons

You send one prompt to two to four models and vote for the best answer.

- The order on the screen and the order in which the models run are drawn at random, independently of each other.
- Until you vote, the interface doesn't receive the names, speeds and memory use. All answers appear together, and the status bar hides
  the hardware readings, because loading time and memory would give models away.
- A blind vote is final. Votes that were given with the names visible are kept but not counted.
- The app shows how often the longest answer won. People tend to prefer long answers.

This is an opinion, not a measurement, and the app never mixes it with scores.

## Limits

- The questions are public. A model that saw them in training can score higher than it deserves.
- Nothing here measures creativity, long context, safety, conversation or how well a model can be fine-tuned.
- All included benchmarks are in English.
- The CAS Core Check can separate a strong model from a weak one. It can't rank similar models.
