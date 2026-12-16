# Contributing

Thank you for helping. Reports, questions, translations of error messages into plain words and code are all welcome.

## Reporting a problem

Open an issue with the bug report form. The most useful parts are the version, your hardware, what you did, and the log files. Settings has a
button that opens their folder. They contain file paths but no prompts or answers, so remove names that you don't want to share.

Security problems belong in a mail to contact@commonadaptivesystems.com, not in a public issue.

## Suggesting something

Describe what you want to find out or do, not only the button that is missing. For a new public benchmark, please name its license and how its
answers are checked. Model Lab can only include benchmarks that allow redistribution, and only ones that fixed rules can grade.

## Changing the code

1. For anything larger than a fix, open an issue first, so that nobody works in vain.
2. [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) explains how to build and test. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows where things are.
3. Add a test that fails without your change.
4. Run `uv run pytest`, `uv run ruff check . ../scripts` and `uv run ruff format --check . ../scripts` in `backend`, and `npm test` and `npm run build` in `app`.
5. Open a pull request that says what changes for the user.

Some rules protect what people rely on:

- No network access that the user didn't ask for.
- No scores that don't come from saved answers, and no sample data that looks like results.
- No code from models, model repositories or benchmark files is ever executed.
- Released benchmarks and database migrations never change. Add a new version instead.

## License

Contributions are accepted under the [Apache License 2.0](LICENSE), as section 5 of that license says. Please only send work that you may share
under it.

Everyone here follows the [code of conduct](CODE_OF_CONDUCT.md).
