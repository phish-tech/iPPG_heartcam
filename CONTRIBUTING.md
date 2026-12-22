# Contributing to iPPG-HeartCam

Thanks for your interest in improving iPPG-HeartCam!

## Development setup

```bash
git clone https://github.com/phish-tech/iPPG_heartcam
cd iPPG_heartcam
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

## Ground rules

- **No secrets in code, ever.** API keys go in environment variables;
  `pre-commit` runs a gitleaks scan on every commit.
- **No participant data in the repo.** Recordings and session outputs
  are git-ignored; public datasets (UBFC-rPPG, PURE, SCAMPS) must be
  downloaded by users under their own licenses - never committed.
- **Tests are headless.** Any test you add must pass on a CI machine
  with no camera and no display (use synthetic signals or stub the
  face tracker).
- **Signal maths changes need validation.** If you touch the signal
  pipeline, add or extend a synthetic-signal test that pins the
  expected behaviour (e.g. known HR in -> HR out within tolerance).

## Workflow

1. Fork / create a branch.
2. Make your change with tests.
3. `ruff check src tests && ruff format src tests && pytest`
4. Open a PR describing *what* and *why*.

## Reporting issues

Include: OS, Python version, `heartcam version`, the command you ran,
and (if relevant) the `session.json` quality fields - camera FPS, face
detection rate, luminance and SNR tell us most of what we need.
