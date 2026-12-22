# Contributing

Thanks for your interest in improving this evaluation. Issues and pull
requests are welcome.

## Development setup

```bash
git clone https://github.com/qh2162/medical-vlm-eval.git
cd medical-vlm-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check vlm_eval tests scripts   # lint
pytest -q                           # unit + smoke tests
python scripts/reproduce.py         # headline numbers from cached responses
```

All three run in CI on Python 3.11 and 3.12. The reproduce step needs no
API key and no DICOM data: it re-analyzes the cached model responses in
`results/` and checks the regenerated summaries against the committed ones.

## Guidelines

- **Do not change the prompts** in `vlm_eval/run_eval.py` or
  `vlm_eval/run_multislice.py` casually. They are verbatim experimental
  inputs; any wording change is a new experimental condition and needs
  fresh cached responses plus updated results.
- **Keep results honest.** If a change alters any number in `results/`,
  regenerate the summaries (`scripts/reproduce.py`) and update the README
  tables in the same pull request.
- **No patient data.** Do not commit DICOM files or anything beyond the
  public TCIA PatientIDs already used. See `data/README.md`.
- **No secrets.** The Gemini API key is read from the `GEMINI_API_KEY`
  environment variable only; never commit keys or `.env` files.
- Add or extend unit tests in `tests/` for any new scoring or metrics code.
- Keep the code style consistent with the existing modules (type hints and
  docstrings on public functions, `ruff` clean).
