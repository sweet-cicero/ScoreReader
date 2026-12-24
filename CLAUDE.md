# ScoreReader

## Product

ScoreReader reads choir scores offline for LitChoir. It produces MusicXML and ABC.
Keep Western and Byzantine notation, lyrics, and printed directions in scope.

Start with clean copies. Aim for every printed note and syllable on every clean score, with no extra notes.
The minimum note target for each LitChoir score is 99%. Count handwritten changes separately at the handwritten target of 99%.
Mark reciting notes. Count unprinted recited syllables separately.
Report whole scores, individual events, extra events, and limits.

## Runtime and data

- Keep the reader independent of network access, cloud services, and language models.
- Run local neural networks with NumPy and OpenCV. Use pdfplumber for digital PDFs.
- Keep PyTorch, JAX, training dependencies, and external score readers out of `scorereader/`.
- Keep Tesseract optional for text. Scan directions can use it independently of lyric OCR. Keep note recognition independent of Tesseract.
- Use homr, Audiveris, and copisteria only for comparison. Do not copy their code. Keep copisteria imports in the benchmark tools.
- This repository is public. Keep private scans, typed hymns, recordings, keys, and fold weights outside Git.
- Keep the external test kit read-only. See `bench/README.md` for `SCOREREADER_KIT` and test setup.
- Use the written page as the reference for notes and words. Preserve the original typed answers.
- During development, leave locked holdouts untouched. Do not run them. Keep the separate fresh set for measurement only.
- Identify the weights and any training overlap. Keep all scans of a hymn in the same fold.

## Verification

Before each commit, run these checks from the repository root in the test environment.
Start with default settings. The second command checks the fallback.

```sh
python -m bench.test_suite
SCOREREADER_HEADNET=off python -m bench.test_suite
python -m bench.drawn_check
python -m bench.test_verovio_roundtrip
python -m bench.test_abc_roundtrip
python -m bench.test_abc_e2e
```

Report failures, skipped checks, and reduced coverage.
Measure each change with `bash bench/kit.sh <name>` and the kit's `score.py`.

For recognition, scoring, or training changes, follow the [recognition checks](docs/agents/recognition-checks.md).
Test one rule at a time. Check the fresh set before committing recognition rules.
If a rule loses notes there, disable it and refine it on LitChoir.

For markings, use the independent checks in `bench/README.md` and `bench/accidental_reference.md`.
Aim for 100% accuracy for each printed marking. Verify recognition and both exports separately. Check the target event and timing.
Partial references cannot establish complete accuracy.

## Project conventions

- Use ScoreReader, `scorereader`, and `SCOREREADER_*`. Preserve the legacy command and `SCOREREAD_*` fallback.
- Keep `README.md` short. Update its status only when rounded results change.
- Record results by set, limits, and next steps in `docs/worklog.md`.
- For issues, use the [issue guide](docs/agents/issue-tracker.md). For terminology or decisions, use the [domain guide](docs/agents/domain.md).
- For earlier experiments, search the [recognition history](docs/history/recognition.md).
