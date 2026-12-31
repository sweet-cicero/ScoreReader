# Tests

```
export SCOREREADER_KIT="$HOME/Projects/LitChoir/tmp/omr-test"     # the test kit, see below
PY="$SCOREREADER_KIT/tools/copisteria/.venv/bin/python"           # or any Python with opencv-python and numpy
$PY bench/drawn_check.py                                        # the whole reader on a page the script draws; needs no kit
$PY bench/staves_check.py "$SCOREREADER_KIT/pages" out/staves   # 38 of 38 pages right
$PY bench/systems_check.py "$SCOREREADER_KIT"                   # 37 of 38; on the other page the copy lost a staff
bash bench/kit.sh own                                           # reads all 38 pages
bash bench/kit.sh v04 --yardstick                               # the yardstick: the same clean pages with copisteria's network
python3 "$SCOREREADER_KIT/score.py" --results out/kit --tools own v04
```

`bench/kit.sh` takes its Python from `SCOREREADER_PYTHON`, or the kit's copisteria environment without it.

The yardstick (`bench/yardstick`) reads the reader's clean pages with copisteria's network, to measure the own rules
against it. It is a test tool: the reader does not load it, and nothing of it ships with the reader.

`bench/wordlist.py` makes the list of words for the words of a scan (`--words`) from typed hymns. With `--text` it writes the
words of each hymn in their order, so the list also tells which words follow each other.

The wide test (every score of LitChoir) is run with scripts outside this repository, because it needs the app's
scans and typed hymns.

## Local models and the fallback test

The reader uses [local models](../README.md#built-in-local-neural-networks) with NumPy and OpenCV.
The package also includes templates for dynamics and ornaments. These templates remain available when the neural networks are off.

Run the suite twice from the repository root. Start with default settings.

```sh
python -m bench.test_suite
SCOREREADER_HEADNET=off python -m bench.test_suite
```

The suite reads the environment variable. The ScoreReader CLI also accepts `--headnet off`.
The second run checks the fallback. Use default settings for the normal product test.

The original training scripts in `bench/headnet/` use JAX. They support separate folds by hymn.
Use `SCOREREADER_HEADNET=<file>.params.npz` to select compatible HeadNet weights.
If no legacy file is present, the reader checks the installed classifiers.
For LitChoir evaluation, use weights that exclude the test hymn or disable the models.
Record all active weights and any training overlap. Keep fold weights outside Git.

## Check ABC imports

For external tests, install Verovio and music21 in the Python test environment.
For tempo values, hairpins, Fine, breath marks, and text annotations, also install Node.js and abcjs in the test environment.

```sh
npm install --prefix out/abc-check --ignore-scripts abcjs@6.7.3
export NODE_PATH="$PWD/out/abc-check/node_modules"
python -m bench.test_abc_roundtrip
python -m bench.test_abc_e2e
```

Verovio can load a voice and omit tempo values, hairpins, Fine, breath marks, or text.
The test reports this limit. It requires one matching warning for each unsupported sign.
The test sends the same voice to abcjs and checks each sign, measure, time, and measure length.
The test checks quoted tempo ranges as text. It checks numeric tempos by beat unit and speed.
For a hairpin or Fine on a barline, abcjs gives the time but omits the side.
The test reads the placement instruction in that measure and checks the side separately.
Other import errors still fail the test. A successful second reading does not establish that Verovio displays the marks.

In a text annotation, the ABC exporter uses a small comma (U+FE50).
This keeps music21 from reading the annotation as a chord symbol.
The round-trip test restores U+002C in directions. The exporter keeps pitch commas and lyric punctuation unchanged.

## Score markings

### Exclude reserved pages during development

The marking audit and PDF reference tools check the local clean, thick, and handwritten holdout manifests in `out/eval`.
They use the PDF path and page number to exclude reserved pages before recognition or label extraction.
The tools report the exclusions. A file can contain both development and reserved pages.
The same PDF at a different path can require a separate entry. Check the input list for copies before each run.

If you use an older reference file, make a separate copy for the eligible pages.

```sh
python -m bench.reserved_pages out/all-labels.jsonl --out out/development-labels.jsonl
```

Use the filtered copy for the audit and comparison. The comparator continues to count missing labels in the supplied file.
Without local manifests, the audit cannot identify reserved pages. Check the manifests before a broad audit.

### Compare recognition and exports

Run the tests from the repository root. The first command uses generated images and needs no private scores.

```sh
python -m unittest bench.test_scan_markings bench.test_dynamics_export bench.test_marking_parser bench.test_compare_markings
python -m bench.audit_markings out/oca-music out/antiochian-music --jobs 4 --out out/score-audit.jsonl
```

The audit uses each page reader and checks both MusicXML and ABC. It also checks the joined parts of each multipage score.
The audit compares marks before and after the join. It allows the join to copy repeat barlines to padding bars.
If a page omits a part, the check uses the order of the marked parts.
The checks compare the export with the marks that the reader assigned to events.
An export can pass when the reader misses a mark or selects the wrong staff.
Review pages with no detected staff separately. The audit records those pages and returns a nonzero exit code.
Use a new report path for each run.
By default, the audit selects only PDFs in input directories.
To include PNG, JPEG, and TIFF scores, add `--images`.
The directory search skips the clean, staff, and layer images that ScoreReader generates.
To test the split voices, add `--split-voices`. The audit checks each direction before and after the split.
It also compares both exports with the split parts for each page and the joined hymn.

Install PyMuPDF in the test environment for the independent PDF checks.
Use the same paths for the audit and the references.

```sh
python -m bench.dynamics_reference out/oca-music out/antiochian-music --out out/dynamic-labels.jsonl
python -m bench.markings_reference out/oca-music out/antiochian-music --output out/other-labels.jsonl
python -m bench.compare_markings out/dynamic-labels.jsonl out/score-audit.jsonl --scope dynamics --out out/dynamic-differences.jsonl
python -m bench.compare_markings out/other-labels.jsonl out/score-audit.jsonl --scope other --out out/other-differences.jsonl
```

The PDF checks give partial labels from glyphs, text, and strokes. They cannot establish complete recognition.
Each label identifies a mark and its printed position. A page can have additional marks in images or outlines.
The comparison returns a nonzero exit code for partial references, unsupported pages, read errors, export errors, or differences.

For an independent scan test, give the audit a JSON Lines file and use `--mode scan`.
Each line must contain a `pdf` path and a one-based `page` number. Image files use page 1.
For comparison, add `coverage` and a `marks` list to each line.
Use `complete` only after checking the entire page for the selected scope. Otherwise, use `partial` or `unsupported`.
Give each mark a `mark`, `x`, and `y`. Use PDF points or original image pixels from the upper left.
For hairpins, include `x2`. For accidentals, include the notehead position in `target_x` and `target_y`.
For an ison cue, use the position of the printed pitch name and set `ison` to `true`.
For an editorial sign, set `editorial` to `true`. Include `placement` and `parentheses`.
Include `staff`, `bar`, `voice`, and `onset` for every marking.
Include `placement` for each direction, articulation, ornament, hold, or pause.
Use zero-based staff and bar numbers. Count the bars within each staff. Voice numbers start at one.
Measure time in quarter notes from the start of the bar. For hairpins, include `end_bar` and `end_onset`.
For a fermata, set `rest` to `true` for a rest or `false` for a note.
Use `text` to verify the exact spelling of printed instructions.
The `located` count checks the mark, printed position, and any reference text. This count ignores event assignments.
The `assigned_matches` count includes only matches with complete event assignments.
The `matched` count checks all supplied fields, including those of partial labels.
The `matched_pages` count includes complete pages that match all supplied labels and pass both export checks.
The `exact_pages` count also requires independent event assignments for every mark.
The `without_assignment` count identifies how many reference marks lack these fields.

### Independent checks of timing and pitch

Use the PDF position labels from the preceding commands.
The timing check reads noteheads, rests, and barlines from the PDF.
The check only assigns a hairpin if both ends have clear targets.
It skips uncertain voices and durations.
Use `--notes` to check articulations, ornaments, and holds on notes.
For a breath or caesura, the check looks for the preceding note.
It skips a pause if an uncertain note or rest lies between the target and the mark.
See the [accidental checks](accidental_reference.md) for a separate test of the written pitches in both exports.

```sh
python -m bench.direction_reference out/other-labels.jsonl --notes --out out/note-times.jsonl
python -m bench.compare_markings out/note-times.jsonl out/score-audit.jsonl --scope other --out out/note-time-errors.jsonl
python -m bench.direction_reference out/dynamic-labels.jsonl --out out/dynamic-times.jsonl
python -m bench.direction_reference out/other-labels.jsonl --out out/tempo-times.jsonl
python -m bench.compare_markings out/dynamic-times.jsonl out/score-audit.jsonl --scope dynamics --out out/dynamic-time-errors.jsonl
python -m bench.compare_markings out/tempo-times.jsonl out/score-audit.jsonl --scope other --out out/tempo-time-errors.jsonl
```

The comparison returns a nonzero exit code for partial coverage.
Use the `expected`, `located`, and `assigned_matches` counts to check the labeled events.
If you supply multiple reports, the comparison uses the last result for each page unless that result requires a fallback.
The `unverified_joins` count identifies groups of pages from different runs.
For each such group, run the audit again with all pages of the score together.
The audit joins Western and Byzantine parts separately.
The `empty_reports` count includes scores that the audit could not open.

### Check both exports against independent labels

Use the same reference file as the page list and the source of expected events.
The next commands check only the pages in `dynamic-times.jsonl`.
To check all pages and joins, replace the first argument of `audit_markings` with the score directories.

```sh
python -m bench.check_reference_copies out/dynamic-times.jsonl
python -m bench.audit_markings out/dynamic-times.jsonl --mark-reference out/dynamic-times.jsonl --out out/dynamic-exports.jsonl
```

The copy check uses PyMuPDF to compare PDF pages with conflicting labels.
It reports conflicts for unique marks at identical coordinates on pages with identical rendered images.
Review each conflict against the printed score. The check keeps both labels unchanged.

To check for small differences in the print, add `--similar` to the copy check.
This option also reports possible conflicts with `"review": true`.
Both pages must have the same set of labeled symbols and text.
Each symbol must have one matching position within half a PDF point on each axis.
At 144 dpi, at least 99% of each page’s ink must be within two pixels of ink on the other page.

Check the printed notes, barlines, and words before you use these results.
Similar pages can have different music.
The command returns a nonzero status for exact conflicts and for possible conflicts that need review.
The check does not change the accuracy counts.

For tempo or note marks, use the corresponding reference file in both argument positions.
Use `--pitch-reference` for accidentals. The audit excludes accidentals from `--mark-reference`.

| Audit count | Meaning |
|---|---|
| `mark_labels` | Number of labels on the pages under test |
| `mark_incomplete` | Labels that lack a complete event assignment |
| `mark_timed` | Labels with all required event fields |
| `mark_xml`, `mark_abc` | Exact matches in each format |
| `mark_both` | Exact matches in both formats |
| `mark_choice_both` | Incomplete labels with one common match among the specified choices |
| `mark_boundary`, `mark_repeat_release` | Differences at a barline or repeat that require review |

Compare `mark_both` with `mark_timed`. Report incomplete labels separately.
For dynamics alone, use the corresponding `mark_dynamic_` counts.
A successful audit can still have incomplete labels or unlabeled marks.

If two onsets are possible, omit `onset` and supply `"event_choices": [{"onset": 1}, {"onset": 2}]`.
Each choice must supply all missing event fields. A possible match does not increase `mark_both`.
For a hairpin release at a barline, add `"end_boundary": {"bar": 0, "quarters": 4}` for a four-quarter first bar.
The audit still reports a change of bar address as a difference.

### Check generated scores

Install Verovio, `rsvg-convert`, and Tesseract with English data.
Run the following command from the repository root.

```sh
python -m bench.engraved_markings
```

The test renders MusicXML with known markings, reads the images, and checks both exports against the input.
It includes scores without markings to check for extra symbols.
Report these results separately from the hymn results.

To check every written note in the five-font benchmark, run the following command.

```sh
python -m bench.test_verovio_roundtrip --check-exports
```

The check compares each MusicXML and ABC note with the source MusicXML before it joins tied notes.
It checks the staff, voice, measure, onset, duration, pitch, key, tie endpoints, and printed accidental.
It counts each chord tone and grace note separately.
A difference in either format causes a nonzero exit status.
The JSON report lists missing and extra notes for each image.

### Byzantine tempo signs

Use PyMuPDF to check six EZ Special I signs and eight inline Neanes signs.
The [SBMuFL glyph list](https://raw.githubusercontent.com/neanes/sbmufl/master/metadata/glyphnames.json) gives the Neanes codes and their Unicode equivalents.
For Neanes Type 3 fonts, the generator checks the private code range and identifies the sign by its glyph ID.
The reference generator reads the embedded glyph IDs and nearby numbers.
The reader uses the PDF character map.
The [Unicode Byzantine Musical Symbols chart](https://www.unicode.org/charts/PDF/U1D000.pdf) shows the agogi signs.

```sh
python -m unittest bench.test_byz_tempo_reference bench.test_byz_tempo bench.test_byz_repeats
python -m bench.byz_tempo_reference out/antiochian-music --output out/byz-tempo-labels.jsonl
python -m bench.compare_markings out/byz-tempo-labels.jsonl out/score-audit.jsonl --scope other --out out/byz-tempo-differences.jsonl
python -m unittest bench.test_byz_tempo_targets
python -m bench.byz_tempo_targets out/byz-tempo-labels.jsonl --out out/byz-tempo-targets.jsonl
```

These partial labels check the sign, printed position, and tempo value or Unicode symbol.
The generator checks the opening event for one tempo header above the first EZ Psaltica melody row.
The same check applies to a single agogi sign before the first neume of that row.
The first row must contain at least four separate symbols.
The generator excludes hidden text, covered text, and marks that appear only in images.
It marks pages without a supported sign as `unsupported`.
For other signs, check the printed page for the target note, voice, and onset.
The comparison returns a nonzero exit code for partial or unsupported pages even if all labels match.

The target check reads each page with a labeled agogi again.
It uses visible EZ Psaltica or Neanes glyph boxes to identify the next neume independently.
For a compound neume, the agogi applies to the first note.
After the last neume, the check uses the final release.
The `target` field contains the printed row index and glyph box, or `null` for a final release.
The `event` field uses the reader's measure and onset for the selected note or release.
These times are not independent reference values.
The target check excludes numeric tempo labels. Use the marking comparison for those labels.
The command fails if the input has no agogi or if any result differs from `note` or `release`.

## The test kit

The tests need the test kit, which is not in this repository. The reader itself does not need it.

- `pages/`: 38 page images of 31 hymns. They are scans of the choir's scores, so they stay out of git.
- `truth/`: the same hymns typed by hand, as the answer key.
- `score.py`, `cases.json`, `env.sh`: the scoring script, the list of hymns and the settings of the tools.
- `tools/copisteria`: copisteria with its own Python and its model files (about 4 GB with the other readers), for
  the yardstick (`bench/yardstick`).

`SCOREREADER_KIT` names the kit's folder. Without it, the tests look in `~/Projects/LitChoir/tmp/omr-test`.
`SCOREREADER_COPISTERIA` names another copy of copisteria.
