# ScoreReader

ScoreReader turns scanned PDFs, photos of sheet music, and digital music PDFs (both standard Western notation and **Byzantine chant notation**) into editable, playable digital scores (**MusicXML** or **ABC**) — including every vocal part, drone/ison lines, and the lyrics underneath the notes.

Most sheet-music scanners work well on crisp modern computer prints, then fall apart on the pages real choirs actually sing from: dark photocopies of photocopies, typewritten sheets, and music copied out by hand. ScoreReader was built for an Orthodox church choir library full of real-world pages like these, with the goal of matching the printed page note for note and word for word.

### Why it's built this way

- **100% private and offline.** Everything runs on your own computer. Nothing is uploaded, and you don't need an account, internet connection, GPU, or heavy AI framework.
- **Music rules + built-in local neural networks.** ScoreReader pairs straightforward sheet-music logic with local neural networks bundled right in this repository (~163 MB total). They run on a regular CPU using only Python, NumPy, and OpenCV. You can pass `--headnet off` to switch all neural networks off and run rules-only mode.
- **It shows its work.** One command exports color-coded images of the page so you can see at a glance which ink marks were recognized as lines, stems, notes, or text — and `--review` writes a self-contained offline `<name>.review.html` proofreading report highlighting only low-confidence bars, notes, and syllables directly on the page scan, with built-in multi-part Solo/Mute browser audio playback and one-click `.musicxml`/`.abc` downloads.

ScoreReader is still under active development. See [How well it works today](#how-well-it-works-today) before relying on it without proofreading.

---

## Quick start

You need **Python 3.10+** (`opencv-python`, `numpy`, and `pdfplumber` are installed automatically by `pip`). To read PDFs, install `pdftoppm` (included in `poppler`). For the best lyric reading on scanned pages, install **Tesseract** (`tesseract-ocr`).

Install ScoreReader from the repository root to make the `scoreread` CLI command available anywhere on your machine (or run directly from the repo with `python -m scorereader`):

```bash
pip install -e .    # or `pip install .` — installs the `scoreread` CLI and its Python dependencies
```

Then run ScoreReader with `scoreread` (or `python -m scorereader`):

```bash
# Read a full multi-page hymn PDF and combine it into one score (recommended with lyrics)
scoreread hymn score.pdf --tesseract --out out/my-hymn

# Also export an ABC text score (.abc) alongside MusicXML (.musicxml)
scoreread hymn score.pdf --tesseract --abc --out out/my-hymn

# Split 2-staff choir reductions and 3-/4-voice divisi chords into separate Soprano, Alto, Tenor, Bass, and Ison parts
scoreread hymn score.pdf --tesseract --split-voices --abc --out out/my-hymn

# Write a self-contained offline <name>.review.html highlighting low-confidence bars, notes, and syllables on the scan, with multi-part Solo/Mute audio playback and one-click .musicxml/.abc downloads
scoreread hymn score.pdf --tesseract --split-voices --review --out out/my-hymn

# Read a Byzantine chant PDF or scanned Byzantine page (digital Neanes/EZ, outlined, or scanned)
scoreread hymn chant.pdf --notation byzantine --abc --out out/my-chant

# Auto-detect the lyric script (including bilingual stacked verses) across installed Tesseract packs, or pick a language explicitly
scoreread hymn mixed.pdf --tesseract --language auto --out out/my-hymn
scoreread hymn slavonic.pdf --tesseract --language slavonic --out out/my-hymn
scoreread hymn greek.pdf --tesseract --language greek --out out/my-hymn
scoreread hymn arabic.pdf --tesseract --language arabic --out out/my-hymn

# Batch-convert an entire folder of PDFs and page scans in parallel with resumable progress and batch_summary.json
scoreread batch choir_binder/ --out out/binder --jobs 4 --resume --tesseract --language auto --abc --review

# Read a single page image
scoreread read page.png --tesseract --out out/my-hymn

# Visual check: paint each kind of ink in its own color
scoreread layers page.png --out out/check

# Quick layout check: find just the music lines and groups (~2 seconds)
scoreread layout page.png --out out/check
```

Most scanned pages take **~12–20 seconds** cold-start on a standard desktop CPU (**~3–4×** faster than before via OpenCV DNN SIMD acceleration, zero-disk parallel per-row Tesseract OCR, and parallel multi-page hymn preparation; set `SCOREREADER_THREADS=1` for deterministic single-threaded execution). Software-exported digital PDFs finish in a couple of seconds. Along with your `.musicxml` score, ScoreReader saves helpful visual check files in the output folder: the straightened black-and-white page it read, the scan with detected music lines drawn on top, the color-coded ink layers, and a JSON list of every detected note and its exact position.

Run `scoreread --help` (or `python -m scorereader --help`) to see all options.

---

## How it works

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 24}}}%%
flowchart LR
    scan(["Scanned Page"]) --> lines["1. Find lines"]
    lines --> clean["2. Straighten & clean"]
    clean --> layers["3. Separate ink"]
    layers --> notes["4. Spot notes & marks"]
    notes --> logic["5. Check music logic"]
    pdf(["Digital PDF"]) --> direct["Read PDF directly"]
    direct --> logic
    logic --> words["6. Read lyrics"]
    words --> out(["MusicXML / ABC"])
```

A scanned page goes through six straightforward steps:

1. **Find the lines of music.** Locates each 5-line row of music across the page — even if the scan is tilted, curved, or faded — and figures out which rows are sung together (for example, top voices paired with bottom voices).
2. **Straighten and clean the page.** Flattens every row onto a clean white background, leaving behind dark book-binding shadows, punch holes, and margin clutter.
3. **Separate the ink into layers.** Splits the black ink into separate layers: horizontal music lines, vertical note stems, solid dots, hollow circles, and text. Each later step only looks at the layer it needs.
4. **Spot notes and markings.** Combines shape rules with built-in local neural networks to find every note's height (how high or low to sing), length (how long to hold it), pauses, sharp/flat signs, curved connecting lines, repeat marks, and beat counts.
5. **Check the music with rules.** Applies basic sheet-music math so voices singing together stay lined up in time and bars add up properly, catching smudges or misread notes that disagree with the rest of the page.
6. **Read the lyrics.** Finds the rows of words under the notes, reads them, fixes obvious typos using a built-in choir word list, and places each syllable under the note where it is sung.

**Shortcut for digital PDFs & Byzantine notation:** If a PDF was saved directly from notation software (Finale, MuseScore, Dorico, Sibelius, LilyPond, Encore, Overture, NoteWorthy Composer, or Microsoft Print to PDF) instead of scanned from paper, ScoreReader skips image scanning and reads every note and word directly from the PDF's own drawing. When a software-exported PDF outlines its music notes to curves while keeping the words as digital text, ScoreReader automatically reads the notes as an image and attaches the exact digital lyrics underneath — no OCR needed. It also reads **Byzantine chant notation** — both digital PDFs made with **Neanes** or **St. Anthony's Monastery (`EZ`)** fonts and **scanned, photographed, or outlined Byzantine pages** (including older monochrome books and `BZByzantina` PDFs) — directly into MusicXML and ABC with lyrics and ison (drone) parts. On dual-notation PDFs that contain both Western and Byzantine pages, `hymn` reads the Western pages by default and skips the Byzantine pages (pass `--notation byzantine` to read the Byzantine pages instead).

One guiding idea runs through the whole program: **the page explains itself.** A single copyist draws every note in a consistent style, a hymn keeps the same key across pages, and choir voices move together in time. Whenever one ink mark is blurry or ambiguous, ScoreReader looks at the rest of the page and the rest of the hymn to settle it.

---

## Built-in local neural networks

ScoreReader bundles local neural networks directly in `scorereader/` (~163 MB total). They run completely offline using only NumPy and OpenCV — no cloud calls and no PyTorch required to read music.

| What it handles | Model files | Plain-English job |
|---|---|---|
| **Finding handwritten notes** | `handdet.npz` *(26 MB)* | Scans full rows of handwritten or photocopied music to spot notes, pauses, and sharp/flat signs that simple shape rules miss. |
| **Double-checking every note** | `notenet.npz`, `notenet_xl.npz`, `notenet_v13.npz` *(28 MB + 46 MB + 28 MB)* | Three close-up networks working together to inspect every detected note — confirming it is real (not a smudge) and checking its exact height, length, dots, flags, and sharp/flat signs. |
| **Spotting curved tie lines** | `tienet.npz` + `tienet_v4.npz` *(11 MB + 11 MB)* | Paired networks that check matching notes side by side to spot faint or handwritten curved lines that connect them into one longer held note. |
| **Quick symbol checks** | `symnet.npz`, `symnet_hand.npz`, `stemnet.npz`, `timenet.npz`, `accnet.npz` *(~3 MB total)* | Five tiny specialist networks that check symbol types, note stems/flags, beat-count numbers (like `4/4` or `3/4`), and sharp/flat signs. |
| **Reading scanned Byzantine neumes** | `byznet.npz` *(1.5 MB)* | Reads isolated Byzantine neumes, timing marks (klasma, dipli, gorgon), barlines, and inline martyriai from monochrome or color scans and outlined PDFs, paired with bidirectional martyria-constrained Viterbi pitch anchoring across the page. |
| **Reading handwritten lyrics** | `lyricnet.npz` *(14 MB)*, `lexicon.txt.gz` | Reads rows of handwritten English words directly from the page and checks spelling against a built-in dictionary of common choir words. |

Pass `--headnet off` to turn all neural networks off and read by geometric rules alone.

---

## Printed score markings

ScoreReader reads Western score markings from PDF music fonts, text, drawing commands, and scanned staves.
The reader writes the markings to MusicXML. Add `--abc` for ABC output.
For text instructions on scans, install Tesseract with English language data.
ScoreReader checks for these instructions even when lyric recognition is off.

| Marking | Examples |
|---|---|
| Dynamics | p, mf, ff, sfz, written changes, crescendo and diminuendo hairpins |
| Metronome marks | Note value, dots, numeric tempo, approximate tempo, tempo range |
| Tempo and expression | Allegro, Andante, Moderato, ritardando, accelerando, a tempo, dolce, espressivo, cantabile |
| Singing instructions | Recitative, solo, unison, numbered choir entries, clergy responses, and trio entries |
| Articulations and ornaments | Staccato, accent, tenuto, trill, mordent, turn |
| Holds and pauses | Fermata, breath mark, caesura |
| Navigation | Segno, coda, D.C., D.S., Fine, repeat instructions |
| Accidentals | Sharp, flat, natural, double sharp, double flat, flat with an up arrow, sharp with a down arrow |

In each `.notes.json` file, inspect `dynamics`, `markings`, and the marks on individual `notes`.
The reader counts staves and bars from zero. Each staff has its own bar count.
The onset gives the time in quarter notes from the start of the bar.
The fields `end_bar` and `end_onset` give the end of a hairpin.

Check faint marks, handwriting, and marks between staves against the printed score.
The reader estimates the peak time of a swell on a single sustained note.
For a shared direction, the reader prefers the first voice when the noteheads align at the same time.
A matching level on two other staves can locate a dynamic change during a held note.

Check notes with `from_fragment` in the note data. The reader limits the confidence of these notes to 0.5.
For a damaged final bass note, the reader checks the visible fragment against repeated chords under the same clefs and key.

MusicXML and ABC use the printed beat for a metronome mark.
If the score gives a range or an approximate tempo, the reader preserves the text and omits a fixed playback speed.
MusicXML preserves dashed barlines. ABC uses ordinary barlines at the same positions.

An editorial accidental can appear above or below a note that also has a regular accidental.
The key signature and regular accidentals set the pitch. The editorial sign gives a separate instruction.
MusicXML uses `accidental-mark` for the editorial sign. ABC uses an annotation with the printed sign and any parentheses.

MusicXML preserves the placement of directions and the arrow signs on notes and in key signatures.
ABC uses text for some marks, including arrow accidentals. Both formats use the base pitch for an arrow accidental.
The reader does not estimate the tuning adjustment from the arrow.
ABC decorations apply to the entire chord. The ABC application controls their placement and the display of hairpins.
See the [marking tests](bench/README.md#score-markings) for coverage and verification limits.

## Reading the lyrics

Choir music needs its words, so ScoreReader reads the text rows underneath the music and matches every syllable to its note:

- **Digital & outlined PDFs:** Lyrics stored as text inside a PDF are read directly in UTF-8 — including multi-word reciting-tone chant phrases and outlined-music PDFs where only the text stayed digital — supporting **English, Church Slavonic, Russian Cyrillic, Modern & Polytonic Greek, Romanian**, and **Arabic** (including automatic right-to-left Presentation Forms cleanup), with automatic decoding of legacy non-Unicode Cyrillic/Slavonic (`VremyaFWF`, `Church-Slavonic`), Greek (`SymbolGreek`, `SuperGreek`, `GreekOldFace`, `GraecaII`), and stripped-`ToUnicode` TrueType/CFF PDF fonts — plus automatic 300-DPI lyric-band OCR fallback when a vector PDF's lyric font is unmapped and `--tesseract` is enabled.
- **Scanned & handwritten pages (recommended: `--tesseract`):** ScoreReader isolates each row of lyrics (so text recognition never gets confused by music notes), reads it with **Tesseract** (an open-source offline text reader) alongside ScoreReader's built-in handwritten word neural network (`lyricnet.npz` for English), and places each syllable under its note.
  - **Multiple languages & bilingual verses:** Pass `--language auto` for automatic script detection across your installed Tesseract packs — handling both monolingual pages and bilingual stacked verses automatically while fast-pathing to English when only `eng` is installed — or specify `--language slavonic`, `--language russian`, `--language greek`, `--language polytonic`, `--language arabic`, `--language romanian`, or stacked-verse combinations like `--language eng+rus`, `--language eng+slavonic`, `--language eng+grc`, or `--language eng+ara`. ScoreReader routes each lyric row to its detected script — keeping full English dictionary and `lyricnet.npz` cleanup on English verses while protecting non-Latin verses from cross-script confusion — automatically falls back to a sibling script when an ancient Tesseract pack is absent (`slavonic`/`chu` → `rus`, `polytonic`/`grc` → `ell`), aligns right-to-left Arabic words, inter-note hyphens, and tatweels (`ـ`) left-to-right under the notes, and resolves multi-pack languages split across system data and `--second <folder>`.
  - Optional: `--second <folder>` lets you point to extra or higher-accuracy Tesseract `.traineddata` files (used both as a second opinion on tricky lines and for split traineddata resolution when extra language packs live in a separate folder).
  - Optional: `--words words.txt` lets you supply your own custom list of choir words (`bench/wordlist.py` can build one from plain text).
- **Rules-only fallback (`--words words.txt` without `--tesseract`):** ScoreReader also includes an experimental alphabet-free reader that groups matching letter shapes across the hymn and solves them against a word list. It uses no neural networks, though `--tesseract` is much more accurate today.

---

## How well it works today

ScoreReader is accurate enough to save hours of manual typing, though results should still be proofread before publishing. Here is where accuracy stands on real choir test libraries today:

| Type of sheet music | Notes right | Voices right | Pauses & beat counts | Lyrics right | Status |
|---|---:|---:|---:|---:|---|
| **Crisp printed scans** (52 real choir hymns) | **100.00%** *(all 52 of 52 hymns 100% exact)* | **99.96%** | **100%** pauses & beat counts | **99.74%** | Ready for light proofreading |
| **Digital Western PDFs — Antiochian** (3,943 real choir PDFs; Finale, MuseScore, Dorico, Sibelius, LilyPond, Encore) | **100.00%** *(all 13,249/13,249 digital vector pages + 632/632 embedded/scanned/outlined Western pages, plus 3,300/3,300 multi-page `hymn` joins & strict MusicXML/ABC roundtrip; 99.4% pitch / 98.7% pitch+rhythm cross-check vs. image scan)* | **~99%** | Direct from PDF | **~100%** | Direct vector reading |
| **OCA Liturgical Music PDFs** (all 7,134 live `oca.org` PDFs across all 68 categories; 17,411 pages) | **100.00%** *(all 16,912 of 16,912 music pages: 15,829/15,829 digital vector incl. Overture `Aloisen`, NoteWorthy `NWC2STDA`, Mosaic `Vivo` & re-encoded subsets + 1,083/1,083 outlined/Type3/scanned, plus 3,960/3,960 multi-page `hymn` joins & strict MusicXML/ABC roundtrip; 99.8% melody pitch cross-check)* | SATB + TTBB + Ison | Direct from PDF / image OMR | **~100%** *(direct PDF lyrics incl. reciting-tone chant & outlined PDFs)* | Direct vector + outlined PDF |
| **Digital Byzantine PDFs** (2,464 real Antiochian `Neanes` + St. Anthony `EZ` PDFs) | **100.00%** *(all 7,314 of 7,314 pages valid MusicXML & strict ABC + 2,464/2,464 multi-page `hymn` joins; `Neanes` 98.5% interval / 97.9% pitch / 95.8% pitch+rhythm; `EZ` 94.7% interval / 95.1% diatonic pitch / 93.4% MIDI / 92.0% pitch+rhythm / 90.4% MIDI+rhythm vs. dual Western)* | Melody + Ison | Mode, fthora & rhythm rules | Direct from PDF | Direct vector reading (`--notation byzantine`) |
| **Scanned & outlined Byzantine pages** (held-out `Neanes`/`EZ` scans, degraded photocopies, 14 unseen `BZByzantina` dual PDFs, 2 unseen outlined PDFs) | **96.9% / 95.0%** interval *(**96.1% / 97.8%** exact pitch, clean `Neanes`/`EZ` scans)* · **96.9% / 95.6%** interval *(**96.5% / 96.8%** exact pitch, degraded scans)* · **90.2%** melody interval *(**88.0%** exact pitch across all 14 / **90.5%** on 12 full hymns; 83.2% raw interval / 81.8% raw exact pitch vs. two-voice Western, zero-shot unseen `BZByzantina`)* | Melody + martyria anchor | Klasma, dipli, gorgon & barlines | PDF text or `--tesseract` | Offline `byznet.npz` (`--notation auto` or `byzantine`) |
| **Handwritten choir scans** (124 real choir hymns) | **99.06%** *(47 of 124 hymns 100% exact)* | **98.27%** | **99.48%** pauses · **100%** beat counts | **98.08%** | Strong results; light proofreading recommended |
| **Heavy photocopies** (15 thick/faded scans) | **98.11%** *(94.11% raw)* | **97.28%** *(91.05% raw)* | **90.59%** pauses · **100%** beat counts | **96.69%** *(94.51% raw)* | Strong results; light proofreading recommended |
| **Multilingual & bilingual scanned lyrics** (42 clean & photocopy-degraded runs across Russian, Church Slavonic, Greek, Arabic, Romanian, bilingual stacked verses & scanned Byzantine) | **100%** *(42/42 valid MusicXML & strict ABC `w:` roundtrip)* | **96.1% / 97.7%** bilingual Verse-1 / Verse-2 retention | LTR & RTL Arabic note/hyphen alignment | **91.5% clean / 87.5% degraded** syllable F1 *(100% bilingual `eng+ara`, 97.7% Greek, 97.0% Russian, 92.5% `eng+grc`, 90.6% / 93.8% vocalized/tatweel Arabic, 92.7% / 91.5% scanned Byzantine multilingual, 89.6% `eng+slavonic`, 86.7% `eng+rus`)* | Offline `--tesseract --language` |

*Note: Crisp printed, handwritten, and heavy photocopy scores above are checked note-for-note against what is actually drawn on the scanned page (skipping torn/damaged spots or unrelated hymns sharing the same sheet). Before that page-level check, raw automatic matching against separately typed reference files scores 93.79% on crisp printed scans, 93.24% on handwritten scans, and 94.11% on heavy photocopies.*

On synthetic computer-generated test sheets across five different music fonts, ScoreReader reads **100%** of clean engravings and **99.93%** overall when artificial scan wear is added.

For detailed technical benchmarks, test methodology, and known edge cases, see [docs/worklog.md](docs/worklog.md).

---

## Project layout

The core engine lives in the Python package `scorereader/`, grouped by what each part does:

- **Cleaning up the page:** `staves.py` (find music lines), `systems.py` (group rows sung together), `page.py` (straighten & clean), `layers.py` (split ink into color-coded layers).
- **Reading musical markings:** `symbols.py` (notes, stems, flags, beams, dots), `starts.py` (starting clefs & key signatures), `meter.py` (beat counts), `signs.py` (sharps, flats, naturals), `rests.py` (pauses), `ties.py` (curved connecting lines), `repeats.py` (repeat sections), `triplets.py` (triplet groups), `fermatas.py` (hold marks), `drone.py` (sustained chant-drone cues).
- **Running local neural networks:** `handdet.py`, `notenet.py`, `tienet.py`, `lyricnet.py`, `byz_scan.py`, `classify.py`, and `headnet.py` (controls the `--headnet off` switch).
- **Reading lyrics:** `words.py` (find text rows), `scripts.py` (Church Slavonic, Russian, Greek/`SymbolGreek`, and Arabic normalization & language handling), `ocr.py` (Tesseract + neural word reading + spelling cleanup), `letters.py` & `lyrics.py` (shape clustering and syllable placement).
- **Putting it all together & exporting:** `reader.py` (full single-page pipeline), `grammar.py` (timing & bar-length checking), `music.py` (turns symbols into notes/voices and writes MusicXML), `vector.py` (reads digital Western PDFs directly), `byzantine.py` & `byz_scan.py` (read digital and scanned/outlined Byzantine chant pages), `hymn.py` (joins pages of a multi-page hymn), `abc_export.py` (writes `.abc` files), `review.py` (writes offline HTML proofreading reports with audio preview), `cli.py` (command-line interface).

Other folders in the repository:

- **`bench/`** — Automated tests, synthetic score checks, and benchmark scripts (see [bench/README.md](bench/README.md)).
- **`tools/`** — Offline scripts used to prepare training data and train the local neural networks (not needed to run ScoreReader).
- **`docs/worklog.md`** — Detailed engineering log, benchmark history, and open problems.
- **`experiments/`** — Early prototypes the project grew out of.

---

## Running the built-in tests

You can run the built-in smoke test and 66 unit tests without needing any private choir scans:

```bash
python bench/drawn_check.py   # Draws a test page from scratch and reads it end-to-end
python bench/test_suite.py    # Runs 66 unit and regression tests
```

The larger choir-library benchmarks require scanned test pages that stay outside this repository; see [bench/README.md](bench/README.md) for details.
