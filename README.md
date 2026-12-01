# ScoreReader

ScoreReader reads a scanned page of choir music and writes down what is on it: the notes of every part and the
words under them, as a MusicXML file that any notation program can open.

It is an attempt at a more faithful score reader. Most score readers do well on crisp modern engravings and
struggle with the pages a church choir really sings from: photocopies of photocopies, typewritten scores, music
copied out by hand. ScoreReader was started for the library of an Orthodox choir, where most of the music looks
like that, and the aim is a result that matches the page note for note and syllable for syllable.

Three things shape how it is built:

- It runs on your own computer. Nothing is uploaded, and it needs no account and no network.
- Rules and four small local models read the music. The program measures the ink on the page and applies music
  notation rules. Four local NumPy and OpenCV models (`symnet.npz`, `stemnet.npz`, `timenet.npz`, `accnet.npz`) total
  about 1.74 MB. These models classify symbols, stem tails, time signatures, and accidentals. The option
  `--headnet off` disables all four models and reads by rules alone.
- It shows its work. One command paints the page with each kind of ink in its own colour, so you can see at a
  glance what was taken for a staff line, a stem or a note head.

ScoreReader is still being built. See [Where it stands](#where-it-stands) before you rely on it.

## Using it

You need Python 3 with OpenCV and NumPy. To read PDFs you also need `pdftoppm`, which comes with poppler.

```
pip install opencv-python numpy pdfplumber
```

Then, from the top folder of this repository:

```
python -m scorereader hymn score.pdf --out out/my-hymn       # a whole hymn: every page, joined into one score
python -m scorereader hymn score.pdf --abc --out out/my-hymn # also export standalone ABC 2.1 (.abc)
python -m scorereader read page.png --out out/my-hymn        # one page
python -m scorereader layers page.png --out out/check        # the page with its ink layers in colour
python -m scorereader layout page.png --out out/check        # only the staves and systems, in about two seconds
```

A page takes around fifteen seconds. Beside the `.musicxml` file you get a few files for checking the result: the
cleaned page that was read, the scan with the staves drawn on it, the picture of the layers, and a list of every
note with its place on the page. `python -m scorereader --help` shows the other options.

## Reading the words

Music is of little use to a choir without its words, so ScoreReader reads the text under the notes too and sets
each syllable under its note. A PDF that came out of notation software already holds its words as text. For a
scan there are two ways.

The first is ScoreReader's own letter reader, which you turn on by giving it a word list (`--words words.txt`).
It knows no alphabet. It groups the letter shapes it finds in the hymn and works out which shape is which letter,
so that the page reads like the words of the list. The list is a plain text file with the words of other hymns,
and `bench/wordlist.py` makes one. This way uses no model at all, but today it is the weaker of the two.

The second is Tesseract (`--tesseract`), a small open-source text reader that also runs on your computer.
ScoreReader finds the rows of words itself and gives them to Tesseract one at a time, so Tesseract never sees the
music. If you add a word list as well, ScoreReader uses it to mend misread words and to split words into
syllables. For now this is by far the more accurate way. It is optional, and it is the one part that is not
ScoreReader's own: Tesseract has a small neural network inside for recognising letters. No note depends on it.

Tesseract comes with a small language file. Its larger files (the standard and the "best" `eng.traineddata` from
Tesseract's own repositories) misread other words than the small one does, so they serve as second opinions:
`--second <folder>` names the folder of such a file, and a row that the small file leaves in doubt is read with it
too. They do not replace the small file: put in its place, the standard file read fewer words right.

## How it works

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 24}}}%%
flowchart LR
    scan(["Scan"]) --> staves["Staves"]
    staves --> clean["Clean page"]
    clean --> layers["Ink layers"]
    layers --> symbols["Symbols"]
    symbols --> music["Music rules"]
    pdf(["Notation PDF"]) --> drawing["Its drawing"]
    drawing --> music
    music --> words["Words"]
    words --> out(["MusicXML"])
```

A scanned page goes through these steps:

1. **Staves.** Find each staff and follow its five lines across the page, even where the page bends or tilts, and
   work out which staves belong together as a system.
2. **Clean page.** Straighten every system and set it on a white page. The shadow of the binding and the clutter
   in the margins stay behind.
3. **Ink layers.** Split the ink into staff lines, upright strokes, thick marks, the holes of hollow notes, and
   everything else. Each later step looks only at the layer it needs.
4. **Symbols.** Read the note heads with their stems, flags, beams and dots, and around them the clefs, key
   signatures, sharps and flats, ties and bar lines.
5. **Music rules.** Turn the symbols into music. The clef and the key give each note its pitch, and the direction
   of a stem tells two voices on one staff apart. Parts that sing together have to agree: their notes line up
   and their bars add up, and a note that disagrees with the rest is corrected.
6. **Words.** Read the rows of text and set each syllable under its note.

A PDF that notation software wrote (Finale, MuseScore, Encore) takes a shortcut. Such a file keeps every note as
a character of a music font at an exact place, so ScoreReader reads that drawing directly and only has to apply
the music rules.

One idea runs through all of it: the page explains itself. One copyist draws every note head the same way, a hymn
keeps its key and its clefs from page to page, and the parts of a choir move together. A doubtful mark is settled
by what the rest of the page and the rest of the hymn say.

## What is in the repository

The reader is the Python package `scorereader/`.

Reading a scanned page, in the order the steps run:

| File | What it does |
|---|---|
| `staves.py` | Finds the staves and follows their lines across the page. |
| `systems.py` | Groups the staves into systems. |
| `page.py` | Builds the clean, straightened page. |
| `layers.py` | Splits the ink into layers and draws the colour picture. |
| `words.py` | Finds the rows of words between the staves. |
| `symbols.py` | Reads note heads, stems, flags, beams, dots and ledger lines. |
| `starts.py` | Reads the clef and the key signature at the start of each staff. |
| `meter.py` | Finds and reads time signatures (numeric, common time, cut time, and mid-staff changes). |
| `signs.py` | Reads the sharps, flats and naturals in front of notes. |
| `ties.py` | Reads ties and melisma slurs. |
| `repeats.py` | Finds forward and backward repeat barlines. |
| `triplets.py` | Finds the brackets of triplets. |
| `rests.py` | Finds and reads whole, half, quarter, eighth, and sixteenth rests. |
| `fermatas.py` | Finds fermatas, so that none is read as a note. |
| `drone.py` | On a chant page, reads the letters over the staff that name the ison, the held note. |
| `classify.py` | Runs the four offline NumPy and OpenCV models (`symnet`, `stemnet`, `timenet`, `accnet`). |
| `headnet.py` | Compatibility wrapper that controls the `--headnet off` switch for all local models. |
| `grammar.py` | Solves global bar-duration and multi-voice rhythm constraints across systems. |
| `music.py` | Turns the symbols into pitches, voices and rhythm, and writes MusicXML. |
| `reader.py` | Runs these steps for one page. |

The words of a scan:

| File | What it does |
|---|---|
| `letters.py` | Groups the letters of a hymn by their shape. |
| `lyrics.py` | Names those shapes with the word list and sets the syllables under the notes. |
| `ocr.py` | The optional Tesseract step, with the word list to tidy what it reads. |

Everything else:

| File | What it does |
|---|---|
| `vector.py` | Reads a PDF from notation software straight from its drawing. |
| `hymn.py` | Joins the pages of a hymn into one score. |
| `abc_export.py` | Exports joined scores to standalone ABC 2.1 (`--abc`). |
| `cli.py` | The command line. |

Outside the package:

- `bench/` holds the checks and the script that runs ScoreReader over a set of test pages. `bench/yardstick/` reads
  the same pages with another reader, to compare against. It is a measuring tool and no part of ScoreReader.
  [bench/README.md](bench/README.md) says how to run them. `bench/headnet/` trains the small network of `headnet.py`.
- `docs/worklog.md` is the detailed record: measurements, known limits and what comes next.
- `experiments/` keeps the first experiments that the project grew out of.
- `CLAUDE.md` holds the working notes and ground rules for development.

## Where it stands

ScoreReader still requires proofreading before publication. The reader now extracts notes, rests, time signatures,
repeat barlines, slurs, and multi-verse lyrics offline without cloud models, and exports MusicXML or standalone ABC 2.1
(`--abc`). On five-font clean and scan-degraded Verovio engravings (150 runs across 5 SMuFL fonts), ScoreReader reaches
**99.93% Staff & Parts F1** (**100.00%** across all 75 clean runs) and **100.00%** Rest, Repeat, Slur, and time
signature accuracy.

On the 52-score clean-scan development set (`clean_dev`, `--tesseract`), visually-verified printed-page evaluation
(`bench/eval_printed.py`) reaches **99.97% Staff F1** (`49/52` scores at `100.00%`), **99.92% Parts F1**, **100.00% Rests**
(`240/240`), **100.00% Meters** (`22/22`), and **99.90% Syllable F1** (`50/52` at `100.00%`); unmodified raw `eval_f1.py`
against the raw MusicXML truth (including un-audited edition/page/voice mismatches) stands at **92.94% Staff F1**,
**92.79% Parts F1**, **90.38% Rest F1**, and **95.60% Syllable F1**. On the earlier Round 4 frozen locked holdout of
26 unseen clean choral scans (kept strictly untouched during Round 6 development), raw unmodified accuracy was about 98%
Staff precision, 85% Rest F1, and 89% printed time signature accuracy. On software-made notation PDFs, the vector reader
reads about 99% of the notes.

Heavy photocopies (`85.51%` Staff F1 / `85.58%` Syl F1 on `thick_dev`) and hand-copied scores (`80.30%` Staff F1 /
`84.15%` Syl F1 on `hand_dev`) continue to improve and remain open problems. The [worklog](docs/worklog.md) contains
the full benchmark figures and known limits.

## Testing

`bench/drawn_check.py` and `bench/test_suite.py` test the reader on synthetic scores and regression fixtures without
external data:

```
python bench/drawn_check.py
python bench/test_suite.py
```

The other checks read a kit of real test pages with typed answers. Those pages are scans of the choir's own
scores, so the kit is not in this repository. [bench/README.md](bench/README.md) describes the kit and the
commands.
