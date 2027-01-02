# Run ScoreReader offline

## Read a score

1. Keep the complete ScoreReader folder together. Run the ScoreReader application in that folder.
2. Select **Add files**. Select one PDF or the images of one score.
3. Use **Move up** and **Move down** to put the pages in reading order.
4. Select **Quiet** to use one CPU thread. Use **Balanced** for two threads or **Faster** for four.
5. To separate voices on the same staff, select **Separate choir voices**.
6. Select **Read score**. Select **Open review** to check the result.
7. Select **Show files** to find the MusicXML and ABC files.

The reader creates a new folder beside the first source file. If the folder exists, the reader adds a number.
Select **Change folder** to save the results elsewhere. If you cancel, the output folder can contain incomplete files.

The application includes the local models, the Python runtime, PDF tools and English OCR.
It uses the CPU and does not require GPU memory or a network connection.
All three CPU settings use the same models. The Linux desktop worker limits the available CPU cores when the operating system permits it.
For long scores, the reader checks the key first and reads the scans again to limit memory use.
Memory also depends on the page size, review images and number of simultaneous jobs.

## Command line

For help, run the application with the following option.

```sh
./ScoreReader --help
```

Use separate output folders to preserve previous command-line results.
To limit CPU use, use one worker and set the thread limits before the command.

```sh
SCOREREADER_THREADS=1 OPENCV_FOR_THREADS_NUM=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 \
  ./ScoreReader hymn score.pdf --abc --review --tesseract --out results
```

## Build and verify a Linux folder

Use a clean build environment with Python, Tk, Poppler utilities, and Tesseract with English data.
The build computer needs the packages listed below. The user of the packaged reader does not need to install them.
The command includes only the specified runtime assets. It excludes training tools, development scores and test results.

Some PDFs name a font without including it. A substitute with different letter widths can change the position of a printed instruction.
Install the Liberation Sans, Serif, and Mono TrueType fonts on the Linux build computer.
Include the regular, bold, italic, and bold italic files for each family.
If the build cannot find these files, use `--font-dir` and `--font-license` to give their locations.

The package contains these 12 fonts, the font configuration, and the license.
The reader can still use other installed fonts. An existing `FONTCONFIG_FILE` setting takes priority.
Review the rendered page if the PDF requires a special music font.

Run these commands from the repository root. Use a new output directory for each build.

```sh
python -m venv out/build-env
out/build-env/bin/python -m pip install pyinstaller opencv-python-headless numpy pdfplumber
out/build-env/bin/python tools/build_standalone.py --output out/standalone
out/build-env/bin/python -m bench.check_standalone out/standalone/ScoreReader/ScoreReader
```

If Tesseract cannot locate its data directory, add `--tessdata /path/to/tessdata` to the build command.
To include an installed language pack, add an option such as `--language ell`.
Use `--language` on the command line to select the OCR language.

The verification creates a test image and a two-page PDF. It clears the external program search path.
It checks the note counts, both export formats, the page images and the files in each review.
A Linux build needs a compatible CPU architecture, system libraries and desktop display.
Build on the oldest supported Linux system. Check the build on each target system before distribution.
The build records the tool versions in `build.json`. Review the notices for all bundled components before distribution.

## Verify the packaged reader against generated scores

For this optional test, install Verovio and `rsvg-convert` on the test computer.
Run the test from the repository root with the normal test environment.

```sh
python -m bench.check_standalone out/standalone/ScoreReader/ScoreReader --markings
```

The test generates 1,405 pages in five music fonts.
It checks 2,380 printed markings against the source exercises.
The main set includes C5. Another 1,260 pages cover the other 12 staff positions from C4 to A5.
These pages test marks near both stem directions, the outer staff lines and the first ledger lines.
The test compares the pitch, voice and time of each note with the source.
It checks both ends of each hairpin.
It reads the page and combined score files separately in MusicXML and ABC.
These exercises include rare symbols. Report their results separately from the hymn measurements.
