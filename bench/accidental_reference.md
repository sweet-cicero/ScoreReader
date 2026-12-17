# Check the pitch and the accidental in both exports

Run the commands from the repository root. Use a new output directory for each run.
The commands require the local PDF collection and the scan models.

## PDF signs

The first command locates the visible markings in each PDF.
The second command checks local flats, sharps, and naturals against the printed clefs and noteheads.
The last command reads each page that has a pitch reference.

```sh
python -m bench.markings_reference out/antiochian-music --workers 2 --output out/pitch/marks.jsonl
python -m bench.accidental_reference out/pitch/marks.jsonl --out out/pitch/labels.jsonl
python -m bench.audit_markings out/pitch/labels.jsonl --pitch-reference out/pitch/labels.jsonl \
    --mode auto --split-voices --jobs 2 --out out/pitch/exports.jsonl
```

Check the number of skipped signs in the reference output.
Check the page errors and the four counts in each `pitch_check`.
For a complete match, the counts for `xml`, `abc`, and `both` must each equal `labels`.
Compare the total label count with the total number of confirmed signs in the reference.
A page without a pitch check cannot confirm any labels.
If the reader skips a selected page with pitch labels, the audit reports a page error.
The `skipped` count includes these labels in the pitch total.

The PDF determines the sign, the pitch, the alteration, and the target notehead.
The reader supplies the position of the exported event in the score.
If a label supplies a staff, bar, voice, or onset, the audit also checks each supplied field.
The generated PDF labels alone do not establish event timing or voice.
For manual labels, measure the full five-line staff height in the same units as the coordinates.
Use this height for `size`. Measure the target position at the notehead center.
The reference excludes key signatures, ison cues, editorial signs, and signs that occur only in images.

## Signs in embedded images

Some PDFs have a replacement image over a staff.
The image can cover earlier PDF signs and contain different notes.
The separate image reference contains 25 local accidentals on six pages in five scores.
A comparison with the scan output identified the pages for review.
The sign and the target positions come from a manual check of the visible image in PDF points.
The treble clef and the staff lines give the written pitch.
The image reference covers only the selected signs. It does not measure recall across the image collection.

```sh
python -m bench.audit_markings bench/accidental_image_reference.jsonl \
    --pitch-reference bench/accidental_image_reference.jsonl \
    --mode auto --split-voices --jobs 2 --out out/pitch/image-exports.jsonl
```

Check that all six pages use scan mode. Check for 25 labels and 25 matches in both exports.
Keep the two reports separate because they include the same pages.
