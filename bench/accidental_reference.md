# Check the pitch and the accidental in both exports

Run the commands from the repository root. Use a new output directory for each run.
The commands require the local PDF collection and the scan models.

## Key signatures

First, produce the PDF marking file as specified below.
Then use the printed clefs to identify groups of sharps and flats at the start of each staff.

```sh
python -m bench.key_reference out/pitch/marks.jsonl --output out/pitch/keys.jsonl
python -m bench.audit_markings out/pitch/keys.jsonl --key-reference out/pitch/keys.jsonl --out out/pitch/check.jsonl
```

The reference keeps the coordinates and pitch order of each complete group.
It counts a sign once if the PDF prints it twice at the same position.
It reports the second print and other skipped signs separately.
These include changes inside a staff and signs without a clear pitch.
The absence of a label gives no information about the key.

The audit checks the key on the staff and in its first measure.
It compares the MusicXML measure and every ABC voice against the same reference.
The totals count complete signatures and individual signs separately.
For an arrow accidental, the audit also checks the pitch letter and arrow direction.
For example, a flat with an up arrow on A does not give the same key as a B flat.
A missing staff or measure causes a failure.

## PDF signs

The first command locates the visible markings in each PDF.
The second command checks local accidentals, arrow signs, editorial signs, and ison cues.
It uses the printed clefs, noteheads, and pitch letters.
The last command reads each page that has a pitch reference.

```sh
python -m bench.markings_reference out/antiochian-music --workers 2 --output out/pitch/marks.jsonl
python -m bench.accidental_reference out/pitch/marks.jsonl --timing --out out/pitch/labels.jsonl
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
With `--timing`, the reference also reads the staff lines, clefs, barlines, rests, stems, beams, and flags.
In Encore scores, the reference uses the Anastasia font to locate the printed staff and to join stem segments.
It counts a clear attack from the preceding barline in quarter notes.
It adds the staff, bar, voice, and onset only when the notation identifies the event.
A small black notehead with a matching stem and flag identifies a grace note.
The reference checks it at the next attack in the same measure.
An ordinary note at the same time and pitch cannot satisfy a grace note label.
The audit checks each supplied field against the event that the reader exports.
If the rhythm is unclear, the label still checks the pitch.
Use the `timed` count to measure timing coverage. A pitch check alone cannot confirm the timing.
For manual labels, measure the full five-line staff height in the same units as the coordinates.
Use this height for `size`. Measure the target position at the notehead center.
The reference excludes signs that occur only in images. It does not count key signatures as local accidentals.

| Sign | Independent pitch check |
|---|---|
| Flat with an up arrow or sharp with a down arrow | Check the arrow direction and the base pitch. The reference gives no tuning adjustment. |
| Ison cue | Check the printed pitch letter and adjacent sign. Use the clef below the letter for the octave. |
| Editorial sign | Check the placement, parentheses, and underlying note. Use the key and local accidentals to find its alteration. |

Keep `key_accidentals` and the local signs in the PDF input for the editorial check.
A note can have both an editorial sign and a local accidental. The audit checks each sign separately.
The ison check uses the printed cue position. The sounding note can appear in a separate part.
The pitch audit checks the original parts. The split test checks that the split preserves the marked pitches and onsets.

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
