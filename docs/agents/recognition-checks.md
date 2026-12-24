# Recognition checks

## Select the data

Use only development manifests for training and tuning. Exclude locked holdouts from all development runs, including broad comparisons.
Check the inputs before using an older external script. If the lists overlap, report the gap in coverage.

Keep these results separate.

| Set | Use |
|---|---|
| External test kit | Use the 38 pages and the original scorer. See `bench/README.md` for commands. |
| LitChoir wide test | Use the external scripts. Report the fixed clean list first. Explain any change to the list or exclusions. |
| Development sets | Report raw results from `bench/eval_f1.py` separately from the printed results from `bench/eval_printed.py`. |
| Fresh set | Measure only. Before committing rules, compare results with the baseline. Report them beside the clean results. |

The historical wide test listed 81 clean scores and counted 78. The December 1, 2026 clean development report covered 52 scores.
Verify the actual input lists before comparing results. List all exclusions.

For LitChoir model evaluation, use weights that exclude the hymn or switch the model off.
Use the shipped weights for the fresh comparison. Record weights, settings, and data exposure.
Exclude the test hymn from its evaluation word list. Keep fold weights and private lists outside Git.

## Compare rules

- Use a separate copy of the code for each active run. Check that the run processed the expected pages and finished.
- Check thresholds against the full range of relevant marks. Inspect examples of gains and losses.
- Test each rule on all kit pages and each affected wide test page. Check each guard with only that guard off.
- If a rule can affect new pages, repeat the full comparison on eligible pages. Include fresh measurements for thresholds from clean pages.
- Compare every changed page, even when totals match. Check the notes and the written output.
- Read pages in order. Carry the key, clefs, and ties across pages as the hymn reader does.
- For staff or system changes, run both layout checks on all kit pages.
- After changes to `staves.py`, `systems.py`, or `page.py`, rebuild and compare the stored pages.
- For new morphological operations, use odd kernel sizes or compensate for the shift as in `layers._opened`.
- After layer changes, check clefs and key signatures. After `music.py` changes, compare digital PDFs page by page.
- Reuse OCR rows only for unchanged images and row geometry. Check word rules with full runs, including the fresh set.
- Check words across rows. Include the last word on the page. Inspect the final written correction to crossed-out words.

## Check the counts

Count each typed chord note by part. Compare staff and part results with the kit counts.
Count each extra printed head once. Check changes in layout, alignment, comparison windows, and recited notes.
Save the wide test discrepancy sheets separately. The kit scorer can overwrite them.

Inspect suspected handwriting in the scan at four times the original size.
Count visible print under pencil marks, clips, and highlights. Separate actual handwritten changes.

Check discrepancies against the original scan and other copies. Confirm adjacent note alignment.
For a note exception, require a clear image at four times the size or an unambiguous repeated passage.
Check spelling, hyphens, and syllable splits on the page.
Record verified differences and locations outside Git. Never classify a reader error as a reference error.

After scorer or exception changes, score the baseline again. Check that `AS_TYPED=1` reproduces the previous raw result.
Report both the typed and printed counts. Preserve manual entries when rebuilding exception lists.

## Check markings

Use the [marking tests](../../bench/README.md#score-markings) for labels, page joins, voice splits, timing, and export comparisons.
Use the [accidental checks](../../bench/accidental_reference.md) for written pitches.
Check both ends of hairpins. Check accidentals against the written pitch and target note.
Report incomplete labels and unmatched marks separately. Separate generated tests from hymn results.
