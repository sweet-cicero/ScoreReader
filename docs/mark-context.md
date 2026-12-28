# Test a small neural network for printed markings

## What the test measures

This experiment starts with a detected symbol. It selects the staff, voice, measure, beat and side of the staff.
For a hairpin, it also selects the end measure and beat.
It does not recognize new symbols or change either export.
The desktop application does not include the experimental weights.

The first network uses the printed positions and event geometry. It has 26 input features and 24 hidden units.
The second network adds six comparisons with the event that the reader selected.
If the candidate list omits that event, the second method keeps the reader selection.

The test uses five folds. Each fold contains separate groups of hymns.
The grouping step links hymn identifiers, source files and identical copies.
If a group contains a test kit score, the test excludes the complete group.
The extractor checks the development manifests for reserved pages before it opens a score.

## Prepare a local test

Use the test environment and the three development manifests in `out/eval`.
Prepare a [reference file](../bench/README.md#score-markings) with independent positions and event assignments.
Use a new output path for each extraction and each file of trained weights.

```sh
SCOREREADER_HEADNET=off python -m tools.extract_mark_context \
  --references out/labels.jsonl --out out/context/events.jsonl
python -m tools.train_mark_context out/context/events.jsonl
python -m tools.train_mark_context out/context/events.jsonl --with-rules
```

Keep the records, labels and trained weights outside Git.
During extraction, the reader uses the Western scan settings and carries musical context between pages.
The test disables the shipped note models because their training data can include these development hymns.
The extractor records the geometry, symbol types and assignments. It omits names, words, pitches and images.

To save an experimental model after evaluation, add `--weights out/context/model.npz` to one training command.
This last fit uses all development groups. Do not use it to measure accuracy on those groups.

## Read the results

| Field | Meaning |
|---|---|
| `timed` | Number of complete event references. All accuracy calculations use this count. |
| `incomplete` | Labels that lack an event assignment. The test reports these separately. |
| `unmatched` | Complete labels without a unique match by symbol and position. These count as errors. |
| `available` | Complete labels with all required targets in the candidate lists. |
| `rule` | Correct assignments from the current reader. |
| `nearest` | Correct assignments from the distance between each mark and nearby events. |
| `network` | Correct assignments from the selected method on groups outside each training fold. |
| `fallback` | Cases where the second method kept the reader selection because a candidate was missing. |
| `gains` | Reader errors that the selected method corrected. |
| `losses` | Correct reader assignments that the selected method changed to errors. |

The test counts a hairpin as one marking. Both ends must match the reference.
A development comparison cannot establish accuracy on new hymns. See the [worklog](worklog.md) for the measured differences.
