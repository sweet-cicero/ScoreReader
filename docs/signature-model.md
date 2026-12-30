# Key signatures in scanned books

The reader can find different signatures on a page and in the rest of a book.
If the common key replaces a nonzero page vote, the reader checks the printed signs again.
It uses the model only when the local models are on.

## What can change

The model reads a strip at the start of each staff. It counts sequences of sharps or flats.
It uses 96,412 bytes of parameters. NumPy and OpenCV run it on the CPU.
A missing model file leaves the rule decision unchanged.

At least two staves and more than half the group must show the same nonzero count.
A mixed sequence, a different count, or a clear conflict in the sign detector blocks the change.
At least one staff must also show the new signature in the sign detector.
Zero signs do not prove a change to a key without sharps or flats.

The reader checks the complete page if all staves had the same key.
It can check individual systems when a page contains several movements.
The model does not move a note or select the position of the first note.

## Reproduce the model

Use the same local Verovio data files for repeat tests.
The generator needs Python, NumPy, OpenCV, and `rsvg-convert`.
The training step also needs the CPU version of PyTorch.
The offline reader does not use PyTorch.

Select two new folders for the generated data and model.
Replace the first path with the Verovio data folder on the training computer.

```sh
python tools/make_signature_data.py /path/to/verovio/data out/signature-samples
python tools/train_signature_net.py out/signature-samples out/signature-model
```

The generator makes 36,000 training examples without using hymn files.
It varies the scan quality, the staff spacing, and the positions and shapes of the signs.
It uses the Bravura, Leland, Gootville, Leipzig, and Petaluma fonts.
Each sample has a label for the position of each sign and a signed count.
The model learns the positions first. It then learns the sequence of signs.

The training tool selects the best of 15 epochs on 1,500 separate examples.
It tests the selected model on 1,500 more examples in each of two fonts.
These two fonts also occur in training. The examples use different seeds.
The tool saves `signature_net.npz` and `generated.json` in the second folder.
The command leaves the installed reader unchanged.

## Limits

A faint sign can disappear from every staff in a copy.
A repeated defect can produce agreement on a wrong key.
Review the key changes in both exports when a scan has missing or damaged signs.
Keep the generated tests separate from comparisons with printed hymns.
