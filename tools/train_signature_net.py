"""Train the small key signature network on generated examples.

Keep the highest validation count. Use separate generated samples to check two individual fonts.
The reader uses only the exported NumPy arrays.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def build():
    """Reduce the height to one row. Keep 64 columns for the sequence of signs."""
    layers = []
    channels = 1
    for width, k, stride, pad in [
        (8, (5, 5), (2, 2), (2, 2)),
        (12, (3, 3), (2, 1), (1, 1)),
        (16, (3, 3), (2, 1), (1, 1)),
        (24, (3, 3), (2, 1), (1, 1)),
        (32, (4, 3), (1, 1), (0, 1)),
        (24, (1, 11), (1, 1), (0, 5)),
    ]:
        layers.extend(
            [
                nn.Conv2d(channels, width, k, stride=stride, padding=pad, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ]
        )
        channels = width
    layers.append(nn.Conv2d(channels, 3, 1))
    return nn.Sequential(*layers)


def dataset(folder, name):
    with np.load(folder / (name + '.npz')) as z:
        return tuple(torch.from_numpy(z[k]) for k in ('x', 'y', 'key'))


def forward(net, x):
    return net((x.float() / 255)[:, None].contiguous(memory_format=torch.channels_last)).squeeze(2)


def decode(logits):
    vals = logits.argmax(1)
    start = (vals != 0) & torch.nn.functional.pad(vals[:, 1:] != vals[:, :-1], (1, 0), value=True)
    pos = ((vals == 1) & start).sum(1)
    neg = ((vals == 2) & start).sum(1)
    result = pos - neg
    result[(pos > 0) & (neg > 0)] = 99
    return result


def quality(net, sample):
    net.eval()
    x, _, key = sample
    with torch.inference_mode():
        a = torch.cat([forward(net, i) for i in x.split(64)])
        k = decode(a)
        return {
            'total': len(k),
            'correct': int((key == k).sum()),
            'mixed': int((k == 99).sum()),
            'zero': int((key == 0).sum()),
            'false_starts': int(((key == 0) & (k != 0)).sum()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Folder from make_signature_data.py.')
    parser.add_argument('output', type=Path, help='New folder for the weights and the results.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(973)
    net = build().to(memory_format=torch.channels_last)
    training = dataset(args.input, 'train')
    validation = dataset(args.input, 'validation')
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    n = len(training[0])
    epochs = 15
    print(
        'Training strips', n, 'parameters', sum(w.numel() for w in net.parameters()), 'CPU', torch.__version__
    )
    lr = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.003, epochs=epochs, steps_per_epoch=(n + 63) // 64, pct_start=0.16
    )
    sequence_loss = nn.CTCLoss(blank=0, zero_infinity=False)
    local = nn.CrossEntropyLoss()
    best = -1
    best_state = None
    for epoch in range(epochs):
        net.train()
        t = time.process_time()
        running = 0
        for indices in torch.randperm(n).split(64):
            x, y, k = [a[indices] for a in training]
            z = forward(net, x)
            symbols = torch.where(k > 0, 1, 2).unsqueeze(1).expand(-1, 7).contiguous()
            sign_counts = (y > 0).sum(1)
            lengths = torch.full((len(x),), z.shape[2], dtype=torch.long)
            # Learn the sign centers first. Then also check the sequence with connectionist temporal classification.
            loss = local(z, y.long()) * 3
            if epoch >= 1:
                loss = (
                    loss
                    + sequence_loss(z.log_softmax(dim=1).permute(2, 0, 1), symbols, lengths, sign_counts)
                    * 0.5
                )
            assert torch.isfinite(loss).item()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            lr.step()
            running += float(loss.detach()) * len(x)
        metrics = quality(net, validation)
        print(epoch + 1, round(time.process_time() - t, 2), round(running / n, 4), metrics, flush=True)
        if metrics['correct'] > best:
            best_state = copy.deepcopy(net.state_dict())
            best = metrics['correct']
    assert best_state is not None
    net.load_state_dict(best_state)
    results = {
        name: quality(net, dataset(args.input, name)) for name in ('validation', 'leipzig', 'petaluma')
    }
    assert results['validation']['correct'] == best
    # Store a NumPy version without normalization layers.
    arrays = {}
    for i in range(0, 18, 3):
        layer = torch.nn.utils.fusion.fuse_conv_bn_eval(net[i], net[i + 1])
        arrays[f'w{i // 3}'] = layer.weight.detach().numpy()
        arrays[f'b{i // 3}'] = layer.bias.detach().numpy()
    arrays['w6'] = net[18].weight.detach().numpy()
    arrays['b6'] = net[18].bias.detach().numpy()
    np.savez_compressed(args.output / 'signature_net.npz', **arrays)
    results['bytes'] = sum(a.nbytes for a in arrays.values())
    results['training'] = n
    (args.output / 'generated.json').write_text(json.dumps(results))
    print('Selected', results)


if __name__ == '__main__':
    main()
