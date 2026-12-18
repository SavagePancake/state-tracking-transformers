# All results

Mean of 3 seeds, in %. *Beyond* = positions after the 32 training operations (as in Table 1); *at 32* = test sequences of the training length. HSTT (hard) = HSTT tested with the discrete stack.

## Accuracy beyond the training length

| Setting | STT | HSTT | Transformer | LSTM | DeltaProduct | DP + Transformer | HSTT (hard) |
|---|---|---|---|---|---|---|---|
| Parity | 86.5 | 85.0 | 51.1 | 100.0 | 99.3 | 94.5 | 82.1 |
| S3 | 96.1 | 96.9 | 16.7 | 100.0 | 96.9 | 61.0 | 89.1 |
| Dyck-3 | 97.1 | 99.6 | 89.1 | 96.7 | 95.2 | 94.3 | 100.0 |
| Notebook, 4 keys | 77.9 | 75.5 | 45.2 | 40.0 | 45.1 | 45.5 | 75.6 |
| Notebook, 16 keys | 76.0 | 75.1 | 45.2 | 19.1 | 44.6 | 45.1 | 73.2 |
| Notebook, 32 keys | 50.6 | 61.7 | 45.6 | 13.2 | 27.5 | 45.1 | 61.8 |
| Notebook, 5 notebooks | 63.8 | 61.8 | 38.4 | 14.6 | 35.3 | 38.4 | 61.5 |
| Notebook, 8 notebooks | 32.4 | - | 32.3 | 13.1 | 20.8 | 32.5 | - |
| Nested Return | 61.6 | 75.5 | 54.0 | 87.5 | 76.7 | 67.5 | 73.3 |
| Nested Notebook, 4 keys | 68.1 | 98.0 | 61.0 | 37.7 | 74.7 | 85.3 | 99.9 |
| Nested Notebook, 16 keys | 74.9 | 98.6 | 63.1 | 16.3 | 59.1 | 86.5 | 100.0 |
| Nested Notebook, 32 keys | 72.9 | 99.5 | 61.4 | 13.4 | 28.4 | 80.9 | 100.0 |
| Nested Notebook, 5 notebooks | 71.0 | 99.9 | 53.4 | 13.8 | 48.1 | 81.2 | 100.0 |
| Notebook, 16 keys, 250k parameters | 97.2 | 80.3 | 45.1 | 18.2 | 36.8 | 45.2 | 79.9 |
| Notebook, 16 keys, 500k parameters | 99.2 | 94.7 | 45.1 | 17.8 | 45.2 | 45.2 | 94.6 |

## Accuracy at the training length (32 operations)

| Setting | STT | HSTT | Transformer | LSTM | DeltaProduct | DP + Transformer | HSTT (hard) |
|---|---|---|---|---|---|---|---|
| Parity | 100.0 | 100.0 | 95.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| S3 | 100.0 | 100.0 | 38.8 | 100.0 | 100.0 | 81.9 | 100.0 |
| Dyck-3 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 99.8 | 99.9 |
| Notebook, 4 keys | 100.0 | 100.0 | 47.2 | 43.2 | 46.1 | 49.3 | 100.0 |
| Notebook, 16 keys | 100.0 | 100.0 | 46.9 | 20.3 | 46.1 | 48.0 | 100.0 |
| Notebook, 32 keys | 81.8 | 100.0 | 45.9 | 17.1 | 27.9 | 48.6 | 99.7 |
| Notebook, 5 notebooks | 100.0 | 100.0 | 41.3 | 17.2 | 36.2 | 45.1 | 100.0 |
| Notebook, 8 notebooks | 49.4 | - | 35.4 | 15.5 | 21.3 | 41.4 | - |
| Nested Return | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 93.0 |
| Nested Notebook, 4 keys | 99.9 | 100.0 | 70.9 | 48.7 | 89.0 | 97.2 | 100.0 |
| Nested Notebook, 16 keys | 99.8 | 100.0 | 76.1 | 20.2 | 66.3 | 96.2 | 100.0 |
| Nested Notebook, 32 keys | 99.0 | 100.0 | 72.7 | 16.5 | 31.0 | 94.7 | 100.0 |
| Nested Notebook, 5 notebooks | 98.9 | 100.0 | 64.7 | 17.6 | 56.4 | 94.1 | 100.0 |
| Notebook, 16 keys, 250k parameters | 100.0 | 100.0 | 46.9 | 20.5 | 37.4 | 50.8 | 100.0 |
| Notebook, 16 keys, 500k parameters | 100.0 | 100.0 | 47.1 | 21.0 | 46.0 | 51.3 | 100.0 |

## Per seed (beyond the training length)

| Setting | Model | Seeds 0, 1, 2 |
|---|---|---|
| Notebook, 32 keys | STT | 52.5, 53.7, 45.6 |
| Nested Return | HSTT | 50.1, 79.0, 97.3 |
| Notebook, 16 keys | STT | 90.3, 75.2, 62.6 |
| Notebook, 16 keys, 500k parameters | STT | 99.3, 98.5, 99.7 |

## Depth stress test

Test sequences of 256 operations in which every sequence reaches exactly the given nesting depth (training sequences reach at most 8). HSTT uses the hard stack here. Accuracy in %, mean of 3 seeds.

| Setting | Model | depth 1 | depth 2 | depth 4 | depth 8 | depth 16 | depth 32 | depth 64 |
|---|---|---|---|---|---|---|---|---|
| Nested Notebook, 16 keys | STT | 82.23 | 79.60 | 75.97 | 74.99 | 73.69 | 68.56 | 55.44 |
| Nested Notebook, 16 keys | HSTT | 99.99 | 99.99 | 100.00 | 100.00 | 100.00 | 99.97 | 99.84 |
| Nested Notebook, 16 keys | Transformer | 86.16 | 69.34 | 61.50 | 59.71 | 57.53 | 54.86 | 51.48 |
| Nested Notebook, 16 keys | LSTM | 18.29 | 17.53 | 17.19 | 17.22 | 16.90 | 16.32 | 14.73 |
| Nested Notebook, 16 keys | DeltaProduct | 80.52 | 64.94 | 57.32 | 53.78 | 52.87 | 50.72 | 47.91 |
| Nested Notebook, 16 keys | DP + Transformer | 96.42 | 91.01 | 86.58 | 83.69 | 80.93 | 73.54 | 58.59 |

## HSTT stack actions

How often each layer's stack controller chooses the true push / pop / no-op (hard stack, length 256). The controller is never told the true actions.

| Setting | Seed | Layer 1 | Layer 2 |
|---|---|---|---|
| Nested Notebook, 16 keys | 0 | 99.5 | 55.3 |
| Nested Notebook, 16 keys | 1 | 77.0 | 98.9 |
| Nested Notebook, 16 keys | 2 | 49.9 | 99.5 |
