# Table 1

Accuracy (%) beyond the training length (positions 33-128 for Parity, S3 and Dyck-3; 33-256 for the notebook tasks), mean of 3 seeds. HSTT uses the soft stack. Best in bold.

| Task | STT | HSTT | Transformer | LSTM | DeltaProduct |
|---|---|---|---|---|---|
| Parity | 86.5 | 85.0 | 51.1 | **100.0** | 99.3 |
| S3 | 96.1 | 96.9 | 16.7 | **100.0** | 96.9 |
| Dyck-3 | 97.1 | **99.6** | 89.1 | 96.7 | 95.2 |
| Notebook, 16 keys | **76.0** | 75.1 | 45.2 | 19.1 | 44.6 |
| Notebook, 5 notebooks | **63.8** | 61.8 | 38.4 | 14.6 | 35.3 |
| Nested Notebook, 16 keys | 74.9 | **98.6** | 63.1 | 16.3 | 59.1 |
| Nested Notebook, 5 notebooks | 71.0 | **99.9** | 53.4 | 13.8 | 48.1 |
