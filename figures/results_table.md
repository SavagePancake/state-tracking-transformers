| Task | Model | params | seeds | acc @32 (train) | acc @64 | acc @128 |
|---|---|---|---|---|---|---|
| Parity | Transformer | 100,034 | 3 | 96.1 (93.7–98.2) | 74.6 (72.2–77.1) | 62.2 (61.3–63.2) |
| Parity | State-Tracking Transformer | 117,130 | 3 | 100.0 (100.0–100.0) | 99.7 (99.4–100.0) | 88.5 (78.8–100.0) |
| Parity | Stack + State Transformer | 135,800 | 3 | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 95.5 (90.1–99.6) |
| Parity | Stack + State Transformer, hard arg-max stack at test time | | | 100.0 (100.0–100.0) | 98.7 (96.3–99.9) | 87.2 (75.8–96.2) |
| S3 permutations | Transformer | 100,550 | 3 | 37.6 (35.1–39.3) | 27.2 (26.1–27.9) | 21.9 (21.5–22.3) |
| S3 permutations | State-Tracking Transformer | 117,646 | 3 | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 98.7 (96.2–99.9) |
| S3 permutations | Stack + State Transformer | 136,316 | 3 | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 98.1 (97.2–98.6) |
| S3 permutations | Stack + State Transformer, hard arg-max stack at test time | | | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 95.7 (94.3–98.0) |
| Dyck-3 brackets | Transformer | 100,420 | 3 | 99.9 (99.9–99.9) | 98.1 (97.8–98.4) | 92.0 (90.5–93.4) |
| Dyck-3 brackets | State-Tracking Transformer | 117,516 | 3 | 100.0 (100.0–100.0) | 99.7 (99.7–99.7) | 97.9 (97.6–98.4) |
| Dyck-3 brackets | Stack + State Transformer | 136,186 | 3 | 100.0 (100.0–100.0) | 99.9 (99.8–100.0) | 99.1 (98.3–99.5) |
| Dyck-3 brackets | Stack + State Transformer, hard arg-max stack at test time | | | 99.8 (99.4–100.0) | 99.5 (98.5–100.0) | 98.8 (96.4–100.0) |
