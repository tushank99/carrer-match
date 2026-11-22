Queries: 100 (synthetic, 1 relevant job each)

| variant | recall@10 | recall@100 | MRR | NDCG@10 | P50 ms | P95 ms |
|---|---|---|---|---|---|---|
| bm25 | 0.730 | 0.910 | 0.512 | 0.558 | 94 | 156 |
| dense | 0.520 | 0.640 | 0.429 | 0.446 | 74 | 314 |
| hybrid | 0.600 | 0.920 | 0.449 | 0.473 | 144 | 321 |
| hybrid+rerank | 0.830 | 0.920 | 0.706 | 0.735 | 402 | 689 |
| hybrid+rerank+ltr | 0.840 | 0.920 | 0.727 | 0.753 | 446 | 567 |
