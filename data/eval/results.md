Queries: 100 (synthetic, 1 relevant job each)

| variant | recall@10 | recall@100 | MRR | NDCG@10 | P50 ms | P95 ms |
|---|---|---|---|---|---|---|
| bm25 | 0.710 | 0.930 | 0.511 | 0.553 | 78 | 118 |
| dense | 0.510 | 0.640 | 0.416 | 0.434 | 58 | 70 |
| hybrid | 0.610 | 0.900 | 0.443 | 0.473 | 125 | 184 |
| hybrid+rerank | 0.810 | 0.900 | 0.679 | 0.709 | 289 | 513 |
| hybrid+rerank+ltr | 0.820 | 0.900 | 0.707 | 0.733 | 336 | 492 |

Best variant `hybrid+rerank+ltr` NDCG@10 lift over `bm25` baseline: +32.6%
