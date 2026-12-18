Queries: 100 (synthetic, 1 relevant job each)

| variant | recall@10 | recall@100 | MRR | NDCG@10 | P50 ms | P95 ms |
|---|---|---|---|---|---|---|
| bm25 | 0.710 | 0.930 | 0.511 | 0.553 | 82 | 132 |
| dense | 0.490 | 0.610 | 0.419 | 0.432 | 63 | 125 |
| hybrid | 0.570 | 0.910 | 0.422 | 0.445 | 134 | 194 |
| hybrid+rerank | 0.820 | 0.910 | 0.691 | 0.720 | 321 | 651 |
| hybrid+rerank+ltr | 0.830 | 0.910 | 0.716 | 0.742 | 412 | 579 |

Best variant `hybrid+rerank+ltr` NDCG@10 lift over `bm25` baseline: +34.3%
