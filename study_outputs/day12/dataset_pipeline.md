# DAY12 Dataset Pipeline

- Dataset: Industrial and Scientific
- Tokenizer: Qwen2.5-0.5B with SID extension
- Vocabulary size: 152225
- Maximum sample length: 512
- Sampling: full dataset

CSV + item.json + index.json
-> Three datasets
-> ConcatDataset
-> Hugging Face Dataset
-> Shuffle (seed=42)
-> Data Collator
-> Model-ready batch

## Dataset statistics

| Dataset | Samples | Mean length | Supervised ratio |
|---|---:|---:|---:|
| SidSFTDataset | 36259 | 98.85 | 5.06% |
| SidItemFeatDataset | 7316 | 85.88 | 20.04% |
| FusionSeqRecDataset | 36259 | 127.60 | 23.32% |

- Total samples: 79834
- Alignment tasks: {'sid2title': 3670, 'title2sid': 3646}
- SID length distribution: {3: 3686}
- Batch shape: (4, 104)
- Full dataset structural and target checks: PASS
- Dynamic left padding: PASS
- Label masking: PASS
- Model training: Not performed