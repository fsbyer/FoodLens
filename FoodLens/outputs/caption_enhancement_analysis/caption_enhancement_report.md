# Caption Enhancement Results

Validation only; the fixed training/validation split, 4,965-token vocabulary, and caption evaluation protocol are shared. Best checkpoints are selected by validation CIDEr-D. Elapsed seconds sum per-epoch timers, which include training and validation but exclude startup/checkpoint writing.

| Model | Best epoch | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | Params (M) | Epoch seconds (train+val) | Peak alloc (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A2-Base | 21 | 0.3479 | 0.1873 | 0.1100 | 0.0662 | 0.1301 | 0.2932 | 0.5490 | 35.97 | 3305.0 | 0.813 |
| A2-HR-320 | 27 | 0.3567 | 0.1974 | 0.1189 | 0.0726 | 0.1357 | 0.2976 | 0.5895 | 35.97 | 3951.0 | 0.894 |
| A3-Base | 25 | 0.3330 | 0.1759 | 0.1016 | 0.0597 | 0.1245 | 0.2776 | 0.4862 | 108.12 | 4549.3 | 1.016 |
| A3-FT-4-blocks | 27 | 0.3420 | 0.1831 | 0.1076 | 0.0642 | 0.1293 | 0.2859 | 0.5198 | 108.12 | 4771.7 | 1.454 |
| A3-CLIP | 3 | 0.2816 | 0.1257 | 0.0595 | 0.0230 | 0.0848 | 0.2308 | 0.1378 | 108.12 | 3989.7 | 1.023 |

## Validation Generation Diagnostics

Word and repeated-bigram counts use a shared lowercase Unicode word tokenizer and are descriptive only.
Exact-caption duplicates are counted after whitespace normalization and lowercasing.

| Model | Mean / median words | Min–max | Unique full captions | Samples in repeated full captions | Adjacent repeated word | Captions with repeated bigram |
|---|---:|---:|---:|---:|---:|---:|
| A2-Base | 18.03 / 17.0 | 7–38 | 993 | 0 | 24 | 478 |
| A2-HR-320 | 18.18 / 17.0 | 8–38 | 993 | 0 | 12 | 482 |
| A3-Base | 17.90 / 17.0 | 8–56 | 992 | 2 | 34 | 326 |
| A3-FT-4-blocks | 18.03 / 17.0 | 9–40 | 993 | 0 | 23 | 352 |
| A3-CLIP | 19.77 / 19.0 | 12–23 | 33 | 988 | 0 | 82 |

## Validation Example Findings

Validation-only examples showed that the larger-resolution A2 model usually retained the broad dish category while improving visible detail. A3-CLIP frequently produced a repeated generic caption, and A2/A3 variants still showed fine-grained category confusion and repetition. Sample filenames, reference captions, and individual generations are excluded from the shared copy; the aggregate diagnostics above remain available.
