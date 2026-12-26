# Stage 3 data card

Built by `scripts/prepare_corpus.py`. Token counts include one `<|endoftext|>` per document.

## fineweb-edu

- Built 2026-12-26 in 3 minutes.
- Tokenizer: `tokenizers/fineweb-edu-32k.json`, 32,768 ids, SHA-256 `d69a2e427c83011e…`.
- Documents read: 3,661,000. Kept: 3,596,131.
- Training: 3,675,338,398 tokens in 37 shards, 16.94 GB of text, 4.615 bytes per token.
- Validation: 18,515,949 tokens, 4.617 bytes per token.

| Removed because | Documents |
| --- | --- |
| exact duplicate | 56,589 |
| broken encoding | 5,788 |
| too short | 1,269 |
| 13-word overlap with the yardstick | 1,223 |

Filters: under 50 words is too short; 13-word runs are compared with 7,059 yardstick documents (1,723,335 distinct runs, of which 841 common phrases found in more than 10 documents here are ignored); FineWeb-Edu documents from CC-MAIN-2025-26 are dropped; 0.5% of documents go to validation.

## tinystories

- Built 2026-12-26 in 0 minutes.
- Tokenizer: `tokenizers/fineweb-edu-32k.json`, 32,768 ids, SHA-256 `d69a2e427c83011e…`.
- Documents read: 2,119,719. Kept: 1,770,348.
- Training: 394,007,112 tokens in 4 shards, 1.56 GB of text, 3.979 bytes per token.
- Validation: 1,962,581 tokens, 3.975 bytes per token.

| Removed because | Documents |
| --- | --- |
| exact duplicate | 316,201 |
| 13-word overlap with the yardstick | 32,920 |
| too short | 243 |
| broken encoding | 7 |

Filters: under 20 words is too short; 13-word runs are compared with 7,059 yardstick documents (1,723,335 distinct runs, of which 12,065 common phrases found in more than 10 documents here are ignored); FineWeb-Edu documents from CC-MAIN-2025-26 are dropped; 0.5% of documents go to validation.
