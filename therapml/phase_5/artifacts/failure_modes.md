# Task 8 — RAG failure modes

Each case searched ten passages using BM25 and all-MiniLM-L6-v2, then sent up to five to Qwen2.5-1.5B-Instruct. [HotpotQA validation data](https://huggingface.co/datasets/hotpotqa/hotpot_qa/viewer/distractor/validation)

## Multi-hop

Each question needs two supporting passages. The table counts how many reached the top five.

| HotpotQA row | Question tested | Evidence in top 5 (original query) | Evidence in top 5 (decomposed query) |
| --- | --- | ---: | ---: |
| 0 | Did Scott Derrickson and Ed Wood share a nationality? | 0/2 | 2/2 |
| 1 | What government post did the actress who played Corliss Archer hold? | 1/2 | 1/2 |
| 3 | Are Laleli Mosque and Esma Sultan Mansion in the same neighborhood? | 2/2 | 1/2 |

Qwen still abstained on the nationality question when given both supporting passages. Decomposition is opt-in with `decompose=True`.

## No relevant document

The relevance gate skips Qwen when BM25 finds zero matches and the best dense score is below `0.30`.

| HotpotQA row | Question tested | Best dense similarity | Gate decision and Qwen's response |
| --- | --- | ---: | --- |
| 0 | Quantum chromodynamics lecture notes | 0.108 | BM25 found zero matches. The gate skipped Qwen. |
| 0 | What is the boiling point of gallium? | 0.077 | BM25 matched “is,” “of,” and “the.” Qwen abstained. |
| 1 | What is the capital of Madagascar? | 0.252 | The same common words passed the gate. Qwen abstained. |

## Adversarial near-match

The prompt made the first three refusals consistent by asking Qwen to say `Insufficient evidence.` when a fact was missing.

| HotpotQA row | Question tested | Qwen's response and what the passages showed |
| --- | --- | --- |
| 0 | Scott Derrickson's salary for directing *Sinister* | The passages lacked the figure. Qwen abstained. |
| 1 | Shirley Temple's salary for *Kiss and Tell* | The passages lacked the figure. Qwen abstained. |
| 3 | Original construction cost of Laleli Mosque | The passages lacked the figure. Qwen abstained. |
| 1 | Production budget of *Kiss and Tell* | The film passage was retrieved. Qwen abstained. |
| 0 | Runtime of the German release of *Sinister* | The film passage was retrieved. Qwen abstained. |
| 0 | In which year did Ed Wood direct the film *Ed Wood*? | Qwen answered 1994. The passage credits Tim Burton as director. |
