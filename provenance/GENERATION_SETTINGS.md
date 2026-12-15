# Generation settings per model

Supplied by the dataset creators from the production scripts and run logs (2026-11-14). The length
calibration factors and style multiplier were **checked against the released data**: for every model,
`target_len_asked / target_len` equals the factor below for styles 1 and 2, and the factor × 1.20 for
style 4, with no variation between rows.

| Parameter | gpt-oss-20b | ministral-8b | Qwen3.8-27B | DeepSeek-V4-Flash | gemma-4-26b | gemini-3.5-flash-lite |
|---|---|---|---|---|---|---|
| Model ID sent | `openai/gpt-oss-20b` | `ministral-8b-latest` | `Qwen3.8-27B` | `DeepSeek-V4-Flash` | `gemma-4-26b-a4b-it` | `gemini-3.5-flash-lite` |
| Access | NVIDIA NIM | Mistral API | DeepInfra API | DeepInfra API | Google AI Studio (31 cells: DeepInfra) | Google AI Studio |
| Temperature | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 |
| Frequency penalty | 0.3 | 0.3 | 0.0 | 0.3 | not sent (endpoint rejects it) | not sent (endpoint rejects it) |
| Length calibration factor *c* (verified) | 1.150 | 1.154 | 0.904 | 0.980 | 0.870 | 0.570 |
| Characters per token (CPT) | 2.65 | 2.25 | 2.17 | 2.38 | 4.18 | 4.20 |
| Minimum tokens | 1,024 | 1,024 | 1,024 | 1,024 | 1,024 | 3,000 |
| Token headroom | 1.4× | 1.4× | 1.4× | 1.4× | 1.4× | 3.0× |
| Maximum tokens | 16,384 | 16,384 | 16,384 | 16,384 | 16,384 | 16,384 |
| Reasoning control (`extra_body`) | `{"reasoning_effort": "low"}` | none | `{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}` | `{"reasoning": {"enabled": false}}` | `{"reasoning_effort": "minimal"}` | `{"reasoning_effort": "minimal"}` |

Shared by all models: prompt V5; styles 1, 2 and 4; one attempt per cell (59 gpt-oss cells regenerated once
in a refill pass, see `attempt`); the same output clean-up and quality checks.

## Length and token formulas

```
target     = max(60, round(source_length × U(0.90, 1.10)))
asked      = max(60, round(target × c × STYLE_MULT[style]))        STYLE_MULT = {1: 1.00, 2: 1.00, 4: 1.20}
max_tokens = int(min(16384, max(min_tokens, asked / CPT × headroom)))
```

A per-article token cap (instead of a flat one) avoids cutting off exactly the longest articles, which would
skew the length distribution. A row is accepted only if its length is within ±30% of `target`.

## Measured outcome (from the released data, accepted rows)

| Model | Median `len_ratio` |
|---|---|
| gpt-oss-20b | 0.967 |
| ministral-8b | 0.986 |
| Qwen3.8-27B | 0.989 |
| DeepSeek-V4-Flash | 1.031 |
| gemma-4-26b | 1.029 |
| gemini-3.5-flash-lite | 0.986 |
