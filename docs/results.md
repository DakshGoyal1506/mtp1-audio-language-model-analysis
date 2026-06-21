# Saved Local Prediction Summaries

The numbers below come from saved local result files identified in the audit. They are included as workspace summaries, not as certified final thesis tables.

## MMAU

| Saved file | Summary from audit |
|---|---|
| `predictions_MMAU_mini.json` | English MMAU mini saved locally at about `68.10%` |
| `predictions_vad.json` | VAD-oriented MMAU mini saved locally at about `67.80%` |
| `predictions_MMAU_mini_no_decoder.json` | English no-decoder MMAU mini at about `59.40%` |
| `predictions_MMAU_mini_hindi.json` | Hindi MMAU mini at about `59.20%` |
| `predictions_MMAU_mini_hindi_no_decoder.json` | Hindi no-decoder MMAU mini at about `50.80%` |
| `predictions_MMAU_mini_french.json` | French MMAU mini at about `62.40%` |
| `predictions_MMAU_mini_french_no_decoder.json` | French no-decoder MMAU mini at about `54.40%` |
| `predictions_MMAU_mini_italian.json` | Italian MMAU mini at about `62.50%` |
| `predictions_MMAU_mini_italian_no_decoder.json` | Italian no-decoder MMAU mini at about `54.70%` |
| `predictions_MMAU_mini_kannada.json` | Kannada MMAU mini at about `48.70%` |

## MMAR

| Saved file | Summary from audit |
|---|---|
| `predictions_MMAR.json` | local MMAR result at about `49.30%` |
| `predictions.json` | another local MMAR result at about `34.50%` |

## Baselines

| Saved file | Summary from audit |
|---|---|
| `predictions_MMAU_qwen25_omni.json` | Qwen2.5 Omni local MMAU result at about `64.00%` |
| `qwen3/predictions_MMAU_mini_tencent_hindi.json` | Qwen3 Omni local Hindi-oriented MMAU result at about `65.70%` |
| `predictions_MMAU_mini_hindi.json` under `Qwen/` | another Qwen local result at about `39.50%` |

## Q-Former And Decoder Sweeps

The audit also found saved local sweep outputs for:

- English and Hindi Q-Former scaling
- English and Hindi decoder-scaling variants
- translated-decoder comparisons

Those sweep files were intentionally excluded from the cleaned public repo in raw form. Add only compact summary tables later if you confirm which ones belong in the final public narrative.

## Caution

Some full-test saved files in the original workspace evaluated to `0.00%` under the lightweight audit matcher, which likely reflects format mismatch rather than true model performance. Those files should not be used as public headline numbers without manual verification.
