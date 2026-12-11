# CottonCare: numbers for the report
Made by `src/report_figures.py` from the CSV files in `results/`.

## Data
- SAR-CLD-2024 originals after cleaning: train 1487, val 319, test 319 (seed 42, grouped by near-duplicates).
- Near-duplicate pairs found (pHash distance ≤ 4): 293; cross-class pairs: 32.
- Source: `split_counts.csv`, `duplicate_pairs.csv`, `data_summary.txt`.

## Classifier (SAR-CLD-2024 test split)
| name | split | accuracy | macro_f1 |
| --- | --- | --- | --- |
| majority_class | test | 0.273 | 0.061 |
| random_forest | test | 0.893 | 0.891 |
| cnn_small_noaug | test | 0.953 | 0.958 |
| cnn_small_aug | test | 0.956 | 0.957 |

Training (CPU): cnn_small_noaug: best epoch 15, 8.3 min; cnn_small_aug: best epoch 15, 11.3 min

## External test (shared classes: Bacterial Blight, Healthy Leaf)
| model | dataset | images | accuracy | macro_f1 | recall_Bacterial Blight | recall_Healthy Leaf |
| --- | --- | --- | --- | --- | --- | --- |
| cnn_small_noaug | SAR-CLD test | 75 | 0.96 | 0.973 | 0.921 | 1.0 |
| cnn_small_noaug | EWU external | 350 | 0.091 | 0.159 | 0.006 | 0.181 |
| cnn_small_aug | SAR-CLD test | 75 | 0.947 | 0.959 | 0.895 | 1.0 |
| cnn_small_aug | EWU external | 350 | 0.317 | 0.41 | 0.039 | 0.608 |

## Confidence rule (app model)
| dataset | images | share_high | share_medium | share_low | accuracy_all | accuracy_high | top2_accuracy_medium |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SAR-CLD validation | 319 | 0.947 | 0.047 | 0.006 | 0.956 | 0.98 | 1.0 |
| SAR-CLD test | 319 | 0.953 | 0.038 | 0.009 | 0.956 | 0.98 | 0.917 |
| EWU shared classes | 350 | 0.694 | 0.231 | 0.074 | 0.317 | 0.37 | 0.481 |
| EWU unseen diseases | 732 | 0.615 | 0.281 | 0.104 |  |  |  |

Thresholds: high if top-1 ≥ 0.7538 (≥ 98% accuracy on validation); low if < 0.5.

## Advice: automatic checks (20 cases)
| group | cases | llm_answered | passed_safety_check | cites_rows | cites_only_retrieved_rows | has_4_headings_high | median_seconds | median_words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 20 | 20 | 20 | 20 | 20 | 18/18 | 6.6 | 197 |
| en | 7 | 7 | 7 | 7 | 7 | 6/6 | 3.5 | 240 |
| ru | 7 | 7 | 7 | 7 | 7 | 6/6 | 7.7 | 189 |
| uz | 6 | 6 | 6 | 6 | 6 | 6/6 | 8.2 | 193 |

## Advice: ratings (1-5)
| rater | group | rated_cases | llm_correctness | llm_clarity | table_clarity |
| --- | --- | --- | --- | --- | --- |
| claude | all | 20 | 4.1 | 3.8 | 2.35 |
| claude | en | 7 | 4.57 | 4.0 | 3.0 |
| claude | ru | 7 | 4.0 | 4.14 | 2.0 |
| claude | uz | 6 | 3.67 | 3.17 | 2.0 |

## Figures
| File | Shows |
|---|---|
| fig_pipeline.png | system overview (two AI areas) |
| class_counts.png, example_grid.png | data |
| duplicate_examples.png | data problem: near-duplicates / label conflicts |
| fig_model_comparison.png | baselines vs. CNN |
| fig_per_class_recall.png | recall per class |
| confusion_cnn_small_aug_test.png | confusion matrix (app model) |
| train_curve_small_aug.png | training curve |
| fig_domain_shift.png, confusion_cnn_small_aug_ewu.png | external test drop |
| gradcam_sar_test_small_aug.png, gradcam_ewu_small_aug.png | where the model looks |
| coverage_curve.png, fig_confidence_bands.png | confidence rule |
| advice_ratings.png | advice rating (after you rate) |
| report/app_sketch.png + app screenshots | the app |