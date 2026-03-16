# Sample Inputs For Accuracy Check

These files are ready for upload on `/predict`.

Files created:
- `accuracy_single_R_01.csv`
- `accuracy_single_R_02.csv`
- `accuracy_single_R_03.csv`
- `accuracy_single_M_01.csv`
- `accuracy_batch_4rows.csv`

Notes:
- Each file has 60 features, plus `sample_id` and `target` columns.
- Your app ignores non-feature columns and drops `target` automatically before prediction.
- Use `target` as expected class and compare with app output (`Rock` = `R`, `Mine` = `M`).
