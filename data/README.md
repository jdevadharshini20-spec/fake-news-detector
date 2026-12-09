# Dataset

This project uses the **ISOT Fake and Real News Dataset** (about 44,000 articles).

1. Download it from Kaggle: search for **"Fake and Real News Dataset"** by Clement Bisaillon.
2. Unzip and place the two files here:

```
data/raw/Fake.csv
data/raw/True.csv
```

The data files are not committed to Git (see `.gitignore`).

Prefer your own data? Use a CSV with a `text` column and a `label` column (1 = fake, 0 = real)
and load it with `fakenews.data.load_csv`.
