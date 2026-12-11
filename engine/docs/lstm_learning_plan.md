# Πλάνο εκμάθησης: LSTM Forecasting στο KAIROS

Πλάνο 8 εβδομάδων για κάποιον χωρίς προηγούμενη εμπειρία σε deep learning /
time series forecasting, ώστε να φτάσει στο σημείο να μπορεί να δουλέψει
πάνω στο πραγματικό LSTM module του project (`kairos/core/lstm_forecaster.py`)
και στα τρία ανοιχτά θέματα από το slide "Forecasting: το LSTM & τι μετά"
(R&D · Ομάδα 5):

1. **#11 — FDI covariate δεν βοήθησε**: χρειάζεται σωστή κατανόηση feature
   engineering, z-scoring, availability flags, panel data.
2. **#12 — Λείπει πρωτόκολλο αξιολόγησης**: fixed seeds, πολλαπλά runs,
   στατιστική σημαντικότητα — προαπαιτούμενο πριν από οτιδήποτε άλλο.
3. **#13 — Άλλη αρχιτεκτονική (TFT); Πρώτα fair baseline**: χρειάζεται
   κατανόηση κλασικών στατιστικών μοντέλων (ARIMA/VAR) για δίκαιη σύγκριση
   πριν σκεφτούμε Temporal Fusion Transformer.

Κάθε εβδομάδα έχει: τι να διαβάσεις/παρακολουθήσεις, τι να εξασκηθείς, και
πώς συνδέεται με το πραγματικό codebase.

---

## Προαπαιτούμενα (πριν την Εβδομάδα 1)

- Βασικό Python (functions, loops, list/dict comprehensions).
- Άνεση με `git` (clone, branch, commit) — θα δουλεύεις πάνω στο repo.
- Δεν χρειάζεται προηγούμενη γνώση machine learning ή γραμμικής άλγεβρας σε
  βάθος· καλύπτεται στις πρώτες εβδομάδες.

---

## Εβδομάδα 1 — NumPy, Pandas, και τι είναι ένα time series

**Στόχος:** να διαβάζεις άνετα κώδικα σαν `np.diff(np.log(va))` και να
καταλαβαίνεις γιατί το project δουλεύει με log-growth αντί για raw values.

- Pandas: [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) (official docs)
- NumPy: [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html)
- Time series βασικά: Hyndman & Athanasopoulos, *Forecasting: Principles and
  Practice* (δωρεάν online) — [Κεφάλαιο 2: Time series graphics](https://otexts.com/fpp3/graphics.html)
  και [Κεφάλαιο 9.1: Stationarity and differencing](https://otexts.com/fpp3/stationarity.html)

**Εξάσκηση:** Άνοιξε `kairos/data/loader.py` και `kairos/core/lstm_forecaster.py`
γραμμές 95-115 (`_country_features`). Γράψε σε ένα notebook/script τι κάνει
κάθε γραμμή — ιδίως γιατί χρησιμοποιεί `np.diff(np.log(x))` (= περίπου
ποσοστιαία μεταβολή) αντί για raw `VA_Q`.

---

## Εβδομάδα 2 — Βασικά Machine Learning: train/val split, overfitting, metrics

**Στόχος:** να καταλαβαίνεις τι σημαίνει "val RMSE 0.0592" και γιατί η
temporal (όχι random) διαχωρισμός σε train/val έχει σημασία εδώ.

- StatQuest (YouTube): [Machine Learning Fundamentals: Bias and Variance](https://www.youtube.com/watch?v=EuBBz3bI-aA), [R² and RMSE](https://www.youtube.com/watch?v=zMFdb__sUpw)
- [Train/Test split και γιατί σε time series ΔΕΝ κάνεις random shuffle](https://otexts.com/fpp3/accuracy.html) (fpp3, κεφ. 5.9-5.10)

**Εξάσκηση:** Στο `kairos/core/lstm_forecaster.py`, δες τη συνάρτηση
`_build_dataset` (γραμμές 150-173): το `val_frac` παίρνει το **τελευταίο**
20% των windows κάθε χώρας, όχι τυχαίο δείγμα. Εξήγησε γραπτά γιατί τυχαίο
split θα ήταν "data leakage" εδώ.

---

## Εβδομάδα 3 — Νευρωνικά δίκτυα & RNN/LSTM θεωρία

**Στόχος:** να καταλαβαίνεις τι κάνει ένα LSTM cell και γιατί το project το
προτιμά από ένα απλό feedforward network για sequential data.

- 3Blue1Brown (YouTube): [Neural Networks series, επεισόδια 1-2](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (πώς μαθαίνει ένα δίκτυο, backpropagation — εποπτικά)
- Christopher Olah: [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — το κλασικό reference, διάβασέ το προσεκτικά
- d2l.ai (δωρεάν διαδραστικό βιβλίο): [Κεφάλαιο 10: Modern RNNs (LSTM/GRU)](https://d2l.ai/chapter_recurrent-modern/lstm.html)

**Εξάσκηση:** Στο `_build_model` (γραμμές 188-201), εντόπισε: `nn.LSTM(in_dim,
hidden, batch_first=True)` και `self.head = nn.Linear(hidden, horizon)`.
Σχεδίασε στο χαρτί το σχήμα των tensors που μπαίνουν/βγαίνουν (batch,
lookback, features) → (batch, horizon).

---

## Εβδομάδα 4 — PyTorch practical

**Στόχος:** να μπορείς να γράψεις/τροποποιήσεις ένα training loop σαν αυτό
στο `train_lstm_forecaster`.

- Official: [Deep Learning with PyTorch: A 60 Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- Official: [Training a classifier](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) (ίδιο pattern: forward → loss → backward → step)
- [PyTorch time series forecasting tutorial (LSTM)](https://pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html) (arch. διαφορετική αλλά ίδιο training loop pattern)

**Εξάσκηση:** Διάβασε ολόκληρη τη συνάρτηση `train_lstm_forecaster`
(γραμμές 204-292) γραμμή-γραμμή. Εντόπισε: πού γίνεται early stopping
(`bad_epochs >= patience`), πού αποθηκεύεται το best model state, και γιατί
(comment στις γραμμές 219-226 — NaN loss bug).

---

## Εβδομάδα 5 — Reproducibility & πειραματικό πρωτόκολλο (→ item #12)

**Στόχος:** να μπορείς να υλοποιήσεις fixed-seed, multi-run πρωτόκολλο — το
πιο επείγον από τα τρία ανοιχτά θέματα, γιατί είναι προαπαιτούμενο για τα
άλλα δύο.

- [PyTorch: Reproducibility docs](https://pytorch.org/docs/stable/notes/randomness.html) — `torch.manual_seed`, γιατί ακόμα και με seed υπάρχει non-determinism σε GPU ops
- Henderson et al., [*Deep Reinforcement Learning that Matters*](https://arxiv.org/abs/1709.06560) (2018) — ίδιο πρόβλημα σε άλλο πεδίο (RL): διαφορετικά seeds δίνουν πολύ διαφορετικά αποτελέσματα, χρειάζεται αναφορά mean ± std πάνω από πολλά runs
- [Σύντομο practical guide: πώς αναφέρεις αποτελέσματα με πολλά seeds](https://otexts.com/fpp3/accuracy.html#cross-validation) (η λογική CV μεταφέρεται και εδώ)

**Εξάσκηση (πρακτική, στο repo):**
1. Πρόσθεσε `torch.manual_seed(seed)` (και `np.random.seed(seed)`) στην αρχή
   του `train_lstm_forecaster`, ως νέο optional argument.
2. Τρέξε training 5 φορές με seeds `[0,1,2,3,4]` για τον ίδιο κλάδο, κράτα
   το `val_rmse` κάθε φορά.
3. Υπολόγισε mean ± std. Αυτό είναι ακριβώς το νούμερο (`stdev ≈0.001`) που
   αναφέρεται στο slide item #11 — τώρα θα ξέρεις πώς παράχθηκε.

---

## Εβδομάδα 6 — Κλασικά στατιστικά μοντέλα: ARIMA / VAR (→ item #13)

**Στόχος:** να μπορείς να φτιάξεις ένα "fair baseline" per-country ARIMA ή
VAR, ώστε το LSTM να συγκρίνεται δίκαια πριν εξεταστεί οτιδήποτε πιο
πολύπλοκο (TFT).

- fpp3: [Κεφάλαιο 9: ARIMA models](https://otexts.com/fpp3/arima.html) — διάβασε ολόκληρο, είναι το βασικό reference
- fpp3: [Κεφάλαιο 11.2: Vector autoregressions (VAR)](https://otexts.com/fpp3/VAR.html)
- Python πρακτική: [statsmodels ARIMA tutorial](https://www.statsmodels.org/stable/examples/notebooks/generated/tsa_arma_0.html)

**Εξάσκηση:** Φτιάξε ένα per-country AR(p) ή ARIMA baseline πάνω στο ίδιο
`VA_Q` growth series που χρησιμοποιεί το LSTM (ίδιο lookback/horizon logic
με `_country_features`), υπολόγισε RMSE στο ίδιο temporal val split, και
σύγκρινε με το `val_rmse` του LSTM. Αυτό είναι ακριβώς η "δίκαιη σύγκριση"
που ζητά το slide πριν σκεφτούμε TFT.

---

## Εβδομάδα 7 — Feature engineering & panel data discipline (→ item #11)

**Στόχος:** να καταλαβαίνεις γιατί το FDI feature δεν βοήθησε, και πώς να
αξιολογείς σωστά ένα νέο covariate (χωρίς να ξεγελαστείς από θόρυβο).

- [Data leakage σε time series](https://machinelearningmastery.com/data-leakage-machine-learning/) (Jason Brownlee — καλή εισαγωγή στο πρόβλημα)
- Wooldridge, *Introductory Econometrics* — έννοιες panel data (δεν χρειάζεται
  ολόκληρο το βιβλίο, μόνο η λογική "fixed effects" / country-level
  normalization· αν δεν έχεις πρόσβαση, οποιοδήποτε σύντομο online άρθρο για
  "panel data z-scoring per entity" αρκεί)

**Εξάσκηση:** Διάβασε `_fdi_columns` (γραμμές 75-92) και το comment στις
γραμμές 35-41 (γιατί χρειάζεται `fdi_available` flag). Μετά διάβασε το slide
item #11 ξανά: με stdev θορύβου ≈0.001 και διαφορά 0.0592 vs 0.0589, γράψε
γραπτά γιατί αυτό ΔΕΝ μετράει ως βελτίωση, και τι θα χρειαζόταν (π.χ.
πολλαπλά seeds ανά config — Εβδομάδα 5) για να το κρίνεις σωστά.

---

## Εβδομάδα 8 — Synthesis: εφαρμογή στο πραγματικό πρόβλημα

**Στόχος:** να συνδυάσεις όλα τα παραπάνω σε ένα μίνι πείραμα πάνω στο
πραγματικό module.

1. Εφάρμοσε το fixed-seed πρωτόκολλο (Εβδ. 5) σε 5 seeds.
2. Τρέξε το fair ARIMA/VAR baseline (Εβδ. 6) στα ίδια δεδομένα.
3. Σύγκρινε LSTM vs baseline: mean val RMSE ± std και για τα δύο.
4. Γράψε ένα σύντομο report (2-3 παράγραφοι): νικάει το LSTM καθαρά το
   baseline; Αν ναι, το FDI feature (Εβδ. 7) αλλάζει κάτι πλέον με σωστό
   πρωτόκολλο; Αν το LSTM δεν νικάει καθαρά, τεκμηρίωσε γιατί δεν προχωράμε
   ακόμα σε TFT — ίδια λογική με το slide.

**Προαιρετικό stretch goal** (μόνο αν το LSTM νικάει καθαρά το baseline):
- Lim et al., [*Temporal Fusion Transformers for Interpretable Multi-horizon
  Time Series Forecasting*](https://arxiv.org/abs/1912.09363) (2019) — το
  paper που αναφέρεται στο thesis chapter 16.9.

---

## Γρήγορη αναφορά: ποιο αρχείο διαβάζεις πότε

| Εβδομάδα | Αρχείο στο repo |
|---|---|
| 1 | `kairos/data/loader.py`, `lstm_forecaster.py:95-115` |
| 2 | `lstm_forecaster.py:150-173` (`_build_dataset`) |
| 3 | `lstm_forecaster.py:188-201` (`_build_model`) |
| 4 | `lstm_forecaster.py:204-292` (`train_lstm_forecaster`) |
| 5 | `lstm_forecaster.py:204` (πρόσθεσε seed control) |
| 6 | νέο script: per-country ARIMA baseline |
| 7 | `lstm_forecaster.py:35-41, 75-92` (FDI feature) |
| 8 | όλα μαζί — mini πείραμα + report |
