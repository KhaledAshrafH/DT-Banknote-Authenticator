<div align="center">

<img src="assets/DT-Banknote-Authenticator-cover-rounded.png" alt="DT Banknote Authenticator cover" width="100%" />

# DT Banknote Authenticator

**Decision trees that spot forged banknotes with about 98% accuracy, plus experiments that show how accuracy and tree size grow as the training set goes from 25% to 70%, all written up as a PDF report.**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib" />
</p>

<a href="https://khaledashraf.vercel.app/en/projects/decision-tree"><b>Portfolio</b></a> &nbsp;•&nbsp; <a href="https://github.com/KhaledAshrafH/DT-Banknote-Authenticator/issues"><b>Report an Issue</b></a>

</div>

---

## 📖 About

**DT Banknote Authenticator** trains **decision trees** to tell **genuine banknotes from forgeries** using four numbers measured on each note's image. It then asks a simple question: *how much training data does a tree need, and what does more data do to the tree?* Two experiments answer it with repeated random splits, two plots and an auto-generated **PDF report**.

| | |
|---|---|
| 🗂️ **Dataset** | 1,372 banknotes · 4 features (`variance`, `skewness`, `curtosis`, `entropy`) · classes 0 / 1 (762 / 610) |
| 🌳 **Model** | scikit-learn `DecisionTreeClassifier` with default settings |
| 🧪 **Experiment 1** | **25%** training data, 5 random splits |
| 📈 **Experiment 2** | **30, 40, 50, 60, 70%** training data, 5 random splits each: mean, max and min of accuracy and tree size |
| 🎯 **Accuracy** | About **96%** with 25% of the data, about **98%** with 70% |
| 📄 **Output** | `exp1.png`, `exp2.png`, `DecisionTreeReport.pdf` |

## 🔄 How It Works

```mermaid
flowchart LR
    A[BankNote_Authentication.csv<br/>1,372 rows] --> B[Features X · class Y]
    B --> C[Experiment 1<br/>train on 25% · 5 runs]
    B --> D[Experiment 2<br/>train on 30 … 70% · 5 runs each]
    C --> E[train_test_split<br/>→ fit tree → predict]
    D --> E
    E --> F[Accuracy<br/>+ node count]
    F --> G[Mean · max · min<br/>per training size]
    G --> H[exp1.png · exp2.png]
    G --> I[DecisionTreeReport.pdf]
```

Every run takes a new random split with `train_test_split`, grows a full tree on the training part, and records two numbers:

- **Accuracy** on the held-out part, from `measureAccuracy`.
- **Tree size**, the number of nodes in the tree (`clf.tree_.node_count`).

## 📊 Results

Five runs per size give a rough picture. To smooth it out, each training size from 25% to 70% was rerun **200 times** with the same code:

<p align="center">
  <img src="assets/dt-experiments.png" alt="Mean test accuracy rises from 96.4% to 98.2% and mean tree size from 30 to 46 nodes as the training share goes from 25% to 70%" width="100%" />
</p>

| Training share | 25% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|
| **Mean accuracy** | 96.4% | 96.9% | 97.6% | 97.9% | 98.1% | 98.2% |
| **Accuracy range** | 90.8–98.8% | 93.9–99.1% | 94.5–99.3% | 95.2–99.3% | 95.8–99.5% | 95.2–99.8% |
| **Mean tree size** | 29.6 nodes | 32.2 | 36.0 | 39.5 | 42.7 | 46.0 |

- **More data, better trees.** Accuracy climbs about 2 points from 25% to 70%, and most of the gain comes before 50%.
- **More data, bigger trees.** With no depth limit, the tree keeps splitting until every leaf is pure, so more examples mean more splits: about 30 nodes at 25%, about 46 at 70%.
- **Five runs are noisy.** A single run of `main.py` can even show 50% beating 70%, as in this sample report:

```text
Experiment 2 · Accuracy for each iteration
Iteration     Mean       Max       Min
   30%       0.96337   0.97711   0.95317
   40%       0.9767    0.98422   0.95631
   50%       0.98134   0.98542   0.97376
   60%       0.98069   0.98543   0.96721
   70%       0.97816   0.98544   0.96845
```

## 📄 The PDF Report

Every run writes `DecisionTreeReport.pdf` with:

- the date, time and authors;
- **Experiment 1:** a table of the 5 runs at 25% training data;
- **Experiment 2:** mean, max and min of accuracy and of tree size for each training size;
- the two plots: mean accuracy (`exp1.png`) and mean tree size (`exp2.png`) against training size.

> [!NOTE]
> **Reading the report:** in the Experiment 1 table, the column titled *Set Size* holds the **tree size** (node count) of each run. In Experiment 2, *Iteration* is the **training share** (30%–70%). Both plots label their y-axis *accuracy*, but `exp2.png` shows the **tree size**.

## 🛠️ Tech Stack

| Area | Technologies |
|---|---|
| **Language** | Python 3.8 – 3.11 (pandas 1.x) |
| **Model** | scikit-learn `DecisionTreeClassifier` (default settings: Gini, grown until pure) |
| **Data** | pandas, NumPy, scikit-learn `train_test_split` |
| **Reporting** | Matplotlib (exp1.png, exp2.png), FPDF 1.7.2 (DecisionTreeReport.pdf) |

## 📁 Project Structure

```text
DT-Banknote-Authenticator
├── main.py                       # experiments, statistics, plots and PDF report
├── BankNote_Authentication.csv   # 1,372 banknotes, 4 features + class
├── exp1.png                      # mean accuracy vs training size (earlier run)
├── exp2.png                      # mean tree size vs training size (earlier run)
├── DecisionTreeReport.pdf        # report from an earlier run (regenerated by main.py)
└── LICENSE.md
```

## 🚀 Getting Started

**Prerequisites:** Python 3.8 – 3.11 (the last versions with pandas 1.x wheels).

```bash
git clone https://github.com/KhaledAshrafH/DT-Banknote-Authenticator.git
cd DT-Banknote-Authenticator
pip install scikit-learn numpy matplotlib "pandas<2" "fpdf==1.7.2"
python main.py
```

The script shows two plots (close each window to continue), then writes `exp1.png`, `exp2.png` and `DecisionTreeReport.pdf` next to `main.py`.

## 👥 Team

| Name | GitHub |
|---|---|
| Khaled Ashraf Hanafy | [@KhaledAshrafH](https://github.com/KhaledAshrafH) |
| Noura Ashraf Abdelnaby | [@NouraAshraff](https://github.com/NouraAshraff) |
| Samaa Khalifa Elsayed | [@SamaaKhalifa](https://github.com/SamaaKhalifa) |

## 🙏 Acknowledgments

The data is the [Banknote Authentication dataset](https://archive.ics.uci.edu/dataset/267/banknote+authentication) from the UCI Machine Learning Repository.

## 📄 License

Distributed under the **MIT License**. See [`LICENSE.md`](LICENSE.md) for details.

---

<div align="center">
  <sub>Built by <a href="https://github.com/KhaledAshrafH">Khaled Ashraf</a> &nbsp;·&nbsp; <a href="https://khaledashraf.vercel.app/en">Portfolio</a> &nbsp;·&nbsp; <a href="https://linkedin.com/in/5aleda4rf">LinkedIn</a></sub>
  <br />
  <sub>If you find this project useful, consider giving it a ⭐</sub>
</div>
