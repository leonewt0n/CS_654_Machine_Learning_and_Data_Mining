# CS 654: Machine Learning and Data Mining

This repository is the working archive for CS 654. It contains fifteen modules of lecture slides, assigned readings, datasets, and twenty-two browser-exported Jupyter labs. The labs are stored as HTML. The runnable form of every lab is the composite notebook at the root, [`cs654_coursework.ipynb`](cs654_coursework.ipynb).

The course moves from Python and tabular data, through similarity, clustering, and classical classifiers, into association rules, text, neural nets, dimensionality reduction, and a transformer sentiment model. Each module folder holds the slides for that week. Most folders also hold a reading handout (`.docx`) and one or more HTML labs. Datasets sit next to the lab that uses them.

Open an HTML file in a browser to read a lab with its original outputs. Open the composite notebook to run the same code from this repository.

## Repository layout

```text
CS_654_Machine_Learning_and_Data_Mining/
├── README.md
├── pyproject.toml                  # uv project and notebook dependencies
├── uv.lock                         # locked versions for uv sync
├── cs654_coursework.ipynb          # every HTML lab, in module order
└── Module_1/ … Module_15/          # slides, readings, data, HTML labs
```

Exported notebooks use long generated filenames. The table below uses the course title embedded in each filename. Paths in the labs were written for a Windows folder `C:\cs654` (the transformer lab uses `C:\cs421`). The composite notebook points those reads at the files in this repository.

## How to run the composite notebook

The notebook environment is a [uv](https://docs.astral.sh/uv/) project. `pyproject.toml` lists the libraries the labs import, and `uv.lock` pins the versions `uv sync` installs. Python 3.11 or newer is required. uv downloads a compatible interpreter if one is not already on the machine.

From this directory:

```bash
cd CS_654_Machine_Learning_and_Data_Mining
uv sync
uv run jupyter notebook cs654_coursework.ipynb
```

`uv sync` creates `.venv` in the project and installs pandas, NumPy, Matplotlib, scikit-learn, SciPy, NLTK, Jupyter, ipykernel, PyTorch, and Transformers. `uv run` starts Jupyter with that environment, so the notebook kernel matches the lockfile. Launch JupyterLab the same way:

```bash
uv run jupyter lab cs654_coursework.ipynb
```

Start Jupyter from the repository root. The first code cell looks for `Module_1` through `Module_15` relative to the working directory.

The same packages can be installed without uv:

```bash
python -m pip install pandas numpy matplotlib scikit-learn scipy nltk torch transformers jupyter ipykernel
```

The first code cell writes three small inputs that were not shipped with the HTML (a sample integer file, two market-basket files recovered from the lab outputs, and the buys-computer table) and downloads the NLTK tokenizers and word lists the text labs call. Later cells follow the labs in order.

Two sections are heavier than the rest:

- **Module 10** reads the KDD Cup 1999 10% file (about 75 MB, 494,020 rows).
- **Module 13** builds a binary word vector for 200 reviews against the full vocabulary of those reviews. The lab’s nested loops are unchanged, so that cell takes longer than the others.
- **Module 14 (PyTorch)** trains a small network for 1,000 epochs on Iris. On a laptop this is seconds, and it needs `torch`.
- **Module 15 (transformer)** downloads `distilbert-base-uncased-finetuned-sst-2-english` on first use and needs `transformers` plus network access.

`torch` and `transformers` are required only for the last two neural-network labs. Everything through Module 13 runs with pandas, NumPy, Matplotlib, scikit-learn, SciPy, and NLTK. After changing `pyproject.toml`, run `uv lock` and then `uv sync` again.

## Course map

| Module | Subject | HTML labs | What the code does |
| --- | --- | --- | --- |
| 1 | Python, data structures, pandas | Python review; lists, dicts, sets, tuples, NumPy, pandas | Types, control flow, files, `deepcopy`, DataFrame indexing |
| 2 | Data exploration | Course lists and video-game sales | One-hot course matrix, nulls, duplicates, `value_counts`, `groupby` |
| 3 | Similarity | Numeric distance | Min–max scaling, absolute-distance matrix, similarity = 1 − distance |
| 4 | Clustering | k-means from scratch | Manhattan distance, assignment, centroid update, SSE, four iterations |
| 5 | Clustering | Agglomerative clustering | `AgglomerativeClustering` with single linkage, dendrogram |
| 6 | Classification | Confusion matrix | TP, TN, FP, FN, accuracy, error, precision, recall, F1 |
| 7 | Classification | k-nearest neighbors | Euclidean distance, selection sort, majority vote for k = 1, 3, 5 |
| 8 | Classification | Decision trees | Buys-computer tree; entropy tree drawn on Iris |
| 9 | Classification | Naive Bayes | `CategoricalNB` on the same buys-computer table |
| 10 | Outliers and intrusion data | KDD Cup 1999 | Class counts and a 2,000-row normal-vs-Neptune feature table |
| 11 | Association rules | Two basket examples | Frequent 1- and 2-itemsets, support counts, confidence |
| 12 | Text mining | Tokenization; review vectors | Sentences, tokens, stop words, stemming, lemmatization, one-hot vectors |
| 13 | Sentiment | Decision tree on reviews | Clean 200 reviews, one-hot matrix, holdout accuracy, cross-validation |
| 14 | Neural networks | XOR; Iris MLP; Iris in PyTorch | MLP vs logistic regression, sklearn MLP, a hand-specified torch network |
| 15 | Representation and transformers | PCA / t-SNE; movie-review transformer | 4-D Iris to 2-D plots; DistilBERT sentiment on ten reviews |

Lecture decks and readings live beside the labs. They are listed under [Slides and readings](#slides-and-readings).

---

## Module 1 — Python, data structures, and pandas

Slides: `cs654_module_1_python_review.pdf`, `cs654_module_1_jupyter_pandas_review.pdf`.

### Python review

`Module_1/cs654_module_1_python_review.html` is a language warm-up. It covers:

- `print`, assignment, and `type` for `int`, `float`, `str`, and `bool`
- `len` on strings
- `==` and `!=`, then `if` / `elif` / `else` on booleans, strings, and numbers
- Arithmetic, including `round` and the remainder operator
- Lists: indexing from zero, `for` over indices and over values, `sort` and `sort(reverse=True)`, nested lists
- A `my_sum` function
- Dictionaries as key–value maps
- `input` for a menu of choices `"1"`, `"2"`, or `"3"`
- Reading a text file of integers, `strip`, `int`, sorting, and writing the sorted values back out
- Aliasing versus `copy.deepcopy`: after `m = l`, sorting `l` also changes `m`; a deep copy stays in the original order

The composite notebook uses a fixed menu choice (`"2"`) so the cell finishes without waiting at `input`. The integer file is written at runtime to a temporary path because `sample_input.txt` is not in the repository. The values are `14, 3, 27, 8, 3, 19`.

### Lists, sets, tuples, NumPy, and pandas

`Module_1/cs654_module_1_data_structures_pandas.html` continues from lists and dictionaries, then adds:

- `list.append` and `list.pop`
- Sets: union, intersection, and asymmetric difference
- Tuples, which cannot be item-assigned (`tu[1] = 10` raises `TypeError`)
- `numpy.array` built from a list. An array has one dtype. `np.insert` of an integer returns a new array and leaves the original unchanged. `np.insert` of the string `"test"` into that integer array raises `ValueError`; the lab marks this call as failed
- `pandas.read_csv` on `Module_1/tshirts_header.csv` (columns `Height`, `Weight`, `Color`, `Size`)
- Row labels `John`, `Mary`, `Tom` assigned after load
- `DataFrame.loc` (label) and `DataFrame.iloc` (position), each returning a `Series` for a row
- Column access, `Series.to_list` and `Series.to_dict`, and single-cell access
- A second load of `Module_1/tshirts_no_header.csv` with `header=None`

The headerless frame is stored in `df1`. The lab then evaluates `df[0]` on the headered frame, which has no column `0`. The notebook runs that lookup, reports the `KeyError`, and then shows `df1[0]`, the first column of the headerless file.

The three shirt rows are:

| Height | Weight | Color | Size |
| ---: | ---: | --- | --- |
| 6.1 | 225 | yellow | large |
| 5.5 | 150 | red | medium |
| 5.2 | 175 | white | small |

`Module_3` contains the same headered shirt file. The numeric-distance lab does not load it.

---

## Module 2 — Data exploration

Slides: `cs654_module_2_data_exploration_1.pdf`, `cs654_module_2_data_exploration_2.pdf`, `cs654_module_2_data_benchmarks.pdf`.

Lab: `Module_2/E9tiBH01SKmF__j-Ppr_GQ_812c46405d4e41669bd034974ba199f1_cs654_module_2_data_exploration.html`.

The lab does three preparation tasks.

**Shirt table.** Reload the headered CSV. Take the `Height` column as a list. Convert the frame with `DataFrame.to_dict()` (column-oriented), `to_dict("records")` (one dict per row), and `to_dict("list")`.

**Course lists.** `Module_2/_e413b279c9d245dc9fc3a4c1dde3001b_courses.txt` has three lines, one student’s courses per line:

```text
CS120, CS121, CS495, CS230
CS230, CS418, CS455
CS455, CS421, CS103
```

The lab strips each line, splits on commas, and builds the set of course titles (eight titles). It then builds a student-by-course table of 1 and 0 and stores it in a DataFrame indexed `John`, `Mary`, and `Tom`. Those names are assigned in code; they are not in the file. This is the same presence encoding used later for text.

**Video-game sales.** `Module_2/_a1198759ce6147949c359201df94fb24_game_sales.csv` has 100 data rows and columns `Platform`, `Global_Sales`, `EU_Sales`, and `Release_Date`. The lab checks length against `dropna()` and `drop_duplicates()`, then uses `unique`, `value_counts`, `sort_index`, and `sort_values` on `Platform`, and `groupby("Platform")`.

`DataFrame.describe()` is called on `df`, which at that point is still the three-row shirt table, because the games frame was stored in `df_games`. The notebook keeps that call.

### Other files in this folder

These files support the benchmarks lecture. No HTML lab loads them.

| File | Contents |
| --- | --- |
| `4Sm4EKH-QzuC_pqnfAQb0g_18c0abd2d5074c9ba4fab7e1c27605f1_iris.csv` | 150 Iris flowers. Columns `sepalLength`, `sepalWidth`, `petalLength`, `petalWidth`, `species`. Module 14 loads this CSV. |
| `KI_oxyBEQlSi2Mt5GoLy2Q_4ecde97346bf4f9381399a01df8543f1_breast_cancer.csv` | 286 rows, no header. The UCI Breast Cancer fields in order: recurrence class, age, menopause, tumor size, involved nodes, node caps, degree of malignancy, breast, quadrant, irradiation. |
| `rsVLQZwiTnaAvcBABZdSpA_b86ed7290a8a435ba71ca2477b2573f1_digits_20.xlsx` | 20 digit images. Column `label` plus `pixel0` … `pixel783` (a 28×28 grid). Sheet range `A1:ADE21`. |

---

## Module 3 — Numeric distance and similarity

Slides: `cs654_module_3_data_similarity.pdf`, `cs654_module_3_distance_non_numerical.pdf`.

Lab: `Module_3/_f2e3fdfb3111465c81bec5637b20b5f1_cs654_module_3_numeric.html`.

Ten integers stand in for one numeric attribute:

```text
29, 27, 15, 27, 24, 17, 35, 18, 11, 24
```

A deep copy is sorted so the original order is kept. Min–max scaling maps each value into [0, 1]:

```text
x' = (x − min) / (max − min)
```

Here `min = 11` and `max = 35`. The lab then fills a 10×10 distance matrix with the absolute difference, rounded to two decimals, and prints the upper triangle including the diagonal (the matrix is symmetric). Similarity is defined by:

```text
similarity(i, j) = 1 − distance(i, j)
```

The non-numeric distance slide deck has no HTML lab. Categorical comparisons show up later as exact set membership (courses, baskets, and word presence).

---

## Module 4 — k-means

Slides: `cs654_module_4_data_clustering.pdf`, `cs654_module_4_k_means.pdf`, `cs654_module_4_scikit_learn.pdf`.

Lab: `Module_4/_8956ea4cb14e4930b0aa1715946aa1f1_cs654_module_4_k_means.html`.

Twenty points in the plane are clustered with k = 2. The implementation is written out, without `sklearn.cluster.KMeans`.

- Distance is Manhattan: `|x1 − x2| + |y1 − y2|`, returned as an `int`.
- Initial centroids are fixed for the demo: `points[13]` = `(30, 92)` and `points[18]` = `(15, 80)`. The comment mentions `random.randint` as the usual way to choose them.
- Each point joins the nearer centroid. Ties go to cluster 2 because the test is strict `<`.
- A new centroid is the coordinate-wise mean, truncated with `int(...)`.
- SSE for a cluster is the sum of squared Manhattan distances to its centroid.
- The lab repeats assign-and-update by hand. On the fourth check both centroids are unchanged, and the lab stops. SSE is smaller than it was after the first assignment.

Scatter plots mark cluster 1 in green, cluster 2 in red, and the final centroids as blue triangles. The composite notebook calls `figure()` and `show()` around each plot so the iterations stay separate when they share a cell.

---

## Module 5 — Agglomerative clustering

Slides: `cs654_module_5_hierarchical_clustering_1.pdf`, `_2.pdf`, `_3.pdf`. Reading handout is in the module folder.

Lab: `Module_5/_2c3722da25da4787b48b4ff7a52d98f1_cs654_module_5_agglo.html`.

The same twenty points are passed to `sklearn.cluster.AgglomerativeClustering` with `n_clusters=2` and `linkage="single"` (nearest pair between clusters). Cluster ids come from `labels_`. A scatter plot colors points by those ids.

A matching dendrogram is built with `scipy.cluster.hierarchy.linkage(points, method="single")` and `dendrogram`. The closing comment asks for other point sets, values of k, and linkage methods. The notebook runs the lab’s single-linkage case.

---

## Module 6 — Confusion matrix and scores

Slides: `cs654_module_6_data_classification_I.pdf`, `_II.pdf`, `_III.pdf`.

Lab: `Module_6/_2e3c6bcfbd3f4049a6e7b29f06de9bf1_cs654_module_6_confusion.html`.

Twenty true labels and twenty predicted labels use `A` as the positive class and `B` as the negative class. The lab counts:

| Outcome | Rule |
| --- | --- |
| True positive | both `A` |
| True negative | both `B` |
| False negative | true `A`, predicted `B` |
| False positive | true `B`, predicted `A` |

From those four counts:

```text
accuracy  = (TP + TN) / (TP + TN + FP + FN)
error     = 1 − accuracy
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 · precision · recall / (precision + recall)
```

The true list is ten `A`s followed by ten `B`s. The predicted list is in the notebook. The lab also counts how often each symbol appears in each list before it builds the matrix.

---

## Module 7 — k-nearest neighbors

Slides: `cs654_module_7_knn.pdf`, `cs654_module_7_knn_implementation.pdf`.

Lab: `Module_7/_04c838795b024c0583f5d00b6eba5af1_cs654_module_7_knn.html`.

Training points and labels, with `1` for `+` and `0` for `−`:

| Point | Coordinates | Label |
| --- | --- | --- |
| 0 | (6, 9) | 1 |
| 1 | (4, 6) | 1 |
| 2 | (8, 7) | 0 |
| 3 | (4, 4) | 0 |
| 4 | (6, 2) | 0 |

The query is `(6, 6)`. Three functions match the three steps in the slides:

1. Euclidean distance from the query to every training point.
2. Selection sort of those distances, swapping the index array in parallel. The comment notes that a full sort is more than k-NN needs; it is there so the same ranking can be cut at several k.
3. Majority vote among the first k labels. A tie returns `1` because the test is `vote_for_0 > vote_for_1`.

The lab recomputes distances before each k, because step 2 sorts the distance list in place. The stated results are k = 1 → `1`, k = 3 → `0`, k = 5 → `0`.

---

## Module 8 — Decision trees

Slides: `cs654_module_8_decision_tree_i.pdf`, `_ii.pdf`, `_iii.pdf`.

### Buys a computer

`Module_8/_5de4e97304a349589d2abe971930f4f1_cs654_module_8_buy_computer.html` trains `sklearn.tree.DecisionTreeClassifier` (default Gini criterion) on the fourteen-row “buys a computer” table used in the slides. The HTML reads `C:\cs654\cs654_computers.csv`, which is not in the repository. The notebook writes that table before the lab runs. Encodings follow the lab comments:

| Attribute | Code |
| --- | --- |
| Age | `<=30` → 1, `31..40` → 2, `>40` → 3 |
| Income | low → 1, medium → 2, high → 3 |
| Student | yes → 1, no → 2 |
| Credit | fair → 1, excellent → 2 |
| Buys computer | yes → 1, no → 0 |

Rows, in the usual textbook order:

| age | income | student | credit | buy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 2 | 1 | 0 |
| 1 | 3 | 2 | 2 | 0 |
| 2 | 3 | 2 | 1 | 1 |
| 3 | 2 | 2 | 1 | 1 |
| 3 | 1 | 1 | 1 | 1 |
| 3 | 1 | 1 | 2 | 0 |
| 2 | 1 | 1 | 2 | 1 |
| 1 | 2 | 2 | 1 | 0 |
| 1 | 1 | 1 | 1 | 1 |
| 3 | 2 | 1 | 1 | 1 |
| 1 | 2 | 1 | 2 | 1 |
| 2 | 2 | 2 | 2 | 1 |
| 2 | 3 | 1 | 1 | 1 |
| 3 | 2 | 2 | 2 | 0 |

This lab’s feature list is `age`, `income`, `students`, `credit`. The column is named `students` in that HTML file. The new customer is `(1, 2, 1, 1)`: age ≤ 30, medium income, student, fair credit. The lab predicts that customer and also predicts the training rows, which can be compared with the `buy` column.

### Drawing a tree on Iris

`Module_8/_3a639c8d78b748088f78b5c66058a7f1_cs654_module_8_decision_tree_drawing.html` fits a tree on the whole Iris set from `sklearn.datasets.load_iris`, with `criterion="entropy"` and `random_state=42`. `sklearn.tree.plot_tree` labels the four measurements and the classes setosa, versicolor, and virginica, with `filled=True`.

---

## Module 9 — Categorical naive Bayes

Slides: `cs654_module_9_bayes.pdf`, `cs654_module_9_bayes_scikit.pdf`, `cs654_module_9_logistic_regression.pdf`.

Lab: `Module_9/_c9442d5a35e5416cac75c8c6d1bd3ef1_cs654_module_9_bayes.html`.

The same buys-computer table and the same new customer are classified with `sklearn.naive_bayes.CategoricalNB(force_alpha=True)`. Features are integer category codes, which is what `CategoricalNB` expects. This lab’s column list is `age`, `income`, `student`, `credit`. The written CSV therefore contains both `student` and `students`, with the same codes, so each lab’s column list works without edits.

`force_alpha=True` keeps a positive smoothing term even if a category count is zero. The lab fits on all fourteen rows and calls `predict` on the new customer.

Logistic regression is covered in the module slides. The code that fits `LogisticRegression` is in the Module 14 XOR lab, where a linear model is compared with a multilayer perceptron.

---

## Module 10 — KDD Cup 1999

Slides: `cs654_module_10_outlier_detection.pdf`, `cs654_module_10_kdd_99.pdf`.

Lab: `Module_10/_46438413834a4b5280f4307d607174f1_cs654_module_10_kdd.html`.

Data:

- `Module_10/_918a4fe81686446c98545ad6e69664f1_kddcup.data_10_percent.txt` — the KDD Cup 1999 10% subset, 494,020 comma-separated rows, no header, 41 attributes plus a class label. Class names in the file end with a period (`normal.`, `neptune.`, and the other attack names).
- `Module_10/_7a8688da3c074b09ac5912d61e4709f1_kddcup_names.txt` — the attack-name line, then one attribute per line (`duration`, `protocol_type`, `service`, `flag`, `src_bytes`, and so on through `dst_host_srv_rerror_rate`).

The lab loads the full file and reports:

- row count
- distinct labels in column 41, `describe` on that column, and `value_counts`
- `describe` on the numeric attributes
- the rows whose label is `normal.` and the rows whose label is `neptune.`

It then keeps the first 1,000 normal rows and the first 1,000 Neptune rows, restricted to columns 4 through 40 (`iloc[:, 4:41]`). That slice starts at `src_bytes` and drops `duration`, `protocol_type`, `service`, and `flag`. The two blocks are concatenated with Neptune first and normal second. The comment says the frame is for a later two-class classifier. This HTML file stops at the feature matrix and the label list; it does not call `fit`.

The label list is built as 1,000 zeros followed by 1,000 ones. The comment says 0 means normal and 1 means intrusion. The feature frame is Neptune-then-normal, so those label values do not line up with the row order. The notebook builds the lists exactly as the lab does and prints the two orders side by side.

The HTML displays the full normal and Neptune frames. The notebook computes those frames and prints the row count plus `head()`, so the output stays readable.

---

## Module 11 — Association rules

Slides: `cs654_module_11_association.pdf`.

Labs:

- `Module_11/_643a8196c99e42d0bc94251e437a06f1_cs654_module_11_association_rule_1.html`
- `Module_11/_bf7a7bf1df9d468fb5c1cb9593ecabf1_cs654_module_11_association_rule_2.html`

Both labs implement the same small Apriori-style procedure for itemsets of size one and two. They do not call an external frequent-itemset library. The basket files are not in the repository. The baskets below are the lists the HTML outputs print, and the notebook writes them before each lab.

**Example 1.** Minimum support count = 2 (2/4 = 0.5).

| Basket |
| --- |
| A, B, C |
| A, C |
| A, D |
| B, E, F |

**Example 2.** Same threshold.

| Basket |
| --- |
| A, C, D |
| B, C, E |
| A, B, C, E |
| B, E |

Steps, in the order the labs define them:

1. `generate_unique_items` — sorted distinct items.
2. `generate_C1` / `generate_L1` — item counts, then the items whose count is at least `min_support`.
3. `generate_C2_pairs` — every unordered pair of frequent items.
4. `included` — true when every member of a pair occurs in a basket.
5. `generate_C2` / `generate_L2` — pair counts, then the pairs that meet the threshold.
6. `generate_L2_rules` — both directions of each frequent pair. For a rule `X => Y` it prints the support count of `{X, Y}`, the support count of `{X}`, and the confidence `count(XY) / count(X)`.

Example 2 redefines every function. In that file `included` is defined after `generate_C2` and before `generate_C2` is called. The notebook keeps that order.

---

## Module 12 — Text processing and feature vectors

Slides: `cs654_module_12_text_mining.pdf`, `cs654_module_12_text_data.pdf`, `cs654_module_12_text_encoding.pdf`.

### Tokenization, stops, stems, lemmas

`Module_12/_f01e93b7f6b84712a5e7570930d917f1_cs654_module_12_text_processing.html` uses NLTK on short strings:

- `sent_tokenize` and `word_tokenize`
- `string.punctuation`, and `str.translate` to delete those characters
- `str.split` and `str.join`
- `stopwords.words("english")`. The HTML comment says this list has 179 words. `len` prints the size shipped with the installed NLTK (198 in a current release)
- `PorterStemmer` on `kick`, `kicks`, `kicked`, `kicking`
- `WordNetLemmatizer` on the same list (without a part-of-speech argument, so the lemmatizer treats each token as a noun)
- Case methods: `lower`, `upper`, `capitalize`, `title`
- Character tests: `isalpha`, `isdigit`, `isalnum`

### One-hot vectors for two reviews

`Module_12/_e0c30d26486a476db8a1dc88a81103f1_cs654_module_12_feature_vectors.html` cleans two blender reviews: strip punctuation, lowercase, drop English stop words, and also drop the token `br` (review text in the later CSV contains `<br />`).

The vocabulary is the set of remaining words. Each review becomes a vector of 1 and 0, one coordinate per vocabulary word, in the same word order for both reviews. The lab also prints coordinates where the two vectors are equal. That includes shared zeros (a word missing from both) as well as shared ones. A closing comment notes that a count, rather than 0/1, is the next step when a word repeats.

---

## Module 13 — Sentiment classification with a decision tree

Slides: `cs654_module_13_sentiment_classification_1.pdf`, `cs654_module_13_sentiment_classification_2.pdf`. Also in the folder: `Opinion Mining and Sentiment Analysis.pdf`.

Lab: `Module_13/_b3ea45df8ebd41bdbae18f38dd3a2ff1_cs654_module_13_text_classification_dt.html`.

Data: `Module_13/_db0d3ff21ad94262a2ee7ab24392cdf1_movie_reviews.csv` — 5,000 rows, columns `text` and `label`. Label `0` marks the negative reviews in the file (the first rows are negative). Review text includes HTML breaks (`<br />`).

Pipeline in the lab:

1. Sort by `label` descending, so label `1` is at the top.
2. Keep 100 positive reviews (`head(100)`) and 100 negative reviews (`tail(100)`). Commented lines show where 200 and 200 would be substituted.
3. Clean with the same punctuation / lowercase / stop-word function as Module 12. This copy does not add `br` to the stop list.
4. Build one vocabulary from both classes and encode each review as a 0/1 vector. Membership is presence, so repeated words still contribute a single 1.
5. Stack positive vectors, then negative vectors, into `X`.
6. Fit `DecisionTreeClassifier(random_state=42)`.
7. Predict the first 10 and the last 10 rows of `X` (those rows were also in training).
8. `train_test_split` with `test_size=0.5` and `random_state=42`. Report accuracy on the training half and the test half.
9. `cross_val_score` with `cv=2`, then again with `cv=5`.

The exported HTML uses a name, `positive_negative_labels`, that no cell defines. The matrix is positive vectors followed by negative vectors, and the sort put label `1` in the positive block. The notebook defines:

```python
positive_negative_labels = [1] * len(positive_vectors) + [0] * len(negative_vectors)
```

before the lab prints `len(positive_negative_labels)` and builds `y`.

---

## Module 14 — Neural networks

Slides: `cs654_module_14_neural_networks.pdf`, `cs654_module_14_deep_learning.pdf`.

### XOR with an MLP, and a linear model

`Module_14/_d2b3d489291d44c7a4843018dbe8c2f1_cs654_module_14_xor.html`.

| x1 | x2 | y |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

`MLPClassifier(activation="relu", max_iter=10000, hidden_layer_sizes=(4, 2), random_state=1)` is fit on these four points and then asked to predict them. `LogisticRegression(random_state=0)` is fit on the same points. XOR is not linearly separable, so the linear model is the comparison case in the lab.

### Iris with scikit-learn’s MLP

`Module_14/_5ab9d14ed13b4ccd968506da8ad58ef1_cs654_module_14_mlp_iris.html` reads the Module 2 Iris CSV, maps `Iris-setosa`, `Iris-versicolor`, and `Iris-virginica` to `0`, `1`, and `2`, and holds out 20% of the rows. `train_test_split` is called without `random_state`, so a new run can draw a different test set. The classifier is `MLPClassifier(max_iter=10000, random_state=42)`. The lab prints accuracy on the held-out rows.

### Iris with PyTorch

`Module_14/_bcb7628d125f40a090fc1626e11ab7b7_cs654_module_14_pytorch_iris.html` uses the same CSV and the same species codes. The split is 80/20 with `random_state=42`. Arrays become `FloatTensor` features and `LongTensor` labels.

The lab sets `batch_size = 60`, `num_epochs = 1000`, `learning_rate = 0.01`, and `size_hidden = 128`, and it computes `batch_no`. The training loop does not slice batches. Each epoch runs the full training tensor.

`MyNeuralNetwork` is `Linear(4, 128)` → dropout `p=0.1` → ReLU → `Linear(128, 3)` → `softmax` over classes. The optimizer is Adam. The loss is `CrossEntropyLoss`. That loss expects raw logits; `forward` already applies softmax. The notebook keeps the lab’s `forward` and loss.

After training, predicted labels are `argmax` of the network output, and accuracy is the fraction of exact matches on the training tensor and on the test tensor.

---

## Module 15 — Dimensionality reduction and a transformer

Slides: `cs654_module_15_dimensionality.pdf`, `cs654_module_15_llm.pdf`. Also in the folder: `Attention Paper.pdf`.

### PCA and t-SNE

`Module_15/_e06e97232dd247d1b2ffab5f11066ef1_cs654_module_15_dimensionality.html` loads Iris from scikit-learn (four measurements). It projects to two components with `PCA(n_components=2)` and scatters the scores, colored by species id. It then embeds the same matrix with `TSNE(learning_rate=200)` and scatters that embedding the same way. Both plots use the species id as the color, so the question on the slide is whether the three species separate in the plane.

### Transformer sentiment

`Module_15/_59f283ab38a3478899433d3447abbce2_cs654_module_15_transformer_movie_reviews.html` reads the same 5,000-review CSV (the HTML path is `C:\cs421\movie_reviews.csv`). It builds a Hugging Face pipeline:

```python
pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
```

The lab takes the first ten reviews, tokenizes each into sentences, and keeps at most the first ten sentences so the input stays within a comfortable length for the model. It scores the shortened first review, then all ten shortened reviews. The pipeline returns `POSITIVE` or `NEGATIVE` with a score. The lab’s last step redisplays `df.head(10)` so those predictions can be checked against `label`. In this CSV, `1` is the positive class and `0` is the negative class. The notebook prints that comparison explicitly after the lab’s calls.

The first run downloads the DistilBERT weights.

---

## Slides and readings

Filenames are listed as they appear on disk. A `.docx` file is the module reading handout.

| Module | Materials |
| --- | --- |
| 1 | `cs654_module_1_python_review.pdf`, `cs654_module_1_jupyter_pandas_review.pdf` |
| 2 | `cs654_module_2_data_exploration_1.pdf`, `cs654_module_2_data_exploration_2.pdf`, `cs654_module_2_data_benchmarks.pdf` |
| 3 | `cs654_module_3_data_similarity.pdf`, `cs654_module_3_distance_non_numerical.pdf` |
| 4 | `cs654_module_4_data_clustering.pdf`, `cs654_module_4_k_means.pdf`, `cs654_module_4_scikit_learn.pdf` |
| 5 | `cs654_module_5_hierarchical_clustering_1.pdf`, `_2.pdf`, `_3.pdf`, plus a reading `.docx` |
| 6 | `cs654_module_6_data_classification_I.pdf`, `_II.pdf`, `_III.pdf`, plus a reading `.docx` |
| 7 | `cs654_module_7_knn.pdf`, `cs654_module_7_knn_implementation.pdf`, plus a reading `.docx` |
| 8 | `cs654_module_8_decision_tree_i.pdf`, `_ii.pdf`, `_iii.pdf` |
| 9 | `cs654_module_9_bayes.pdf`, `cs654_module_9_bayes_scikit.pdf`, `cs654_module_9_logistic_regression.pdf`, plus a reading `.docx` |
| 10 | `cs654_module_10_outlier_detection.pdf`, `cs654_module_10_kdd_99.pdf`, plus a reading `.docx` |
| 11 | `cs654_module_11_association.pdf`, plus a reading `.docx` |
| 12 | `cs654_module_12_text_mining.pdf`, `cs654_module_12_text_data.pdf`, `cs654_module_12_text_encoding.pdf`, plus a reading `.docx` |
| 13 | `cs654_module_13_sentiment_classification_1.pdf`, `_2.pdf`, `Opinion Mining and Sentiment Analysis.pdf`, plus a reading `.docx` |
| 14 | `cs654_module_14_neural_networks.pdf`, `cs654_module_14_deep_learning.pdf`, plus a reading `.docx` |
| 15 | `cs654_module_15_dimensionality.pdf`, `cs654_module_15_llm.pdf`, `Attention Paper.pdf`, plus a reading `.docx` |

Modules 5 through 7 and 9 through 15 each contain one reading `.docx` whose filename begins with an id and `cs654_module_N_reading`.

---

## Data catalog

| Path | Used by | Shape |
| --- | --- | --- |
| `Module_1/tshirts_header.csv` | Modules 1 and 2 | 3 rows, header `Height,Weight,Color,Size` |
| `Module_1/tshirts_no_header.csv` | Module 1 | the same 3 rows, no header |
| `Module_3/_a7fde00ad67f47a1856c0b09107a42f1_tshirts_header.csv` | not loaded by a lab | same shirt table |
| `Module_2/_e413b279c9d245dc9fc3a4c1dde3001b_courses.txt` | Module 2 | 3 lines of course titles |
| `Module_2/_a1198759ce6147949c359201df94fb24_game_sales.csv` | Module 2 | 100 rows: `Platform`, `Global_Sales`, `EU_Sales`, `Release_Date` |
| `Module_2/4Sm4EKH-QzuC_pqnfAQb0g_18c0abd2d5074c9ba4fab7e1c27605f1_iris.csv` | Module 14 | 150 rows, four measurements and `species` |
| `Module_2/KI_oxyBEQlSi2Mt5GoLy2Q_4ecde97346bf4f9381399a01df8543f1_breast_cancer.csv` | slides only | 286 rows, 10 fields, no header |
| `Module_2/rsVLQZwiTnaAvcBABZdSpA_b86ed7290a8a435ba71ca2477b2573f1_digits_20.xlsx` | slides only | 20 images, label + 784 pixels |
| `Module_10/_918a4fe81686446c98545ad6e69664f1_kddcup.data_10_percent.txt` | Module 10 | 494,020 rows, 42 fields |
| `Module_10/_7a8688da3c074b09ac5912d61e4709f1_kddcup_names.txt` | reference for Module 10 | class names and attribute names |
| `Module_13/_db0d3ff21ad94262a2ee7ab24392cdf1_movie_reviews.csv` | Modules 13 and 15 | 5,000 reviews, `text` and `label` |

Created when the notebook runs, from the lab text and the HTML outputs:

| Temporary file | Source |
| --- | --- |
| `sample_input.txt` | stand-in for the Module 1 file read; integers `14, 3, 27, 8, 3, 19` |
| `association_example1_data.txt` | baskets printed by the first association lab |
| `association_example2_data.txt` | baskets printed by the second association lab |
| `cs654_computers.csv` | buys-computer rows, with both `student` and `students` |

---

## Notes carried from the HTML labs

These are properties of the exported notebooks. The composite notebook keeps the behavior and prints a short explanation where a cell would otherwise stop the run.

- **Paths.** Labs open `C:\cs654\...`. The transformer lab opens `C:\cs421\movie_reviews.csv`. Both refer to files that are in this repository under `Module_1`, `Module_2`, `Module_10`, and `Module_13`.
- **Tuple assignment, `np.insert` of a string, and `df[0]`.** Module 1 shows that a tuple item cannot be replaced, that an integer array rejects the string `"test"`, and that column `0` is not a name on the headered shirt frame. Each call raises, and the notebook reports the exception and continues.
- **`input`.** The Python review waits for a typed choice. The notebook sets `option = "2"`.
- **Stop-word list length.** The Module 13 comment says NLTK’s English stop list has 179 words. `len(english_stops)` prints the length of the list in the installed NLTK.
- **`sort_values(..., inplace=True)`.** Module 13 sorts the review frame in place, which is what the HTML does. Current pandas warns that `inplace` on `sort_values` is deprecated. The sort still runs.
- **Shirt `describe`.** In Module 2, `df.describe()` describes the shirt frame, because the games frame is `df_games`.
- **k-means SSE.** SSE squares the Manhattan distance used for assignment.
- **Decision-tree column name.** Module 8 selects `students`. Module 9 selects `student`.
- **KDD label order.** The feature frame is 1,000 Neptune rows followed by 1,000 normal rows. The label list is 1,000 zeros followed by 1,000 ones, while the comment defines 0 as normal and 1 as intrusion.
- **Association rules stop at pairs.** The labs do not build 3-itemsets.
- **Equal vector coordinates.** The two-review lab prints every index where the two one-hot vectors match, including positions that are 0 in both.
- **`positive_negative_labels`.** Module 13 uses the name and does not define it. The notebook defines it to match the positive-then-negative matrix.
- **MLP Iris split.** `train_test_split` has no `random_state` in that lab, so accuracy can change between runs. The classifier itself uses `random_state=42`.
- **PyTorch training.** `batch_size` is computed and then unused. `forward` returns softmax probabilities and the loss is `CrossEntropyLoss`.
- **Outlier detection and logistic regression** are slide topics. The HTML for those weeks demonstrates KDD exploration and, for the linear model, the XOR comparison in Module 14.

## Suggested path through the material

1. Read the Module 1 slides and run the notebook through the pandas section.
2. For each later module, read the PDFs, then run that module’s section in `cs654_coursework.ipynb` and compare the output with the HTML export.
3. Treat Modules 3–5 as one unit: scale a feature, measure distance, then cluster.
4. Treat Modules 6–9 as the classification unit: define the counts, then see those counts come from k-NN, a tree, and naive Bayes on a table small enough to check by hand.
5. Use Module 11’s printed confidence fractions to check the rule printer before relying on it.
6. Run Module 12 before Module 13. The review cleaner and the one-hot encoding are introduced on two sentences, then applied to 200 reviews.
7. Run the XOR lab before the Iris networks. Four labeled points make the MLP-versus-linear comparison easy to read.
8. Run PCA and t-SNE before the transformer section. Both are ways of turning a high-dimensional object (a flower, a review) into something a later model or a plot can use.
