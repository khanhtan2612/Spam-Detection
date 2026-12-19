# Phát hiện SMS spam bằng SVD và PCA

Đồ án môn Toán cho Khoa học Máy tính. TF-IDF, SVD, PCA, LDA, Logistic Regression, các độ đo và bootstrap đều được tự cài bằng NumPy trong thư mục `src/`. Notebook gọi lại các hàm đó và giải thích từng bước theo thứ tự **công thức → code → kết quả → nhận xét**. scikit-learn chỉ xuất hiện ở mục 10 để đối chiếu, không nằm trong mô hình.

## 1. Bài toán

**Input:** một tin nhắn SMS tiếng Anh. **Output:** nhãn `ham` (tin thường) hoặc `spam` (tin rác), kèm xác suất P(spam).

Notebook so sánh bốn pipeline dùng chung một bộ phân loại:

```text
SMS → TF-IDF (1000 chiều) ─┬──────────────────→ Logistic Regression   (không giảm chiều)
                           ├─ SVD (k chiều) ──→ Logistic Regression
                           ├─ PCA (k chiều) ──→ Logistic Regression
                           └─ LDA (1 chiều) ──→ Logistic Regression
```

**Câu hỏi:** giảm từ 1000 chiều xuống k chiều bằng SVD hoặc PCA (không dùng nhãn) thì khả năng phát hiện spam thay đổi thế nào, nên chọn k bao nhiêu, và một cách giảm chiều có dùng nhãn (LDA) cho kết quả ra sao?

Mọi bước học trong đồ án đều đi theo cùng một mạch: **mô hình → loss → tối ưu → score**.

| Bước | Mô hình | Loss (càng nhỏ càng tốt) | Tối ưu | Score (đánh giá) |
|---|---|---|---|---|
| SVD / PCA | $X \approx X_k = Z V_k^T$ | sai số tái tạo $\Vert X - X_k \Vert_F^2$ | orthogonal iteration | tỷ lệ năng lượng / phương sai giữ lại |
| LDA | $z = w^T x$ (1 chiều) | phân tán trong lớp $w^T (S_W + \varepsilon I) w$ khi cố định $w^T(\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}) = 1$ | nghiệm đóng: giải một hệ tuyến tính | tỉ số Fisher $J(w)$ |
| Logistic Regression | $p = \sigma(Xw + b)$ | cross-entropy + L2 | gradient descent | accuracy, precision, recall, F1, **macro-F1** |

```python
from pathlib import Path
import os
import sys

PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src").is_dir())
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from collections import Counter
import json
import time

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from src import plots
from src.data import DEFAULT_DATA, download_data
from src.decomposition import LDA, PCA, TruncatedSVD, fisher_ratio, top_eigenvectors
from src.logistic import LogisticRegressionGD, gradient_check, sigmoid
from src.metrics import classification_scores, confusion_matrix
from src.pipeline import K_VALUES, SAVED_METHODS, load_pipeline, to_binary
from src.predict import predict_message
from src.tfidf import TfidfVectorizer, tokenize
from src.train import (DEMO_MESSAGES, choose_k, choose_shrinkage, paired_difference, prepare_data,
                       refit_and_test, run_lda_sweep, run_tfidf_variants, run_validation_sweep,
                       save_json, save_run_config)

OUTPUT_ROOT = Path("outputs")
RESULTS, FIGURES = OUTPUT_ROOT / "results", OUTPUT_ROOT / "figures"
for folder in (RESULTS, FIGURES, OUTPUT_ROOT / "models"):
    folder.mkdir(parents=True, exist_ok=True)


def show_table(frame, digits=4):
    def cell(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.{digits}f}"
        return str(x).replace("|", "\\|")
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * frame.shape[1]]
    lines += ["| " + " | ".join(cell(x) for x in row) + " |" for row in frame.itertuples(index=False)]
    display(Markdown("\n".join(lines)))


def show_figure(name):
    display(Image(filename=FIGURES / name))


print(f"NumPy {np.__version__}, pandas {pd.__version__}, "
      f"OpenBLAS dùng {os.environ.get('OPENBLAS_NUM_THREADS', 'mặc định')} luồng")
```

```text
NumPy 2.5.4, pandas 3.0.6, OpenBLAS dùng 8 luồng
```

## 2. Dữ liệu

Bộ [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) gồm 5.574 tin nhắn tiếng Anh có nhãn. Văn bản được chuyển về chữ thường, gộp khoảng trắng và bỏ các tin trùng nội dung. Bước loại trùng làm **trước** khi chia tập để một tin không xuất hiện ở hai tập.

`stratified_split(df, (0.7, 0.15, 0.15), seed=42)` xáo riêng từng lớp bằng `np.random.default_rng(42)` rồi cắt theo tỷ lệ. Với lớp $c$ có $n_c$ tin:

$$
n_c^{\mathrm{train}} = \mathrm{round}(0{,}7 n_c), \qquad n_c^{\mathrm{val}} = \mathrm{round}(0{,}15 n_c), \qquad n_c^{\mathrm{test}} = n_c - n_c^{\mathrm{train}} - n_c^{\mathrm{val}},
$$

nên ba tập có cùng tỷ lệ spam.

| Tập | Dùng để |
|---|---|
| Train (70%) | học vocabulary, idf, $V_k$, $\mu$, $S_W$, $w$, $b$ |
| Validation (15%) | chọn k của SVD/PCA, chọn $\varepsilon$ của LDA, so các biến thể TF-IDF |
| Test (15%) | đánh giá **một lần** ở cuối |

```python
download_data(DEFAULT_DATA)
splits = prepare_data(DEFAULT_DATA, RESULTS)
summary = json.loads((RESULTS / "data_summary.json").read_text(encoding="utf-8"))
print(f"Đọc {summary['raw_rows']} dòng, bỏ {summary['duplicates_removed']} tin trùng "
      f"→ còn {summary['clean_rows']} tin.")
show_table(pd.DataFrame([
    {"Tập": name, "Số tin": c["rows"], "Ham": c["ham"], "Spam": c["spam"],
     "Tỷ lệ spam": c["spam"] / c["rows"]}
    for name, c in summary["splits"].items()
]))
plots.plot_class_distribution(summary["class_counts"], FIGURES / "class_distribution.png")
show_figure("class_distribution.png")
```

```text
Đọc 5574 dòng, bỏ 415 tin trùng → còn 5159 tin.
```

| Tập | Số tin | Ham | Spam | Tỷ lệ spam |
|---|---|---|---|---|
| train | 3611 | 3162 | 449 | 0.1243 |
| validation | 774 | 678 | 96 | 0.1240 |
| test | 774 | 677 | 97 | 0.1253 |

![Kết quả cell 4, output 3](<outputs/figures/class_distribution.png>)

**Nhận xét.** Spam chỉ chiếm 12,4–12,5% ở cả ba tập (validation có 96 spam trên 774 tin, test có 97 spam trên 774 tin), nên một mô hình luôn đoán "ham" đã đạt accuracy khoảng 87,5% mà không bắt được tin spam nào. Vì vậy tham số được chọn bằng **macro-F1** và theo dõi thêm **recall của lớp spam**.

## 3. TF-IDF: biến văn bản thành ma trận

Mỗi tin nhắn trở thành một hàng của ma trận $X \in \mathbb{R}^{N \times D}$, mỗi cột ứng với một từ. Từ được tách bằng regex `\b\w\w+\b` (chuỗi chữ/số dài từ 2 ký tự), giữ các từ có trong ít nhất 2 tin train (`min_df=2`), rồi lấy 1000 từ xuất hiện nhiều nhất. Với từ $t$ xuất hiện $f$ lần trong một tin:

$$
\mathrm{tf} = 1 + \log f, \qquad
\mathrm{idf}(t) = \log\frac{1 + N}{1 + \mathrm{df}(t)} + 1, \qquad
x_t = \mathrm{tf} \cdot \mathrm{idf}(t).
$$

Trong đó $\mathrm{df}(t)$ là số tin train chứa $t$. Sau đó mỗi hàng được chia cho chuẩn L2 của nó. `fit` chỉ học vocabulary và idf trên train, còn validation/test chỉ đi qua `transform`.

```python
train_texts = splits["train"]["text"].tolist()
y_train = to_binary(splits["train"]["label"])
vectorizer = TfidfVectorizer(max_features=1000, min_df=2).fit(train_texts)
X_train = vectorizer.transform(train_texts)
N, D = X_train.shape
print(f"X_train: {N} tin × {D} từ; phần tử khác 0: {np.mean(X_train != 0):.2%}")

i = int(np.argmax(y_train))
words = vectorizer.feature_names()
nonzero = np.flatnonzero(X_train[i])
print("Tin nhắn:", train_texts[i])
show_table(pd.DataFrame({"Từ": [words[j] for j in nonzero], "TF-IDF": X_train[i, nonzero]}))
print(f"Chuẩn L2 của hàng này: {np.linalg.norm(X_train[i]):.4f}")
```

```text
X_train: 3611 tin × 1000 từ; phần tử khác 0: 1.04%
Tin nhắn: get 3 lions england tone, reply lionm 4 mono or lionp 4 poly. 4 more go 2 www.ringtones.co.uk, the original n best. tones 3gbp network operator rates apply
```

| Từ | TF-IDF |
|---|---|
| apply | 0.2768 |
| best | 0.2485 |
| co | 0.2566 |
| get | 0.1614 |
| go | 0.1758 |
| more | 0.2244 |
| network | 0.2768 |
| operator | 0.3011 |
| or | 0.1618 |
| poly | 0.2904 |
| rates | 0.3053 |
| reply | 0.2069 |
| the | 0.1172 |
| tone | 0.2629 |
| tones | 0.2845 |
| uk | 0.2417 |
| www | 0.2289 |

```text
Chuẩn L2 của hàng này: 1.0000
```

**Nhận xét.** Trung bình mỗi tin chỉ dùng khoảng 10 trong 1000 từ (1,04% phần tử khác 0), nên X rất thưa. Các từ ít gặp như *rates*, *operator* có trọng số cao hơn từ phổ biến như *the*; đó là tác dụng của idf.

### 3.1. Vì sao chọn công thức này

**Cách tính tần số tf.** Gọi $f$ là số lần từ xuất hiện trong tin, $n$ là số từ của tin và $f_{\max}$ là số lần xuất hiện của từ lặp nhiều nhất trong tin.

| Cách tính tf | Công thức | Ưu điểm | Nhược điểm với SMS ngắn |
|---|---|---|---|
| thô | $f$ | giữ đủ số lần lặp | một từ lặp nhiều lần chiếm gần hết độ dài của hàng sau khi chuẩn hóa |
| nhị phân | 1 nếu $f \gt 0$ | không bị từ lặp lấn át | bỏ hẳn thông tin lặp lại |
| chuẩn hóa theo độ dài | $f / n$ | so được tin dài và tin ngắn | khi đã chuẩn hóa L2, hệ số $1/n$ chung cho cả hàng bị triệt tiêu, nên cho đúng kết quả của tf thô |
| augmented | $0{,}5 + 0{,}5 f / f_{\max}$ | bị chặn trong $[0{,}5; 1]$ | mọi từ có mặt nhận ít nhất 0,5; tin ngắn thường có $f_{\max} = 1$ nên gần như nhị phân |
| **logarit (đang dùng)** | $1 + \log f$ | tăng chậm: $f = 1, 2, 4$ cho 1; 1,69; 2,39. Vẫn giữ thông tin lặp nhưng không để một từ lấn át | khi hầu hết $f = 1$ thì gần giống nhị phân |

**Cách tính độ hiếm idf.** $N$ là số tin train, $\mathrm{df}$ là số tin chứa từ.

| Cách tính idf | Công thức | Ưu điểm | Nhược điểm |
|---|---|---|---|
| không làm trơn | $\log(N/\mathrm{df})$ | đúng định nghĩa gốc | từ có trong mọi tin bị trọng số 0, tức bị bỏ hẳn |
| xác suất | $\log((N - \mathrm{df})/\mathrm{df})$ | suy ra từ mô hình xác suất của truy hồi thông tin | âm khi $\mathrm{df} \gt N/2$, không xác định khi $\mathrm{df} = N$ |
| không dùng idf | 1 | đơn giản nhất | từ phổ biến như "to", "you" nặng ngang từ hiếm |
| **làm trơn (đang dùng)** | $\log((1 + N)/(1 + \mathrm{df})) + 1$ | luôn dương, không chia cho 0, từ phổ biến vẫn được giữ với trọng số nhỏ | số hạng $+1$ làm khoảng cách giữa từ hiếm và từ phổ biến nhỏ lại |

**Chuẩn hóa L2.** Sau khi chuẩn hóa, $x_i^T x_j$ là cosin góc giữa hai tin, nên tin dài và tin ngắn được so trên cùng thang. Quan trọng hơn với đồ án này: mọi hàng có $\Vert x_i \Vert \le 1$, và đó chính là điều kiện để chứng minh $\eta = 2$ an toàn cho gradient descent ở mục 6.4. Vì vậy mọi biến thể dưới đây đều giữ chuẩn hóa L2.

Ô dưới đo vài đặc điểm của dữ liệu để biết các lựa chọn trên khác nhau đến đâu.

```python
lengths = np.array([len(tokenize(text)) for text in train_texts])
counts = [f for text in train_texts for word, f in Counter(tokenize(text)).items()
          if word in vectorizer.vocabulary_]
doc_freq = np.sum(X_train > 0, axis=0)
print(f"Số từ mỗi tin: trung vị {np.median(lengths):.0f}, 90% số tin có không quá {np.percentile(lengths, 90):.0f} từ")
print(f"Số cặp (tin, từ) khác 0: {len(counts)}; trong đó f ≥ 2: {np.mean(np.array(counts) >= 2):.1%}, f lớn nhất = {max(counts)}")
print(f"df lớn nhất: {doc_freq.max()} / {N} tin (từ '{words[int(np.argmax(doc_freq))]}'), "
      f"tức nhỏ hơn N/2 = {N / 2:.0f}")
print(f"idf hiện tại nằm trong [{vectorizer.idf_.min():.3f}, {vectorizer.idf_.max():.3f}]")
```

```text
Số từ mỗi tin: trung vị 11, 90% số tin có không quá 27 từ
Số cặp (tin, từ) khác 0: 37726; trong đó f ≥ 2: 7.9%, f lớn nhất = 18
df lớn nhất: 1120 / 3611 tin (từ 'to'), tức nhỏ hơn N/2 = 1806
idf hiện tại nằm trong [2.170, 7.806]
```

**Nhận xét.** Tin nhắn rất ngắn (trung vị 11 từ) và chỉ 7,9% cặp (tin, từ) có $f \ge 2$, nên các cách tính tf chỉ khác nhau ở một phần nhỏ phần tử của $X$. Từ có df lớn nhất là "to", có trong 1120/3611 tin, chưa tới $N/2$: trên vocabulary này idf xác suất chưa bị âm và idf không làm trơn chưa cho từ nào trọng số 0, nên hai nhược điểm ở bảng trên chưa xảy ra. idf hiện tại nằm trong $[2{,}17; 7{,}81]$, tức từ hiếm nhất nặng gấp khoảng 3,6 lần từ phổ biến nhất.

### 3.2. Thí nghiệm: thay tf hoặc idf

`TfidfVectorizer(tf=..., idf=...)` nhận tên cách tính, mặc định vẫn là `tf="log"`, `idf="smooth"`. Thí nghiệm đổi **từng thành phần một**: giữ idf mặc định và thử 4 cách tính tf khác, rồi giữ tf mặc định và thử 3 cách tính idf khác, tổng cộng 8 cấu hình. Mỗi cấu hình đi qua đúng pipeline không giảm chiều (fit trên train, đo macro-F1 trên validation). Test không được dùng.

Cột "chênh lệch" là macro-F1 của biến thể trừ macro-F1 của cấu hình mặc định, kèm khoảng bootstrap 95% (cách tính bootstrap ở mục 7.1).

**Quy tắc quyết định (ghi trước khi chạy):** chỉ đổi công thức mặc định nếu có biến thể tốt hơn **rõ rệt**, tức cả khoảng bootstrap 95% của chênh lệch nằm trên 0. Nếu không, giữ công thức hiện tại.

```python
tfidf_table = run_tfidf_variants(splits)
names = {"tf": "tf", "idf": "idf", "macro_f1": "macro-F1", "spam_recall": "recall spam",
         "macro_f1_low": "2,5%", "macro_f1_high": "97,5%", "diff_mean": "chênh lệch TB",
         "diff_low": "chênh 2,5%", "diff_high": "chênh 97,5%"}
show_table(tfidf_table[list(names)].rename(columns=names))
```

```text
TF-IDF tf=log       idf=smooth baseline k=None: macro-F1=0.9215
```

```text
TF-IDF tf=raw       idf=smooth baseline k=None: macro-F1=0.9178
```

```text
TF-IDF tf=binary    idf=smooth baseline k=None: macro-F1=0.9252
```

```text
TF-IDF tf=length    idf=smooth baseline k=None: macro-F1=0.9178
```

```text
TF-IDF tf=augmented idf=smooth baseline k=None: macro-F1=0.9178
```

```text
TF-IDF tf=log       idf=plain  baseline k=None: macro-F1=0.9215
```

```text
TF-IDF tf=log       idf=prob   baseline k=None: macro-F1=0.9178
```

```text
TF-IDF tf=log       idf=none   baseline k=None: macro-F1=0.9141
```

| tf | idf | macro-F1 | recall spam | 2,5% | 97,5% | chênh lệch TB | chênh 2,5% | chênh 97,5% |
|---|---|---|---|---|---|---|---|---|
| log | smooth | 0.9215 | 0.7708 | 0.8899 | 0.9497 | 0.0000 | 0.0000 | 0.0000 |
| raw | smooth | 0.9178 | 0.7604 | 0.8846 | 0.9471 | -0.0037 | -0.0126 | 0.0000 |
| binary | smooth | 0.9252 | 0.7812 | 0.8943 | 0.9523 | 0.0036 | -0.0077 | 0.0172 |
| length | smooth | 0.9178 | 0.7604 | 0.8846 | 0.9471 | -0.0037 | -0.0126 | 0.0000 |
| augmented | smooth | 0.9178 | 0.7604 | 0.8865 | 0.9471 | -0.0038 | -0.0116 | 0.0000 |
| log | plain | 0.9215 | 0.7708 | 0.8904 | 0.9497 | 0.0001 | -0.0106 | 0.0111 |
| log | prob | 0.9178 | 0.7604 | 0.8846 | 0.9465 | -0.0036 | -0.0168 | 0.0081 |
| log | none | 0.9141 | 0.7500 | 0.8843 | 0.9436 | -0.0071 | -0.0244 | 0.0092 |

**Nhận xét.** Không biến thể nào tốt hơn rõ rệt: khoảng 95% của mọi chênh lệch đều chứa 0 hoặc chạm 0. Biến thể cao nhất là tf nhị phân (+0,0036, khoảng $[-0{,}0077; 0{,}0172]$), tức chỉ bắt thêm đúng 1 tin spam (recall 0,7812 so với 0,7708). tf thô và tf theo độ dài cho cùng một kết quả, đúng như đã giải thích ở mục 3.1. Bỏ idf làm macro-F1 giảm nhiều nhất (−0,0071). Theo quy tắc đã ghi, **công thức mặc định được giữ nguyên** (tf logarit, idf làm trơn); mục 7.4 kiểm tra lại kết luận này khi có SVD.

## 4. SVD: giảm chiều bằng xấp xỉ hạng thấp

**Mô hình.** $X = U \Sigma V^T$. Vì $X^T X = V \Sigma^2 V^T$, các cột $v_j$ của $V$ là vector riêng của $X^T X$ và $\sigma_j = \sqrt{\lambda_j}$. Giữ $k$ hướng đầu:

$$
Z = X V_k \in \mathbb{R}^{N \times k}, \qquad X_k = Z V_k^T.
$$

Mỗi tin nhắn chỉ còn $k$ tọa độ. Mỗi tọa độ là tổ hợp tuyến tính của cả 1000 từ, chứ không phải $k$ từ được chọn ra.

**Tối ưu bằng orthogonal iteration.** Bắt đầu từ ma trận ngẫu nhiên $Q$ ($D \times k$), lặp $Q \leftarrow \mathrm{QR}(X^T X Q)$. Phép nhân khuếch đại các hướng có $\lambda$ lớn, còn QR giữ các cột trực chuẩn, nên $Q$ tiến dần về $V_k$. Vòng lặp dừng khi mọi $\lambda_j = q_j^T X^T X q_j$ thay đổi ít hơn $10^{-8}\lambda_1$.

**Loss và score** (score là tỷ lệ năng lượng giữ lại):

$$
\mathrm{loss} = \Vert X - X_k \Vert_F^2 = \sum_{j \gt k} \sigma_j^2, \qquad
\mathrm{score} = \frac{\sum_{j \le k} \sigma_j^2}{\Vert X \Vert_F^2}.
$$

Định lý Eckart–Young cho biết không có ma trận hạng $k$ nào có loss nhỏ hơn $X_k$. Mục này minh họa với $k = 100$; mục 7 mới chọn $k$. Ô dưới kiểm tra hai điều: các cột của $V_k$ đúng là vector riêng (phần dư $X^TXv_j - \lambda_j v_j$ gần 0), và loss của SVD nhỏ hơn hẳn loss khi chiếu lên 100 hướng ngẫu nhiên.

```python
svd = TruncatedSVD(k=100).fit(X_train)
print(f"Orthogonal iteration hội tụ sau {svd.n_iter_} vòng.")
print("σ_1..σ_5 =", svd.singular_values_[:5].round(3))

G, V, lam = X_train.T @ X_train, svd.components_.T, svd.singular_values_ ** 2
print(f"max_j ‖XᵀX·v_j − λ_j·v_j‖ / λ_1 = {np.max(np.linalg.norm(G @ V - V * lam, axis=0)) / lam[0]:.1e}")

Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((D, 100)))
X_random = X_train @ Q @ Q.T
print(f"loss SVD = {svd.loss():.1f};  loss với 100 hướng ngẫu nhiên = {np.sum((X_train - X_random) ** 2):.1f}")

energy = svd.singular_values_ ** 2
show_table(pd.DataFrame([
    {"k": k, "loss = ‖X − X_k‖²": svd.total_energy_ - energy[:k].sum(),
     "score = năng lượng giữ lại": energy[:k].sum() / svd.total_energy_}
    for k in K_VALUES if k <= 100
]))
```

```text
Orthogonal iteration hội tụ sau 2414 vòng.
σ_1..σ_5 = [11.217  6.078  5.675  5.558  5.421]
max_j ‖XᵀX·v_j − λ_j·v_j‖ / λ_1 = 2.0e-05
loss SVD = 2043.3;  loss với 100 hướng ngẫu nhiên = 3232.5
```

| k | loss = ‖X − X_k‖² | score = năng lượng giữ lại |
|---|---|---|
| 10 | 3212.0912 | 0.1055 |
| 20 | 3008.6796 | 0.1622 |
| 50 | 2553.5868 | 0.2889 |
| 100 | 2043.2843 | 0.4310 |

**Nhận xét.** Phần dư chỉ cỡ $10^{-5}$, và loss của SVD (2043) nhỏ hơn nhiều so với khi chiếu lên 100 hướng ngẫu nhiên (3232), đúng như Eckart–Young. Dù vậy, 100 chiều (10% số cột) chỉ giữ được 43,1% năng lượng, vì sau $\sigma_1 = 11{,}2$ các $\sigma_j$ giảm rất chậm (từ 6,1 xuống 2,9 ở $j = 100$).

## 5. PCA: SVD trên dữ liệu đã trừ mean

**Mô hình.** Trừ mean $\mu$ (học trên train): $X_c = X - \mu$. Ma trận hiệp phương sai là

$$
C = \frac{X_c^T X_c}{N - 1} = V \frac{\Sigma^2}{N - 1} V^T,
$$

nên các thành phần chính chính là $V_k$ trong SVD của $X_c$, và phương sai của thành phần $j$ bằng $\sigma_j^2 / (N - 1)$. Vì vậy PCA dùng lại đúng orthogonal iteration ở mục 4 với $X_c$ thay cho $X$, rồi lấy $Z = (X - \mu) V_k$. Validation và test cũng trừ $\mu$ của train.

**Loss và score.** $\mathrm{loss} = \Vert X_c - X_{c,k} \Vert_F^2 = \sum_{j \gt k} \sigma_j^2$ và $\mathrm{score} = \sum_{j \le k} \sigma_j^2 / \sum_j \sigma_j^2$, tức tỷ lệ phương sai giữ lại.

```python
pca = PCA(k=100).fit(X_train)
print(f"Orthogonal iteration hội tụ sau {pca.n_iter_} vòng.")
print("Phương sai 5 thành phần đầu σ_j²/(N−1) =", pca.explained_variance_[:5].round(5))

X_c = X_train - pca.mean_
G_c, V_c, lam_c = X_c.T @ X_c, pca.components_.T, pca.singular_values_ ** 2
print(f"max_j ‖X_cᵀX_c·v_j − λ_j·v_j‖ / λ_1 = {np.max(np.linalg.norm(G_c @ V_c - V_c * lam_c, axis=0)) / lam_c[0]:.1e}")

variance = pca.singular_values_ ** 2
show_table(pd.DataFrame([
    {"k": k, "loss = ‖X_c − X_c,k‖²": pca.total_energy_ - variance[:k].sum(),
     "score = phương sai giữ lại": variance[:k].sum() / pca.total_energy_}
    for k in K_VALUES if k <= 100
]))
cos = abs(svd.components_[0] @ pca.mean_) / np.linalg.norm(pca.mean_)
print(f"cos(góc giữa v_1 của SVD và μ) = {cos:.3f}")
```

```text
Orthogonal iteration hội tụ sau 2405 vòng.
Phương sai 5 thành phần đầu σ_j²/(N−1) = [0.0118  0.00903 0.00885 0.00818 0.00763]
max_j ‖X_cᵀX_c·v_j − λ_j·v_j‖ / λ_1 = 3.5e-05
```

| k | loss = ‖X_c − X_c,k‖² | score = phương sai giữ lại |
|---|---|---|
| 10 | 3202.1495 | 0.0819 |
| 20 | 3001.4641 | 0.1394 |
| 50 | 2549.0764 | 0.2692 |
| 100 | 2040.0539 | 0.4151 |

```text
cos(góc giữa v_1 của SVD và μ) = 0.989
```

**Nhận xét.** Hướng đầu của SVD gần trùng với hướng của vector mean ($\cos = 0{,}989$): SVD dùng hướng mạnh nhất để biểu diễn "tin nhắn trung bình", còn PCA đã trừ $\mu$ từ trước. Ở k = 100, PCA giữ 41,5% phương sai; score của SVD và PCA đo trên hai ma trận khác nhau ($X$ và $X_c$) nên không so trực tiếp.

## 6. Logistic Regression: từ loss function đến score function

Đây là phần trọng tâm. Logistic Regression đi qua 5 bước: mô hình → loss → gradient → tối ưu → dự đoán và score. Mỗi bước là một hoặc hai hàm trong `src/logistic.py`, sắp theo đúng thứ tự này; công thức của từng hàm được ghi ngay tại mục tương ứng bên dưới.

### 6.1. Mô hình

$$
z = Xw + b, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}} = P(\mathrm{spam} \mid x).
$$

Hàm sigmoid ép điểm $z$ về khoảng $(0, 1)$. Hàm trong code: `sigmoid`, `predict_proba`. Trong code, $z$ được cắt vào $[-500, 500]$ trước khi tính $e^{-z}$ để không tràn số.

```python
z = np.array([-6.0, -2.0, 0.0, 2.0, 6.0])
print("z    =", z)
print("σ(z) =", sigmoid(z).round(4))
```

```text
z    = [-6. -2.  0.  2.  6.]
σ(z) = [0.0025 0.1192 0.5    0.8808 0.9975]
```

**Nhận xét.** $z \gt 0$ thì $p \gt 0{,}5$ (dự đoán spam); $|z|$ càng lớn thì mô hình càng chắc chắn.

### 6.2. Loss function: Binary Cross-Entropy + L2

$$
J(w, b) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \Big] + \frac{\lambda}{2N} \Vert w \Vert^2 .
$$

- Một tin spam ($y = 1$) mà mô hình cho $p$ nhỏ sẽ có $-\log p$ lớn, tức bị phạt nặng khi đoán sai mà lại tự tin.
- Số hạng L2 giữ $w$ nhỏ để tránh overfit. Đồ án dùng $\lambda = 1$, tương đương `C = 1` của bản trước; $b$ không bị phạt.
- $p$ được clip vào $[10^{-12}, 1 - 10^{-12}]$ để tránh $\log 0$. Hàm trong code: `loss`.

```python
clf = LogisticRegressionGD(lam=1.0)
clf.w, clf.b = np.zeros(D), 0.0
print(f"J(w = 0, b = 0) = {clf.loss(X_train, y_train):.4f}   (log 2 = {np.log(2):.4f}, vì lúc này p = 0.5 với mọi tin)")
```

```text
J(w = 0, b = 0) = 0.6931   (log 2 = 0.6931, vì lúc này p = 0.5 với mọi tin)
```

### 6.3. Gradient

Dùng $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, đạo hàm của $J$ rút gọn thành

$$
\frac{\partial J}{\partial w} = \frac{1}{N} X^T (p - y) + \frac{\lambda}{N} w, \qquad
\frac{\partial J}{\partial b} = \frac{1}{N} \sum_{i} (p_i - y_i).
$$

**Gradient check:** so gradient tính theo công thức với sai phân trung tâm $\frac{J(\theta + \varepsilon) - J(\theta - \varepsilon)}{2\varepsilon}$ ($\varepsilon = 10^{-6}$). Phép so được làm trên 50 tin nhắn, tại một điểm $(w, b)$ ngẫu nhiên; tham số cuối cùng trong vòng lặp của `gradient_check` là $b$. Hàm trong code: `gradient`, `gradient_check`.

```python
error = gradient_check(X_train[:50], y_train[:50], lam=1.0)
print(f"Sai số lớn nhất giữa gradient công thức và gradient số ({D + 1} tham số): {error:.2e}")
assert error < 1e-6
```

```text
Sai số lớn nhất giữa gradient công thức và gradient số (1001 tham số): 2.14e-09
```

**Nhận xét.** Sai số chỉ khoảng $2 \cdot 10^{-9}$, nhỏ hơn nhiều so với ngưỡng $10^{-6}$, nên công thức gradient ở trên là đúng.

### 6.4. Tối ưu bằng gradient descent

$$
w \leftarrow w - \eta \frac{\partial J}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial J}{\partial b}.
$$

Bắt đầu từ $w = 0$, $b = 0$ và lưu $J$ sau mỗi epoch. Vòng lặp dừng khi đủ 20.000 epoch hoặc khi $\vert J^{(t)} - J^{(t-1)} \vert \lt 10^{-10}$. Hàm trong code: `fit`.

**Chọn learning rate η.** Gọi $L$ là hằng số Lipschitz của gradient, tức gradient đổi nhanh nhất đến mức nào. Vì $\sigma' \le 1/4$ nên $L \le \frac{1}{4} \lambda_{\max}\big([X\ \mathbf{1}]^T [X\ \mathbf{1}]\big)/N + \lambda/N$, và với $\eta \lt 2/L$ thì $J$ chắc chắn giảm sau mỗi bước.

Trị riêng lớn nhất không vượt quá tổng đường chéo: $\lambda_{\max} \le \sum_i (\Vert x_i \Vert^2 + 1) \le 2N$. Lý do là mỗi hàng TF-IDF có chuẩn 1, hoặc bằng 0 nếu tin không chứa từ nào trong vocabulary. Với đặc trưng $Z$ của SVD/PCA cũng có $\Vert Z \Vert_F^2 \le N$, còn đặc trưng một chiều của LDA được chia tỉ lệ để $\sum_i z_i^2 = N$ (mục 8). Suy ra $L \le 0{,}5 + \lambda/N$ cho cả bốn pipeline, do đó chọn **η = 2**.

Ô dưới tính $L$ thật bằng `top_eigenvectors` của mục 4 với $k = 1$ (lúc này orthogonal iteration chính là power iteration), rồi thử ba giá trị η, mỗi giá trị chạy 2000 epoch.

```python
M = np.hstack([X_train, np.ones((N, 1))])
L = 0.25 * top_eigenvectors(M.T @ M, 1)[0][0] / N + 1.0 / N
print(f"L = {L:.4f}  →  J chắc chắn giảm khi η < 2/L = {2 / L:.2f}")

histories = {lr: LogisticRegressionGD(lr=lr, epochs=2000, tol=0).fit(X_train, y_train).loss_history_
             for lr in (0.5, 2, 50)}
plots.plot_learning_rates(histories, FIGURES / "learning_rate.png")
show_figure("learning_rate.png")
```

```text
L = 0.2575  →  J chắc chắn giảm khi η < 2/L = 7.77
```

![Kết quả cell 30, output 3](<outputs/figures/learning_rate.png>)

**Nhận xét.** $L = 0{,}2575$, nên ngưỡng an toàn là $\eta \lt 7{,}77$. Với η = 50, loss dao động; với η = 0,5, loss giảm quá chậm; còn η = 2 vừa an toàn vừa giảm nhanh.

```python
clf = LogisticRegressionGD(lam=1.0, lr=2.0, epochs=20000, tol=1e-10).fit(X_train, y_train)
history = np.array(clf.loss_history_)
print(f"Dừng sau {clf.n_epochs_} epoch: J giảm từ {history[0]:.4f} xuống {history[-1]:.6f}")
print("J giảm sau mọi epoch:", bool(np.all(np.diff(history) <= 0)))
grad_w, grad_b = clf.gradient(X_train, y_train)
print(f"Tại điểm dừng: ‖∂J/∂w‖ = {np.linalg.norm(grad_w):.1e}, |∂J/∂b| = {abs(grad_b):.1e}")
```

```text
Dừng sau 8298 epoch: J giảm từ 0.6931 xuống 0.152365
J giảm sau mọi epoch: True
Tại điểm dừng: ‖∂J/∂w‖ = 7.1e-06, |∂J/∂b| = 1.5e-07
```

**Nhận xét.** GD dừng sau 8298 epoch vì $|\Delta J| \lt 10^{-10}$ (chưa chạm giới hạn 20.000), và $J$ giảm sau mọi epoch, từ 0,6931 xuống 0,1524. Gradient tại điểm dừng gần bằng 0, nên GD đã đến rất gần cực tiểu; vì $J$ lồi, đó là cực tiểu toàn cục.

### 6.5. Dự đoán và score function

Dự đoán $\hat y = 1$ (spam) nếu $p \ge 0{,}5$, ngược lại $\hat y = 0$ (ham). Score function đếm bốn loại kết quả:

| | Dự đoán ham | Dự đoán spam |
|---|---|---|
| **Thật là ham** | TN | FP (báo nhầm) |
| **Thật là spam** | FN (bỏ sót) | TP |

$$
\mathrm{accuracy} = \frac{TP + TN}{N}, \quad
P = \frac{TP}{TP + FP}, \quad
R = \frac{TP}{TP + FN}, \quad
F_1 = \frac{2PR}{P + R}, \quad
F_1^{\mathrm{macro}} = \frac{F_1^{\mathrm{spam}} + F_1^{\mathrm{ham}}}{2}.
$$

$F_1^{\mathrm{ham}}$ tính giống hệt, chỉ đổi vai để coi ham là lớp dương. Khi mẫu số bằng 0, code quy ước độ đo bằng 0. Hàm trong code: `predict`, `score`, cùng `confusion_matrix` và `classification_scores` trong `src/metrics.py`.

**Ví dụ tính tay.** Giả sử mô hình dự đoán 6 tin như bảng dưới. Khi đó TP = 1, FN = 1, FP = 1, TN = 3, và

- accuracy = 4/6 ≈ 0,667;
- spam: P = 1/(1+1) = 0,5, R = 1/(1+1) = 0,5, nên $F_1^{\mathrm{spam}}$ = 0,5;
- ham: P = 3/(3+1) = 0,75, R = 3/(3+1) = 0,75, nên $F_1^{\mathrm{ham}}$ = 0,75;
- macro-F1 = (0,5 + 0,75)/2 = 0,625.

```python
example = pd.DataFrame({
    "Tin nhắn": ["WIN a free prize, call now", "Claim your cash reward today",
                 "Free lunch at the office?", "See you at 7", "Ok thanks", "Meeting moved to Monday"],
    "Thật": ["spam", "spam", "ham", "ham", "ham", "ham"],
    "Dự đoán": ["spam", "ham", "spam", "ham", "ham", "ham"],
})
show_table(example)
y_true, y_pred = to_binary(example["Thật"]), to_binary(example["Dự đoán"])
(tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
print(f"TP = {tp}, FN = {fn}, FP = {fp}, TN = {tn}")
show_table(pd.DataFrame([classification_scores(y_true, y_pred)]))
```

| Tin nhắn | Thật | Dự đoán |
|---|---|---|
| WIN a free prize, call now | spam | spam |
| Claim your cash reward today | spam | ham |
| Free lunch at the office? | ham | spam |
| See you at 7 | ham | ham |
| Ok thanks | ham | ham |
| Meeting moved to Monday | ham | ham |

```text
TP = 1, FN = 1, FP = 1, TN = 3
```

| accuracy | spam_precision | spam_recall | spam_f1 | ham_f1 | macro_f1 |
|---|---|---|---|---|---|
| 0.6667 | 0.5000 | 0.5000 | 0.5000 | 0.7500 | 0.6250 |

Code cho đúng các số đã tính tay. Áp dụng cùng score function cho mô hình không giảm chiều vừa học (fit trên train, đánh giá trên validation):

```python
X_val = vectorizer.transform(splits["validation"]["text"].tolist())
y_val = to_binary(splits["validation"]["label"])
show_table(pd.DataFrame([clf.score(X_val, y_val)]))
```

| accuracy | spam_precision | spam_recall | spam_f1 | ham_f1 | macro_f1 |
|---|---|---|---|---|---|
| 0.9690 | 0.9737 | 0.7708 | 0.8605 | 0.9826 | 0.9215 |

**Nhận xét.** Trên validation, bản không giảm chiều có precision spam 97,4% nhưng recall chỉ 77,1% (74/96 tin): khi đã báo spam thì gần như luôn đúng, nhưng cứ 100 tin spam thì bỏ sót khoảng 23 tin. Macro-F1 = 0,9215. Đây là mốc để so các pipeline giảm chiều ở mục 7 và 8.

## 7. Chọn k trên validation

Với từng $k$ trong lưới $\mathcal{K} = \lbrace 10, 20, 50, 100, 150, 200, 300, 400, 500 \rbrace$, SVD (hoặc PCA) được fit **riêng** cho $k$ đó trên train, sau đó huấn luyện Logistic Regression và đo macro-F1 trên validation. Bản không giảm chiều (1000 chiều) là mốc tham chiếu. Fit riêng từng $k$ thay vì lấy $k$ cột đầu của lần fit $k = 500$ để thời gian đo được là thời gian thật của đúng giá trị $k$ đó; ô ở mục 7.2 vẫn kiểm tra rằng hai cách cho cùng score.

**Quy tắc chọn k (ghi trước khi chạy).** Gọi $F(k)$ là macro-F1 trên validation và $\delta = 0{,}002$:

$$
k^* = \min \big\lbrace k \in \mathcal{K} : F(k) \ge \max_{k'} F(k') - \delta \big\rbrace .
$$

Tức là lấy $k$ có macro-F1 cao nhất; nếu có $k$ nhỏ hơn mà kém giá trị cao nhất không quá 0,002 thì lấy $k$ nhỏ nhất trong số đó, vì ít chiều hơn thì nhanh hơn và ít tham số hơn. Nếu $k^*$ rơi vào biên của lưới (10 hoặc 500) thì phải mở rộng lưới rồi chạy lại. Test không được dùng ở bước này. Hàm trong code: `run_validation_sweep`, `choose_k`.

```python
validation, spectrum, k_predictions = run_validation_sweep(splits)
selected = {method: choose_k(validation, method) for method in ("svd", "pca")}
names = {"method": "pipeline", "k": "k", "macro_f1": "macro-F1", "macro_f1_low": "2,5%",
         "macro_f1_high": "97,5%", "spam_recall": "recall spam", "retained_ratio": "score SVD/PCA",
         "decomposition_iterations": "số vòng lặp", "gd_epochs": "epoch GD",
         "fit_seconds": "thời gian fit (giây)"}
show_table(validation[list(names)].rename(columns=names))
print("k chọn theo quy tắc:", selected)
```

```text
Validation baseline k=None: macro-F1=0.9215, 17.3 giây
```

```text
Validation svd      k=10: macro-F1=0.8349, 2.4 giây
```

```text
Validation svd      k=20: macro-F1=0.8547, 3.0 giây
```

```text
Validation svd      k=50: macro-F1=0.8759, 10.2 giây
```

```text
Validation svd      k=100: macro-F1=0.9065, 47.5 giây
```

```text
Validation svd      k=150: macro-F1=0.9112, 48.7 giây
```

```text
Validation svd      k=200: macro-F1=0.9037, 59.9 giây
```

```text
Validation svd      k=300: macro-F1=0.9103, 132.1 giây
```

```text
Validation svd      k=400: macro-F1=0.9103, 153.5 giây
```

```text
Validation svd      k=500: macro-F1=0.9103, 156.5 giây
```

```text
Validation pca      k=10: macro-F1=0.8441, 1.4 giây
```

```text
Validation pca      k=20: macro-F1=0.8503, 1.8 giây
```

```text
Validation pca      k=50: macro-F1=0.8759, 4.8 giây
```

```text
Validation pca      k=100: macro-F1=0.9027, 26.9 giây
```

```text
Validation pca      k=150: macro-F1=0.9075, 54.3 giây
```

```text
Validation pca      k=200: macro-F1=0.9037, 69.1 giây
```

```text
Validation pca      k=300: macro-F1=0.9103, 157.4 giây
```

```text
Validation pca      k=400: macro-F1=0.9103, 174.3 giây
```

```text
Validation pca      k=500: macro-F1=0.9103, 315.2 giây
```

| pipeline | k | macro-F1 | 2,5% | 97,5% | recall spam | score SVD/PCA | số vòng lặp | epoch GD | thời gian fit (giây) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | — | 0.9215 | 0.8899 | 0.9497 | 0.7708 | — | — | 8298 | 17.2829 |
| svd | 10 | 0.8349 | 0.7873 | 0.8774 | 0.5521 | 0.1055 | 263 | 5196 | 2.4452 |
| svd | 20 | 0.8547 | 0.8093 | 0.8926 | 0.6042 | 0.1622 | 371 | 5309 | 2.9980 |
| svd | 50 | 0.8759 | 0.8373 | 0.9114 | 0.6562 | 0.2889 | 1352 | 6013 | 10.1921 |
| svd | 100 | 0.9065 | 0.8703 | 0.9384 | 0.7292 | 0.4310 | 2414 | 6388 | 47.5169 |
| svd | 150 | 0.9112 | 0.8766 | 0.9417 | 0.7500 | 0.5295 | 1843 | 6669 | 48.6986 |
| svd | 200 | 0.9037 | 0.8684 | 0.9354 | 0.7292 | 0.6056 | 1982 | 6915 | 59.8864 |
| svd | 300 | 0.9103 | 0.8756 | 0.9400 | 0.7396 | 0.7194 | 2980 | 7448 | 132.0812 |
| svd | 400 | 0.9103 | 0.8757 | 0.9400 | 0.7396 | 0.8018 | 3599 | 7718 | 153.5109 |
| svd | 500 | 0.9103 | 0.8745 | 0.9411 | 0.7396 | 0.8643 | 3410 | 7920 | 156.5252 |
| pca | 10 | 0.8441 | 0.7978 | 0.8852 | 0.5729 | 0.0819 | 341 | 5022 | 1.3575 |
| pca | 20 | 0.8503 | 0.8012 | 0.8904 | 0.5938 | 0.1394 | 472 | 5602 | 1.8252 |
| pca | 50 | 0.8759 | 0.8373 | 0.9114 | 0.6562 | 0.2692 | 893 | 6057 | 4.8188 |
| pca | 100 | 0.9027 | 0.8655 | 0.9349 | 0.7188 | 0.4151 | 2405 | 6388 | 26.8548 |
| pca | 150 | 0.9075 | 0.8717 | 0.9388 | 0.7396 | 0.5162 | 2541 | 6652 | 54.2849 |
| pca | 200 | 0.9037 | 0.8684 | 0.9354 | 0.7292 | 0.5944 | 2378 | 6905 | 69.1294 |
| pca | 300 | 0.9103 | 0.8756 | 0.9400 | 0.7396 | 0.7115 | 3886 | 7446 | 157.4355 |
| pca | 400 | 0.9103 | 0.8757 | 0.9400 | 0.7396 | 0.7962 | 3325 | 7706 | 174.2732 |
| pca | 500 | 0.9103 | 0.8745 | 0.9411 | 0.7396 | 0.8604 | 4847 | 7916 | 315.1960 |

```text
k chọn theo quy tắc: {'svd': 150, 'pca': 300}
```

**Nhận xét.** Macro-F1 tăng nhanh khi $k$ đi từ 10 lên 150 (SVD: 0,8349 → 0,9112), rồi gần như đứng yên: từ $k = 150$ đến 500, SVD nằm trong $[0{,}9037; 0{,}9112]$ và PCA trong $[0{,}9037; 0{,}9103]$. Theo quy tắc, SVD chọn $k = 150$ vì đó là giá trị cao nhất. PCA đạt cao nhất 0,9103 ở $k = 300, 400, 500$ nên chọn $k = 300$; PCA ở $k = 150$ đạt 0,9075, kém 0,0028, vượt ngưỡng 0,002. Không $k^*$ nào nằm ở biên của lưới, nên không cần mở rộng lưới. Không cấu hình nào vượt bản không giảm chiều (0,9215). Thời gian fit tăng nhanh theo $k$: SVD từ 2,4 giây ($k = 10$) lên 156,5 giây ($k = 500$), PCA lên 315,2 giây.

### 7.1. Chênh lệch giữa các k có đáng kể không? Bootstrap trên validation

Validation chỉ có 774 tin, trong đó 96 spam: bắt thêm hay bỏ sót **một** tin spam đã làm macro-F1 đổi khoảng 0,003–0,004 (chẳng hạn SVD và PCA ở k = 150 chỉ khác nhau đúng một tin spam mà chênh 0,0038). Để biết chênh lệch giữa hai cấu hình có lớn hơn mức dao động do chọn mẫu hay không, notebook dùng bootstrap:

1. Lấy mẫu có hoàn lại 774 chỉ số từ validation, lặp $B = 1000$ lần (`np.random.default_rng(42)`).
2. Với mỗi mẫu $b$, tính lại macro-F1 từ **dự đoán đã có**, không huấn luyện lại: $F^{(b)}(k)$.
3. Khoảng 95% là phân vị 2,5% và 97,5% của $F^{(1)}, \dots, F^{(B)}$ (cột "2,5%" và "97,5%" ở bảng trên).

Mọi cấu hình dùng **cùng** 1000 bộ chỉ số, nên có thể so từng cặp: $\Delta^{(b)} = F^{(b)}(k) - F^{(b)}(k^*)$. Nếu khoảng 95% của $\Delta$ chứa 0 thì chênh lệch chưa vượt quá mức dao động của validation. Hàm trong code: `bootstrap_macro_f1` (src/metrics.py), `add_bootstrap`, `paired_difference` (src/train.py).

```python
rows = []
for method in ("svd", "pca"):
    chosen = validation.index[(validation["method"] == method) & (validation["k"] == selected[method])][0]
    rows.append({"so sánh": f"{method} k = {selected[method]} − không giảm chiều",
                 **paired_difference(y_val, k_predictions[chosen], k_predictions[0])})
    for i in validation.index[validation["method"] == method]:
        if i != chosen:
            rows.append({"so sánh": f"{method} k = {validation.loc[i, 'k']} − {method} k = {selected[method]}",
                         **paired_difference(y_val, k_predictions[i], k_predictions[chosen])})
names = {"so sánh": "so sánh", "diff_mean": "chênh lệch TB", "diff_low": "2,5%",
         "diff_high": "97,5%", "share_better": "tỷ lệ mẫu tốt hơn"}
show_table(pd.DataFrame(rows).rename(columns=names))
```

| so sánh | chênh lệch TB | 2,5% | 97,5% | tỷ lệ mẫu tốt hơn |
|---|---|---|---|---|
| svd k = 150 − không giảm chiều | -0.0103 | -0.0300 | 0.0080 | 0.1240 |
| svd k = 10 − svd k = 150 | -0.0763 | -0.1193 | -0.0408 | 0.0000 |
| svd k = 20 − svd k = 150 | -0.0563 | -0.0916 | -0.0259 | 0.0000 |
| svd k = 50 − svd k = 150 | -0.0350 | -0.0618 | -0.0126 | 0.0010 |
| svd k = 100 − svd k = 150 | -0.0048 | -0.0217 | 0.0099 | 0.2580 |
| svd k = 200 − svd k = 150 | -0.0076 | -0.0198 | 0.0000 | 0.0000 |
| svd k = 300 − svd k = 150 | -0.0010 | -0.0156 | 0.0132 | 0.3840 |
| svd k = 400 − svd k = 150 | -0.0010 | -0.0157 | 0.0123 | 0.4020 |
| svd k = 500 − svd k = 150 | -0.0010 | -0.0158 | 0.0143 | 0.3720 |
| pca k = 300 − không giảm chiều | -0.0113 | -0.0302 | 0.0042 | 0.0580 |
| pca k = 10 − pca k = 300 | -0.0662 | -0.1048 | -0.0338 | 0.0000 |
| pca k = 20 − pca k = 300 | -0.0599 | -0.0957 | -0.0339 | 0.0000 |
| pca k = 50 − pca k = 300 | -0.0341 | -0.0620 | -0.0113 | 0.0030 |
| pca k = 100 − pca k = 300 | -0.0075 | -0.0321 | 0.0136 | 0.2440 |
| pca k = 150 − pca k = 300 | -0.0027 | -0.0191 | 0.0128 | 0.3380 |
| pca k = 200 − pca k = 300 | -0.0066 | -0.0172 | 0.0000 | 0.0000 |
| pca k = 400 − pca k = 300 | -0.0001 | -0.0113 | 0.0110 | 0.3320 |
| pca k = 500 − pca k = 300 | -0.0000 | -0.0168 | 0.0151 | 0.4040 |

**Nhận xét.** Với SVD, $k = 10, 20, 50$ kém $k = 150$ rõ ràng: khoảng 95% của chênh lệch nằm hẳn dưới 0. Với $k = 100$ và $k \ge 300$ thì khoảng chứa 0 (chẳng hạn $k = 300$: trung bình −0,0010, khoảng $[-0{,}0156; 0{,}0132]$), tức validation không phân biệt được các $k$ này với $k = 150$. $k = 200$ không tốt hơn $k = 150$ ở mẫu bootstrap nào nhưng khoảng vẫn chạm 0. PCA cũng vậy: $k = 150$ kém $k = 300$ trung bình 0,0027 với khoảng $[-0{,}0191; 0{,}0128]$, chứa 0. So với bản không giảm chiều, SVD $k = 150$ kém 0,0103 (khoảng $[-0{,}0300; 0{,}0080]$) và PCA $k = 300$ kém 0,0113 (khoảng $[-0{,}0302; 0{,}0042]$); cả hai khoảng đều chứa 0, nên chênh lệch này chưa vượt mức dao động của validation.

### 7.2. Score giữ lại và macro-F1 theo k

Hình đầu vẽ score của SVD/PCA (tỷ lệ năng lượng/phương sai giữ lại) theo mọi $k \le 500$, lấy từ $\sigma_j$ của lần fit $k = 500$. Bảng nhỏ kiểm tra cách "lấy $k$ cột đầu của lần fit lớn nhất" cho cùng score với fit riêng từng $k$. Hình thứ hai vẽ macro-F1 và recall spam trên validation theo $k$, đường ngang là bản không giảm chiều.

```python
save_json(RESULTS / "spectrum.json", spectrum)
plots.plot_retention(spectrum, FIGURES / "retention.png", K_VALUES)
show_figure("retention.png")

rows = []
for method in ("svd", "pca"):
    sigma = np.asarray(spectrum[method]["singular_values"])
    from_largest = np.cumsum(sigma ** 2) / spectrum[method]["total_energy"]
    separate = validation.loc[validation["method"] == method].set_index("k")["retained_ratio"]
    rows.append({"pipeline": method,
                 f"chênh lệch score lớn nhất (k cột đầu của k = {max(K_VALUES)} so với fit riêng)":
                     max(abs(from_largest[k - 1] - separate[k]) for k in K_VALUES)})
show_table(pd.DataFrame(rows), digits=6)

plots.plot_validation_f1(validation, selected, FIGURES / "validation_f1.png")
show_figure("validation_f1.png")
```

![Kết quả cell 46, output 1](<outputs/figures/retention.png>)

| pipeline | chênh lệch score lớn nhất (k cột đầu của k = 500 so với fit riêng) |
|---|---|
| svd | 0.000000 |
| pca | 0.000000 |

![Kết quả cell 46, output 3](<outputs/figures/validation_f1.png>)

**Nhận xét.** Đường score cong và tăng chậm dần: 150 chiều giữ 52,9% năng lượng (SVD), 300 chiều giữ 71,1% phương sai (PCA), còn 500 chiều mới giữ 86,4% và 86,0%. Bảng nhỏ cho chênh lệch bằng 0 tới 6 chữ số, nên lấy $k$ cột đầu của lần fit $k = 500$ cho cùng score với fit riêng từng $k$. Ở hình thứ hai, macro-F1 gần như phẳng từ $k = 150$ trong khi score vẫn tăng đều: phần năng lượng thêm vào không giúp phân loại thêm, và cả hai đường vẫn nằm dưới đường ngang của bản không giảm chiều.

### 7.3. Vì sao chọn k = 150 (SVD) và k = 300 (PCA)

Quy tắc ở đầu mục 7 cho $k^* = 150$ với SVD và $k^* = 300$ với PCA. Năm lý do dưới đây cho thấy lựa chọn này hợp lý.

1. **Macro-F1 bão hòa.** Macro-F1 của SVD tăng từ 0,8349 ($k = 10$) lên 0,9112 ($k = 150$), sau đó chỉ dao động trong $[0{,}9037; 0{,}9112]$ và đứng yên ở 0,9103 từ $k = 300$ đến 500. PCA tăng đến 0,9075 ở $k = 150$ rồi đứng yên ở 0,9103 từ $k = 300$. Thêm chiều sau mức này không làm macro-F1 tăng.
2. **Năng lượng và phương sai giữ lại.** $k = 150$ giữ 52,9% năng lượng; $k = 300$ giữ 71,1% phương sai. Phổ của $X$ giảm rất chậm ($\sigma_1 = 11{,}2$ nhưng $\sigma_2, \dots, \sigma_5$ đều trong khoảng 5,4–6,1), nên cả 500 chiều cũng mới giữ 86,4% năng lượng. Score SVD/PCA vẫn tăng đều sau $k = 150$ nhưng macro-F1 thì không: phần năng lượng thêm vào gần như không giúp phân biệt spam.
3. **Số chiều và thời gian.** $k = 150$ giảm 1000 chiều xuống 150 (ít hơn 6,7 lần). Fit SVD với $k = 150$ mất 48,7 giây, với $k = 500$ mất 156,5 giây; PCA với $k = 300$ mất 157,4 giây, với $k = 500$ mất 315,2 giây.
4. **Bootstrap (mục 7.1).** $k = 10, 20, 50$ kém $k^*$ rõ ràng (khoảng 95% nằm dưới 0). Các $k$ từ 100 trở lên không khác $k^*$ một cách chắc chắn (khoảng chứa hoặc chạm 0). Riêng PCA, $k = 150$ chỉ kém $k = 300$ trung bình 0,0027 với khoảng $[-0{,}0191; 0{,}0128]$: validation không phân biệt được 150 với 300. PCA vẫn lấy $k = 300$ vì quy tắc đã được ghi trước khi chạy; nếu ngưỡng là 0,003 thì PCA đã chọn $k = 150$.
5. **Vì sao không lớn hơn hay nhỏ hơn.** Nhỏ hơn: $k = 100$ kém $k^*$ 0,0047 (SVD) và 0,0077 (PCA), còn $k \le 50$ kém hẳn. Lớn hơn: trong lưới đến 500, macro-F1 không tăng mà thời gian fit tăng khoảng 3 lần (SVD, 150 → 500) và 2 lần (PCA, 300 → 500). Nếu tăng tới $k = 1000$ thì SVD/PCA chỉ còn là một phép đổi cơ sở trực chuẩn, Logistic Regression cho đúng kết quả của bản không giảm chiều (0,9215), nhưng khi đó không còn giảm chiều. Vậy khoảng cách 0,011 giữa $k = 500$ và bản không giảm chiều nằm ở 13,6% năng lượng nhỏ nhất (các hướng 501–1000): SVD bỏ các hướng này vì ít năng lượng, không phải vì các hướng này vô ích cho việc phân loại.

### 7.4. Kiểm tra lại biến thể TF-IDF với SVD ở k*

Mục 3.2 so các biến thể TF-IDF với bản không giảm chiều. Ở đây chạy lại đúng 8 cấu hình đó, nhưng qua SVD với $k^*$ vừa chọn, để xem kết luận ở mục 3.2 có đổi khi giảm chiều hay không. Vẫn chỉ dùng validation.

```python
tfidf_svd = run_tfidf_variants(splits, "svd", selected["svd"])
names = {"tf": "tf", "idf": "idf", "macro_f1": "macro-F1", "spam_recall": "recall spam",
         "diff_mean": "chênh lệch TB", "diff_low": "chênh 2,5%", "diff_high": "chênh 97,5%"}
show_table(tfidf_svd[list(names)].rename(columns=names))
```

```text
TF-IDF tf=log       idf=smooth svd k=150: macro-F1=0.9112
```

```text
TF-IDF tf=raw       idf=smooth svd k=150: macro-F1=0.9075
```

```text
TF-IDF tf=binary    idf=smooth svd k=150: macro-F1=0.9112
```

```text
TF-IDF tf=length    idf=smooth svd k=150: macro-F1=0.9075
```

```text
TF-IDF tf=augmented idf=smooth svd k=150: macro-F1=0.9141
```

```text
TF-IDF tf=log       idf=plain  svd k=150: macro-F1=0.9103
```

```text
TF-IDF tf=log       idf=prob   svd k=150: macro-F1=0.9027
```

```text
TF-IDF tf=log       idf=none   svd k=150: macro-F1=0.9065
```

| tf | idf | macro-F1 | recall spam | chênh lệch TB | chênh 2,5% | chênh 97,5% |
|---|---|---|---|---|---|---|
| log | smooth | 0.9112 | 0.7500 | 0.0000 | 0.0000 | 0.0000 |
| raw | smooth | 0.9075 | 0.7396 | -0.0037 | -0.0130 | 0.0000 |
| binary | smooth | 0.9112 | 0.7500 | 0.0002 | -0.0151 | 0.0153 |
| length | smooth | 0.9075 | 0.7396 | -0.0037 | -0.0130 | 0.0000 |
| augmented | smooth | 0.9141 | 0.7500 | 0.0031 | -0.0120 | 0.0198 |
| log | plain | 0.9103 | 0.7396 | -0.0011 | -0.0110 | 0.0077 |
| log | prob | 0.9027 | 0.7188 | -0.0086 | -0.0232 | 0.0041 |
| log | none | 0.9065 | 0.7292 | -0.0047 | -0.0225 | 0.0102 |

**Nhận xét.** Qua SVD với $k = 150$, kết luận không đổi: không biến thể nào có khoảng 95% của chênh lệch nằm hẳn trên 0. Cao nhất lúc này là tf augmented (0,9141, hơn 0,0031, khoảng $[-0{,}0120; 0{,}0198]$), trong khi ở mục 3.2 cao nhất là tf nhị phân, mà ở đây tf nhị phân chỉ hơn 0,0002. Biến thể "thắng" đổi theo cấu hình, đúng như khi chênh lệch chỉ là dao động. Vì vậy công thức tf logarit, idf làm trơn và chuẩn hóa L2 được giữ nguyên.

## 8. So sánh với một cách giảm chiều có dùng nhãn: LDA

SVD và PCA không nhìn nhãn: hai phương pháp này giữ hướng có nhiều năng lượng/phương sai nhất. **Linear Discriminant Analysis** của Fisher (không phải Latent Dirichlet Allocation) làm ngược lại: tìm hướng $w$ mà khi chiếu lên đó, hai lớp tách nhau nhiều nhất.

**Mô hình.** $z = w^T x$, mỗi tin còn một số.

**Hai ma trận phân tán.** Với $\mu_{\mathrm{ham}}$, $\mu_{\mathrm{spam}}$ là mean của từng lớp trên train:

$$
S_W = \sum_{c \in \lbrace \mathrm{ham}, \mathrm{spam} \rbrace} \sum_{i \in c} (x_i - \mu_c)(x_i - \mu_c)^T, \qquad
S_B = (\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}})(\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}})^T .
$$

**Mục tiêu (tỉ số Fisher).** Bình phương khoảng cách giữa hai tâm sau khi chiếu, chia cho phương sai trong lớp:

$$
J(w) = \frac{(m_{\mathrm{spam}} - m_{\mathrm{ham}})^2}{(s_{\mathrm{ham}}^2 + s_{\mathrm{spam}}^2)/N} = N \frac{w^T S_B w}{w^T S_W w},
$$

với $m_c$ là mean và $s_c^2$ là tổng bình phương độ lệch của $z$ trong lớp $c$. Tổng $s_{\mathrm{ham}}^2 + s_{\mathrm{spam}}^2$ được chia cho số tin $N$ để $J$ đọc được như "hai tâm cách nhau bao nhiêu lần phương sai trong lớp" và so được giữa train (3611 tin) với validation (774 tin); hệ số $N$ không đổi hướng $w$ tốt nhất. $J$ cũng không đổi khi nhân $w$ với một số, nên có thể cố định tử số $w^T(\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}) = 1$ và **cực tiểu loss** $w^T (S_W + \varepsilon I) w$. Nhân tử Lagrange cho nghiệm đóng

$$
w \propto (S_W + \varepsilon I)^{-1} (\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}).
$$

Code giải hệ $(S_W + \varepsilon I) w = \mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}$ bằng `np.linalg.solve`, không lặp.

**Chỉ có một chiều.** $S_B$ có hạng 1, nên bài toán trị riêng suy rộng $S_B w = \lambda S_W w$ chỉ có đúng một $\lambda$ khác 0. Tổng quát, với $C$ lớp LDA cho tối đa $C - 1$ chiều; ở đây $C = 2$ nên **chỉ 1 chiều**.

**$S_W$ suy biến, nên cần shrinkage.** $S_W$ cỡ $1000 \times 1000$ nhưng ma trận TF-IDF rất thưa: có những cặp từ luôn xuất hiện cùng nhau, cho hai cột giống hệt, nên $S_W$ không khả nghịch. Cộng $\varepsilon I$ làm $S_W + \varepsilon I$ xác định dương. Khi $\varepsilon \to 0$ thu được LDA gốc (dễ overfit), khi $\varepsilon \to \infty$ thì $w \to \mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}$ (chỉ nối hai tâm). Giá trị $\varepsilon$ được chọn trên validation trong lưới $\lbrace 0{,}01; 0{,}1; 1; 10; 100 \rbrace$, bao trùm khoảng trị riêng của $S_W$.

Shrinkage được chọn thay cho PCA → LDA vì PCA → LDA phải chọn thêm số chiều của PCA, và PCA bỏ đi các hướng phương sai nhỏ, đúng loại hướng mà mục 7 cho thấy vẫn mang tín hiệu spam. Shrinkage giữ cả 1000 chiều, chỉ có một tham số và vẫn có nghiệm đóng.

**Thang đo.** Hướng $w$ chỉ xác định tới một hằng số. Code chia $w$ để $\frac{1}{N}\sum_i z_i^2 = 1$ trên tập fit; khi đó $\sum_i z_i^2 = N$ nên cận $L \le 0{,}5 + \lambda/N$ ở mục 6.4 vẫn đúng và $\eta = 2$ vẫn an toàn. Tỉ số Fisher không phụ thuộc thang đo.

**Score.** $J(w)$ trên train (tập fit) và trên validation. Hàm trong code: lớp `LDA` và hàm `fisher_ratio` trong `src/decomposition.py`.

Ô dưới kiểm tra hướng tìm được khớp công thức đóng, so tỉ số Fisher với 1000 hướng ngẫu nhiên, và tìm các cặp từ làm $S_W$ suy biến.

```python
lda = LDA(shrinkage=1.0).fit(X_train, y_train)
difference = lda.mean_spam_ - lda.mean_ham_
w_formula = np.linalg.solve(lda.within_scatter_ + 1.0 * np.eye(D), difference)
cos = lda.direction_ @ w_formula / np.linalg.norm(lda.direction_) / np.linalg.norm(w_formula)
print(f"cos(hướng trong code, (S_W + εI)⁻¹(μ_spam − μ_ham)) = {cos:.10f}")

random_ratios = [fisher_ratio(X_train @ w, y_train)
                 for w in np.random.default_rng(0).standard_normal((1000, D))]
print(f"Tỉ số Fisher J(w) trên train: LDA = {lda.score():.2f}; 1000 hướng ngẫu nhiên: lớn nhất = {max(random_ratios):.2f}")

largest = top_eigenvectors(lda.within_scatter_, 1)[0][0]
print(f"Trị riêng của S_W: lớn nhất = {largest:.2f}, trung bình = tr(S_W)/D = {np.trace(lda.within_scatter_) / D:.2f}")

same_column = {}
for word, j in vectorizer.vocabulary_.items():
    same_column.setdefault(X_train[:, j].tobytes(), []).append(word)
groups = [group for group in same_column.values() if len(group) > 1]
print("Các nhóm từ có cột TF-IDF giống hệt nhau trên train:", groups)
for first, second in (group[:2] for group in groups):
    v = np.zeros(D)
    v[vectorizer.vocabulary_[first]], v[vectorizer.vocabulary_[second]] = 1.0, -1.0
    print(f"v = e_{first} − e_{second}: ‖S_W v‖ = {np.linalg.norm(lda.within_scatter_ @ v):.1e}")
```

```text
cos(hướng trong code, (S_W + εI)⁻¹(μ_spam − μ_ham)) = 1.0000000000
```

```text
Tỉ số Fisher J(w) trên train: LDA = 66.19; 1000 hướng ngẫu nhiên: lớn nhất = 0.57
Trị riêng của S_W: lớn nhất = 42.61, trung bình = tr(S_W)/D = 3.47
Các nhóm từ có cột TF-IDF giống hệt nhau trên train: [['2lands', 'suite342'], ['redeemed', 'un']]
v = e_2lands − e_suite342: ‖S_W v‖ = 0.0e+00
v = e_redeemed − e_un: ‖S_W v‖ = 0.0e+00
```

**Nhận xét.** Hướng trong code trùng công thức đóng (cos = 1). Tỉ số Fisher của LDA trên train là 66,19, trong khi hướng tốt nhất trong 1000 hướng ngẫu nhiên chỉ đạt 0,57: hướng ngẫu nhiên gần như không tách được hai lớp. Trị riêng lớn nhất của $S_W$ là 42,61 và trung bình là 3,47, nên lưới $\varepsilon$ từ 0,01 đến 100 đi từ "gần như không shrinkage" đến "shrinkage lớn hơn mọi trị riêng". Hai cặp từ (2lands, suite342) và (redeemed, un) có cột TF-IDF giống hệt nhau trên train, cho $S_W v = 0$ với $v \ne 0$: $S_W$ suy biến thật, nên không có shrinkage thì hệ không có nghiệm duy nhất.

### 8.1. Chọn ε trên validation

**Quy tắc (ghi trước khi chạy):** lấy $\varepsilon$ có macro-F1 validation cao nhất; nếu có giá trị kém giá trị cao nhất không quá 0,002 thì lấy $\varepsilon$ **lớn nhất** trong số đó, vì shrinkage mạnh hơn thì mô hình ổn định hơn. Hàm trong code: `run_lda_sweep`, `choose_shrinkage`. Bảng có thêm $J(w)$ trên train và trên validation để thấy overfit.

```python
lda_validation, lda_predictions = run_lda_sweep(splits)
selected["lda_shrinkage"] = choose_shrinkage(lda_validation)
names = {"shrinkage": "ε", "macro_f1": "macro-F1", "macro_f1_low": "2,5%", "macro_f1_high": "97,5%",
         "spam_recall": "recall spam", "spam_precision": "precision spam",
         "fisher_ratio_fit": "J(w) trên train", "fisher_ratio_eval": "J(w) trên validation",
         "gd_epochs": "epoch GD", "fit_seconds": "thời gian fit (giây)"}
show_table(lda_validation[list(names)].rename(columns=names))
print("ε chọn theo quy tắc:", selected["lda_shrinkage"])

pd.concat([validation, lda_validation], ignore_index=True).to_csv(RESULTS / "validation_metrics.csv", index=False)
save_json(RESULTS / "selected_k.json", selected)
```

```text
Validation lda      ε=0.01: macro-F1=0.9483
```

```text
Validation lda      ε=0.1: macro-F1=0.9516
```

```text
Validation lda      ε=1.0: macro-F1=0.9637
```

```text
Validation lda      ε=10.0: macro-F1=0.9548
```

```text
Validation lda      ε=100.0: macro-F1=0.9422
```

| ε | macro-F1 | 2,5% | 97,5% | recall spam | precision spam | J(w) trên train | J(w) trên validation | epoch GD | thời gian fit (giây) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0100 | 0.9483 | 0.9228 | 0.9700 | 0.8854 | 0.9341 | 84.2112 | 32.6064 | 2633 | 0.7903 |
| 0.1000 | 0.9516 | 0.9274 | 0.9721 | 0.8958 | 0.9348 | 82.2876 | 33.7078 | 2591 | 0.6585 |
| 1.0000 | 0.9637 | 0.9429 | 0.9813 | 0.9167 | 0.9565 | 66.1872 | 34.4947 | 2206 | 0.6033 |
| 10.0000 | 0.9548 | 0.9323 | 0.9761 | 0.9062 | 0.9355 | 36.5641 | 27.6496 | 1269 | 0.4351 |
| 100.0000 | 0.9422 | 0.9146 | 0.9656 | 0.8750 | 0.9231 | 22.9726 | 20.5706 | 837 | 0.4274 |

```text
ε chọn theo quy tắc: 1.0
```

**Nhận xét.** Khi $\varepsilon$ tăng, $J$ trên train giảm đều (84,21 → 22,97) vì hướng bị kéo dần về $\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}$, còn $J$ trên validation tăng tới 34,49 ở $\varepsilon = 1$ rồi giảm. Ở $\varepsilon = 0{,}01$, $J$ trên train gấp 2,6 lần trên validation (84,21 so với 32,61): hướng đó khớp quá sát train. Macro-F1 validation cũng cao nhất ở $\varepsilon = 1$ (0,9637); giá trị kế tiếp ($\varepsilon = 10$, 0,9548) kém 0,0089, ngoài ngưỡng 0,002, nên chọn $\varepsilon = 1$. Mỗi lần fit cả pipeline LDA chưa tới 1 giây.

### 8.2. Bốn pipeline trên validation

Bảng dưới đặt cạnh nhau bốn pipeline với tham số đã chọn ($k^*$ cho SVD/PCA, $\varepsilon^*$ cho LDA), cùng chênh lệch macro-F1 có ghép cặp giữa LDA và bản không giảm chiều.

```python
def chosen_rows(table):
    keep = ((table["method"] == "baseline")
            | ((table["method"] == "svd") & (table["k"] == selected["svd"]))
            | ((table["method"] == "pca") & (table["k"] == selected["pca"]))
            | ((table["method"] == "lda") & (table["shrinkage"] == selected["lda_shrinkage"])))
    return table.loc[keep]


compare = {"method": "pipeline", "dimensions": "số chiều", "accuracy": "accuracy",
           "spam_precision": "precision spam", "spam_recall": "recall spam", "spam_f1": "F1 spam",
           "macro_f1": "macro-F1", "fit_seconds": "thời gian fit (giây)"}
all_validation = pd.concat([validation, lda_validation], ignore_index=True)
show_table(chosen_rows(all_validation)[list(compare)].rename(columns=compare))

best_lda = list(lda_validation["shrinkage"]).index(selected["lda_shrinkage"])
show_table(pd.DataFrame([{"so sánh": "LDA − không giảm chiều",
                          **paired_difference(y_val, lda_predictions[best_lda], k_predictions[0])}])
           .rename(columns={"diff_mean": "chênh lệch TB", "diff_low": "2,5%", "diff_high": "97,5%",
                            "share_better": "tỷ lệ mẫu tốt hơn"}))
```

| pipeline | số chiều | accuracy | precision spam | recall spam | F1 spam | macro-F1 | thời gian fit (giây) |
|---|---|---|---|---|---|---|---|
| baseline | 1000 | 0.9690 | 0.9737 | 0.7708 | 0.8605 | 0.9215 | 17.2829 |
| svd | 150 | 0.9651 | 0.9600 | 0.7500 | 0.8421 | 0.9112 | 48.6986 |
| pca | 300 | 0.9651 | 0.9726 | 0.7396 | 0.8402 | 0.9103 | 157.4355 |
| lda | 1 | 0.9845 | 0.9565 | 0.9167 | 0.9362 | 0.9637 | 0.6033 |

| so sánh | chênh lệch TB | 2,5% | 97,5% | tỷ lệ mẫu tốt hơn |
|---|---|---|---|---|
| LDA − không giảm chiều | 0.0420 | 0.0178 | 0.0682 | 1.0000 |

**Nhận xét.** Trên validation, LDA một chiều đạt macro-F1 0,9637 và recall spam 0,9167, cao hơn hẳn ba pipeline còn lại. Chênh lệch ghép cặp so với bản không giảm chiều là +0,0420, khoảng 95% $[0{,}0178; 0{,}0682]$, và LDA tốt hơn ở cả 1000 mẫu bootstrap: khoảng nằm hẳn trên 0, nên khác với SVD/PCA, chênh lệch này lớn hơn mức dao động của validation. SVD (150 chiều) và PCA (300 chiều) thấp hơn bản không giảm chiều 0,010 và 0,011. Về thời gian, LDA fit mất 0,60 giây, bản không giảm chiều 17,3 giây, SVD 48,7 giây và PCA 157,4 giây.

## 9. Kết quả trên test

$$
\mathrm{model} = \mathrm{fit}(\mathrm{train} \cup \mathrm{validation}, k^*, \varepsilon^*), \qquad \mathrm{score}(\mathrm{model}, \mathrm{test}).
$$

Mọi tham số đã khóa ở mục 7–8. Bốn pipeline được fit lại trên train + validation và đánh giá test đúng một lần. Ba pipeline không giảm chiều, SVD, PCA được lưu bằng `np.savez` (các mảng số) cùng một file JSON (vocabulary) trong `outputs/models/`; LDA không được lưu. Cột "2,5%" và "97,5%" là khoảng bootstrap 95% của macro-F1 test, chỉ để đọc độ dao động, không dùng để chọn gì.

```python
test = refit_and_test(splits, selected, OUTPUT_ROOT)
save_run_config(RESULTS)
test_names = dict(compare, macro_f1_low="2,5%", macro_f1_high="97,5%")
show_table(test[list(test_names)].rename(columns=test_names))

loss_history = json.loads((RESULTS / "loss_history.json").read_text(encoding="utf-8"))
plots.plot_loss_curves(loss_history, FIGURES / "loss_curve.png")
show_figure("loss_curve.png")
for method, h in loss_history.items():
    print(f"{method:8s}: {len(h) - 1} epoch, J cuối = {h[-1]:.4f}, "
          f"J giảm sau mọi epoch: {bool(np.all(np.diff(h) <= 0))}")
```

```text
TEST baseline: accuracy=0.9780, macro-F1=0.9468
```

```text
TEST svd     : accuracy=0.9742, macro-F1=0.9365
```

```text
TEST pca     : accuracy=0.9755, macro-F1=0.9400
```

```text
TEST lda     : accuracy=0.9845, macro-F1=0.9637
```

| pipeline | số chiều | accuracy | precision spam | recall spam | F1 spam | macro-F1 | thời gian fit (giây) | 2,5% | 97,5% |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 1000 | 0.9780 | 0.9762 | 0.8454 | 0.9061 | 0.9468 | 27.5068 | 0.9201 | 0.9707 |
| svd | 150 | 0.9742 | 0.9753 | 0.8144 | 0.8876 | 0.9365 | 49.3398 | 0.9066 | 0.9622 |
| pca | 300 | 0.9755 | 0.9756 | 0.8247 | 0.8939 | 0.9400 | 104.4879 | 0.9103 | 0.9652 |
| lda | 1 | 0.9845 | 0.9670 | 0.9072 | 0.9362 | 0.9637 | 0.7059 | 0.9417 | 0.9818 |

![Kết quả cell 62, output 6](<outputs/figures/loss_curve.png>)

```text
baseline: 9765 epoch, J cuối = 0.1427, J giảm sau mọi epoch: True
svd     : 7790 epoch, J cuối = 0.1523, J giảm sau mọi epoch: True
pca     : 8686 epoch, J cuối = 0.1476, J giảm sau mọi epoch: True
lda     : 2077 epoch, J cuối = 0.0277, J giảm sau mọi epoch: True
```

**Nhận xét.** Trên test, bản không giảm chiều đạt macro-F1 0,9468; SVD với k = 150 đạt 0,9365 và PCA với k = 300 đạt 0,9400, tức thấp hơn 0,010 và 0,007. LDA một chiều đạt 0,9637, cao nhất. Thứ tự LDA > không giảm chiều > SVD/PCA giữ nguyên như trên validation, chỉ SVD và PCA đổi chỗ (validation: SVD 0,9112 nhỉnh hơn PCA 0,9103; test: PCA 0,9400 hơn SVD 0,9365). Khoảng bootstrap 95% của bốn pipeline chồng lên nhau khá nhiều (test chỉ có 97 tin spam), nên test xác nhận thứ tự chung này chứ không đo được chính xác độ lớn chênh lệch. Loss của cả bốn pipeline giảm sau mọi epoch, và GD dừng trước giới hạn 20.000 epoch; LDA chỉ cần 2077 epoch vì chỉ có 2 tham số ($\beta$ và $b$).

```python
matrices = json.loads((RESULTS / "confusion_matrices.json").read_text(encoding="utf-8"))["matrices"]
plots.plot_confusion_matrices(matrices, FIGURES / "test_confusion.png")
show_figure("test_confusion.png")
for method, ((tn, fp), (fn, tp)) in matrices.items():
    print(f"{method:8s}: bắt {tp}/{tp + fn} spam, bỏ sót {fn}; báo nhầm {fp}/{tn + fp} ham")
```

![Kết quả cell 64, output 1](<outputs/figures/test_confusion.png>)

```text
baseline: bắt 82/97 spam, bỏ sót 15; báo nhầm 2/677 ham
svd     : bắt 79/97 spam, bỏ sót 18; báo nhầm 2/677 ham
pca     : bắt 80/97 spam, bỏ sót 17; báo nhầm 2/677 ham
lda     : bắt 88/97 spam, bỏ sót 9; báo nhầm 3/677 ham
```

**Nhận xét.** Ba pipeline không giảm chiều, SVD và PCA cùng báo nhầm 2/677 tin ham; LDA báo nhầm 3. Khác biệt chính nằm ở số spam bị bỏ sót: 15/97 tin (không giảm chiều), 18 (SVD), 17 (PCA) và chỉ 9 (LDA). LDA bắt thêm 6 tin spam so với bản không giảm chiều, đổi lại 1 tin ham bị báo nhầm.

Macro-F1 test của LDA (0,963673) trùng với macro-F1 validation của nó tới 6 chữ số. Đây là trùng hợp chứ không phải lỗi: cả hai tập đều có TP = 88, TN = 674 và FP + FN = 12 (validation: 4 + 8, test: 3 + 9), nên công thức (F1 = 2TP/(2TP + FP + FN) cho mỗi lớp) cho cùng giá trị.

### 9.1. Bảng so sánh bốn phương án

Cùng một bảng cho validation (fit trên train) và test (fit lại trên train + validation). Thời gian fit gồm TF-IDF, bước giảm chiều và gradient descent.

```python
summary_rows = []
for name, table in (("validation", all_validation), ("test", test)):
    for row in chosen_rows(table).itertuples():
        summary_rows.append({"tập": name, "pipeline": row.method, "số chiều": row.dimensions,
                             "accuracy": row.accuracy, "precision spam": row.spam_precision,
                             "recall spam": row.spam_recall, "F1 spam": row.spam_f1,
                             "macro-F1": row.macro_f1, "thời gian fit (giây)": row.fit_seconds})
show_table(pd.DataFrame(summary_rows))
```

| tập | pipeline | số chiều | accuracy | precision spam | recall spam | F1 spam | macro-F1 | thời gian fit (giây) |
|---|---|---|---|---|---|---|---|---|
| validation | baseline | 1000 | 0.9690 | 0.9737 | 0.7708 | 0.8605 | 0.9215 | 17.2829 |
| validation | svd | 150 | 0.9651 | 0.9600 | 0.7500 | 0.8421 | 0.9112 | 48.6986 |
| validation | pca | 300 | 0.9651 | 0.9726 | 0.7396 | 0.8402 | 0.9103 | 157.4355 |
| validation | lda | 1 | 0.9845 | 0.9565 | 0.9167 | 0.9362 | 0.9637 | 0.6033 |
| test | baseline | 1000 | 0.9780 | 0.9762 | 0.8454 | 0.9061 | 0.9468 | 27.5068 |
| test | svd | 150 | 0.9742 | 0.9753 | 0.8144 | 0.8876 | 0.9365 | 49.3398 |
| test | pca | 300 | 0.9755 | 0.9756 | 0.8247 | 0.8939 | 0.9400 | 104.4879 |
| test | lda | 1 | 0.9845 | 0.9670 | 0.9072 | 0.9362 | 0.9637 | 0.7059 |

### 9.2. Ưu và nhược điểm của SVD/PCA so với LDA

| Tiêu chí | SVD / PCA | LDA (Fisher, có shrinkage) |
|---|---|---|
| Dùng nhãn | Không. Chỉ cần $X$, nên fit được cả trên tin chưa gán nhãn. | Có. Cần $y$ để tính $\mu_{\mathrm{ham}}$, $\mu_{\mathrm{spam}}$ và $S_W$. |
| Mục tiêu | Giữ nhiều năng lượng (SVD) hoặc phương sai (PCA) nhất, tức loss tái tạo nhỏ nhất. Không quan tâm hai lớp có tách nhau không. | Làm hai tâm lớp cách xa nhau nhất so với độ phân tán trong lớp (tỉ số Fisher $J$). Không quan tâm tái tạo $X$. |
| Số chiều tối đa | Đến hạng của $X$ (tối đa 1000); đồ án chọn 150 (SVD) và 300 (PCA). | $C - 1 = 1$ với hai lớp. Muốn thêm chiều cũng không có. |
| Rủi ro overfit | Bước giảm chiều không nhìn nhãn nên không thể khớp theo nhãn của train; overfit nếu có nằm ở Logistic Regression phía sau. | Cao khi $\varepsilon$ nhỏ: với $\varepsilon = 0{,}01$, $J$ trên train là 84,21 nhưng trên validation chỉ 32,61. Với $\varepsilon = 1$ khoảng cách hẹp lại (66,19 so với 34,49). Phải chọn $\varepsilon$ trên validation. |
| Giả định | Hướng nhiều năng lượng/phương sai là hướng quan trọng. Trên dữ liệu này giả định chỉ đúng một phần: 13,6% năng lượng nhỏ nhất bị bỏ ở k = 500 vẫn chứa phần chênh lệch 0,011 macro-F1 so với bản không giảm chiều (mục 7.3). | Hướng Fisher là tối ưu khi hai lớp có phân phối chuẩn với cùng ma trận hiệp phương sai. TF-IDF thưa và không âm nên không chuẩn; LDA vẫn tốt ở đây, nhưng đó là kết quả đo được, không phải điều được đảm bảo. |
| Chi phí tính toán | Orthogonal iteration cần hàng nghìn vòng vì phổ giảm chậm (1843 vòng với SVD $k = 150$, 3886 vòng với PCA $k = 300$). Fit cả pipeline trên validation: 48,7 giây (SVD, $k = 150$) và 157,4 giây (PCA, $k = 300$). | Tính $S_W$ rồi giải một hệ $1000 \times 1000$, không lặp. Fit cả pipeline: 0,60 giây. |
| Ma trận thưa, vocabulary lớn | SVD chỉ cần các tích $X Q$ và $X^T (X Q)$, nên làm được trực tiếp trên ma trận thưa và với vocabulary lớn. PCA phải trừ mean, làm $X$ thành ma trận dày đặc. | $S_W$ là ma trận $D \times D$ dày đặc dù $X$ thưa. Với $D = 1000$ là 1 triệu số; nếu vocabulary có 50.000 từ thì cần $2{,}5 \cdot 10^9$ số, không còn khả thi. |
| Diễn giải | Mỗi thành phần $v_j$ trộn cả 1000 từ với dấu âm và dương, phải đọc các từ có hệ số lớn nhất mới đoán được nghĩa. | Chỉ một vector $w$, mỗi từ một trọng số: từ có trọng số dương lớn kéo tin về phía spam. Dễ đọc hơn, nhưng $w$ thay đổi theo $\varepsilon$. |
| Macro-F1 test | 0,9365 (SVD), 0,9400 (PCA) | 0,9637 |

Code trong đồ án dùng ma trận dày đặc của NumPy cho cả ba phương pháp, vì $3611 \times 1000$ đủ nhỏ; dòng "ma trận thưa" nói về khả năng mở rộng, không phải điều đã đo trong đồ án.

**Tóm lại.** SVD/PCA hợp khi chưa có nhãn, khi cần nhiều chiều (nén dữ liệu, vẽ hình, làm đặc trưng chung cho nhiều bài toán) hoặc khi vocabulary lớn. LDA hợp khi đã có nhãn và mục tiêu chỉ là phân loại ít lớp: trên dữ liệu này một chiều LDA vượt cả 1000 chiều TF-IDF, nhưng phải chọn shrinkage cẩn thận và không mở rộng được ra nhiều chiều.

**Chiếu ngẫu nhiên.** Đồ án không làm pipeline riêng cho cách này, nhưng hai ô kiểm tra trong notebook cho thấy hướng ngẫu nhiên kém xa: ở mục 4, 100 hướng ngẫu nhiên có loss tái tạo 3232,5 so với 2043,3 của SVD; ở mục 8, hướng tốt nhất trong 1000 hướng ngẫu nhiên có $J$ = 0,57 trên train, so với 66,19 của LDA.

### 9.3. Dùng mô hình đã lưu

Thử hai tin nhắn mới bằng mô hình đã lưu. Các mô hình được load lại từ file, không fit lại:

```python
rows = []
for method in SAVED_METHODS:
    model = load_pipeline(OUTPUT_ROOT / "models" / method)
    rows += [{"pipeline": method, **predict_message(model, text)} for text in DEMO_MESSAGES]
show_table(pd.DataFrame(rows))
```

| pipeline | text | prediction | spam_probability |
|---|---|---|---|
| baseline | Can we meet at the library tomorrow? | ham | 0.0148 |
| baseline | Congratulations! You have won a free prize. Call now to claim your cash reward! | spam | 0.9696 |
| svd | Can we meet at the library tomorrow? | ham | 0.0140 |
| svd | Congratulations! You have won a free prize. Call now to claim your cash reward! | spam | 0.9848 |
| pca | Can we meet at the library tomorrow? | ham | 0.0138 |
| pca | Congratulations! You have won a free prize. Call now to claim your cash reward! | spam | 0.9744 |

**Nhận xét.** Cả ba mô hình đã lưu đều phân loại đúng hai tin (LDA không được lưu nên không có ở đây). Đây chỉ là minh họa cách dùng mô hình đã lưu; đánh giá chính là bảng test ở trên.

### Tự gõ tin nhắn để thử mô hình

Tin nhắn gõ vào được xử lý giống hệt một tin trong tập test: đổi thành vector TF-IDF $x$ ($1 \times 1000$, dùng vocabulary và idf đã lưu), rồi mỗi pipeline tính

$$
p = \sigma(x w + b) \quad (\mathrm{baseline}), \qquad
p = \sigma(x V_k w + b) \quad (\mathrm{SVD}), \qquad
p = \sigma((x - \mu) V_k w + b) \quad (\mathrm{PCA}),
$$

với $V_k$, $\mu$, $w$, $b$ lấy từ model đã lưu ở trên (học trên train + validation; mỗi pipeline có tham số riêng, $\mu$ chỉ có ở PCA). Báo spam nếu $p \ge 0{,}5$, giống mục 6.5.

**Cách dùng.** Chạy các ô phía trên trước để có model trong `outputs/models/`. Chạy ô dưới, gõ một tin nhắn tiếng Anh rồi nhấn Enter; gõ tiếp để thử tin khác, bỏ trống rồi nhấn Enter để dừng. Khi notebook chạy tự động bằng script (không gõ được), ô dùng ba tin mẫu; output lưu bên dưới là từ lần chạy đó.

```python
models = {method: load_pipeline(OUTPUT_ROOT / "models" / method) for method in SAVED_METHODS}
samples = iter(["WINNER! You have been selected to receive a £500 prize. Text CLAIM to 87121 now",
                "Hey, are you free tonight? Call me when you finish work",
                "URGENT! Your account will be suspended. Click the link to verify your details"])

while True:
    try:
        text = input("Gõ tin nhắn (bỏ trống rồi nhấn Enter để dừng): ")
    except (EOFError, NotImplementedError):
        text = next(samples, "")
        if text:
            print("Tin mẫu:", text)
    except KeyboardInterrupt:
        break
    if not text.strip():
        break
    for method, model in models.items():
        result = predict_message(model, text)
        print(f"{method:8s}: {result['prediction']}, P(spam) = {result['spam_probability']:.4f}")
```

```text
Tin mẫu: WINNER! You have been selected to receive a £500 prize. Text CLAIM to 87121 now
baseline: spam, P(spam) = 0.9100
svd     : spam, P(spam) = 0.8899
pca     : spam, P(spam) = 0.9025
Tin mẫu: Hey, are you free tonight? Call me when you finish work
baseline: ham, P(spam) = 0.0751
svd     : ham, P(spam) = 0.1024
pca     : ham, P(spam) = 0.0861
Tin mẫu: URGENT! Your account will be suspended. Click the link to verify your details
baseline: ham, P(spam) = 0.3321
svd     : ham, P(spam) = 0.3421
pca     : ham, P(spam) = 0.3048
```

**Nhận xét.** Ba mô hình nhận đúng tin thứ nhất là spam ($P$(spam) từ 0,89 đến 0,91) và tin thứ hai là ham (dưới 0,11). Tin thứ ba là tin lừa đảo kiểu "khóa tài khoản", nhưng cả ba đều cho là ham với $P$(spam) chỉ 0,30–0,34. Kiểm tra riêng cho thấy *suspended*, *click*, *verify* không nằm trong vocabulary 1000 từ (*suspended* không xuất hiện lần nào trong train), nên mô hình chỉ còn thấy *urgent*, *account*, *link* cùng các từ phổ biến như *will*, *be*, *the* vốn hay gặp trong tin ham. Đây là giới hạn của dữ liệu: spam trong tập này chủ yếu là quảng cáo và trúng thưởng.

## 10. Đối chiếu với scikit-learn

Mục này chỉ để kiểm tra code tự cài; mô hình chính không dùng scikit-learn. Mọi phép so dùng cùng `X_train` (TF-IDF của train), cùng $k^*$ và cùng $\varepsilon^*$ đã chọn, và chỉ đo trên validation.

Các tiêu chí:

- **Giá trị suy biến / phương sai giải thích:** sai số tương đối $\vert \sigma_j - \sigma_j' \vert / \sigma_j'$, lấy lớn nhất theo $j$.
- **Độ trùng của không gian con:** không so từng vector vì dấu (hoặc cách xoay trong nhóm trị riêng gần bằng nhau) có thể khác. Thay vào đó, so hai phép chiếu $P = V_k V_k^T$ và $P' = V_k' V_k'^T$:

$$
\Vert P - P' \Vert_F^2 = 2 \sum_{i=1}^{k} \sin^2 \theta_i ,
$$

với $\theta_i$ là các góc chính giữa hai không gian con. Bằng 0 khi hai không gian con trùng nhau.
- **Loss tái tạo** $\Vert X \Vert_F^2 - \Vert X V_k \Vert_F^2$ của từng lời giải.
- **Thời gian:** mỗi cách fit 3 lần trên cùng máy, báo lần nhanh nhất và trung bình.
- **Macro-F1 validation:** đưa đặc trưng của từng lời giải vào **cùng** Logistic Regression tự cài.
- **LDA:** cosin giữa hai hướng chiếu và macro-F1.

```python
import sklearn
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.decomposition import TruncatedSVD as SklearnSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

print("scikit-learn", sklearn.__version__)


def timed(fit, repeats=3):
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        model = fit()
        seconds.append(time.perf_counter() - start)
    return model, seconds


def projector_gap(rows_a, rows_b):
    return np.linalg.norm(rows_a.T @ rows_a - rows_b.T @ rows_b)


def kept_energy(X, rows):
    return np.sum((X @ rows.T) ** 2)


def validation_f1(Z_train, Z_val):
    return LogisticRegressionGD().fit(Z_train, y_train).score(Z_val, y_val)["macro_f1"]
```

```text
scikit-learn 1.9.1
```

### 10.1. SVD: tự cài, `TruncatedSVD(algorithm="arpack")` và `TruncatedSVD(algorithm="randomized")`

Mốc so sánh là ARPACK (phương pháp Lanczos, lặp đến khi hội tụ theo sai số rất nhỏ).

```python
k = selected["svd"]
ours, our_seconds = timed(lambda: TruncatedSVD(k).fit(X_train))
arpack, arpack_seconds = timed(lambda: SklearnSVD(k, algorithm="arpack").fit(X_train))
randomized, randomized_seconds = timed(lambda: SklearnSVD(k, algorithm="randomized", random_state=42).fit(X_train))

total = np.sum(X_train ** 2)
rows = []
for name, model, seconds in (("tự cài", ours, our_seconds), ("sklearn arpack", arpack, arpack_seconds),
                             ("sklearn randomized", randomized, randomized_seconds)):
    sigma = model.singular_values_
    rows.append({"SVD, k = " + str(k): name,
                 "sai số tương đối σ (lớn nhất)": np.max(np.abs(sigma - arpack.singular_values_) / arpack.singular_values_),
                 "sai số tương đối σ_k": abs(sigma[-1] - arpack.singular_values_[-1]) / arpack.singular_values_[-1],
                 "‖P − P_arpack‖_F": projector_gap(model.components_, arpack.components_),
                 "loss tái tạo": total - kept_energy(X_train, model.components_),
                 "macro-F1 validation": validation_f1(X_train @ model.components_.T, X_val @ model.components_.T),
                 "thời gian nhanh nhất (giây)": min(seconds), "thời gian TB (giây)": np.mean(seconds)})
show_table(pd.DataFrame(rows), digits=6)
```

| SVD, k = 150 | sai số tương đối σ (lớn nhất) | sai số tương đối σ_k | ‖P − P_arpack‖_F | loss tái tạo | macro-F1 validation | thời gian nhanh nhất (giây) | thời gian TB (giây) |
|---|---|---|---|---|---|---|---|
| tự cài | 0.000078 | 0.000000 | 0.000028 | 1689.736046 | 0.911249 | 29.001794 | 29.336139 |
| sklearn arpack | 0.000000 | 0.000000 | 0.000000 | 1689.736046 | 0.911249 | 1.069713 | 1.117179 |
| sklearn randomized | 0.038115 | 0.038115 | 3.985148 | 1698.012940 | 0.910329 | 0.234674 | 0.238543 |

**Nhận xét.** Code tự cài và ARPACK cho cùng không gian con ($\Vert P - P' \Vert_F = 2{,}8 \cdot 10^{-5}$), cùng loss tái tạo 1689,736 và cùng macro-F1 0,9112; sai số tương đối lớn nhất của $\sigma$ là $7{,}8 \cdot 10^{-5}$, còn ở $\sigma_k$ thì bằng 0 tới 6 chữ số. Randomized lệch rõ hơn: $\sigma$ lệch 3,8%, $\Vert P - P' \Vert_F = 3{,}99$ (lớn nhất có thể là $\sqrt{2k} \approx 17{,}3$), loss lớn hơn 0,5%, nhưng macro-F1 chỉ kém 0,0009. Về tốc độ, code tự cài mất 29,0 giây, ARPACK 1,07 giây và randomized 0,23 giây.

### 10.2. PCA: tự cài và `PCA(svd_solver="full")`

`svd_solver="full"` tính SVD đầy đủ của $X_c$ bằng LAPACK, nên dùng làm mốc chính xác.

```python
k = selected["pca"]
ours_pca, our_pca_seconds = timed(lambda: PCA(k).fit(X_train))
full_pca, full_seconds = timed(lambda: SklearnPCA(k, svd_solver="full").fit(X_train))

X_c = X_train - X_train.mean(axis=0)
X_val_c = X_val - X_train.mean(axis=0)
total_c = np.sum(X_c ** 2)
rows = []
for name, model, seconds in (("tự cài", ours_pca, our_pca_seconds), ("sklearn full", full_pca, full_seconds)):
    variance = model.explained_variance_
    rows.append({"PCA, k = " + str(k): name,
                 "sai số tương đối phương sai (lớn nhất)": np.max(np.abs(variance - full_pca.explained_variance_) / full_pca.explained_variance_),
                 "tỷ lệ phương sai giữ lại": variance.sum() * (N - 1) / total_c,
                 "‖P − P_full‖_F": projector_gap(model.components_, full_pca.components_),
                 "loss tái tạo": total_c - kept_energy(X_c, model.components_),
                 "macro-F1 validation": validation_f1(X_c @ model.components_.T, X_val_c @ model.components_.T),
                 "thời gian nhanh nhất (giây)": min(seconds), "thời gian TB (giây)": np.mean(seconds)})
show_table(pd.DataFrame(rows), digits=6)
print(f"‖μ_tự cài − μ_sklearn‖ = {np.linalg.norm(ours_pca.mean_ - full_pca.mean_):.1e}")
```

| PCA, k = 300 | sai số tương đối phương sai (lớn nhất) | tỷ lệ phương sai giữ lại | ‖P − P_full‖_F | loss tái tạo | macro-F1 validation | thời gian nhanh nhất (giây) | thời gian TB (giây) |
|---|---|---|---|---|---|---|---|
| tự cài | 0.000045 | 0.711452 | 0.000151 | 1006.405667 | 0.910329 | 89.846519 | 89.871123 |
| sklearn full | 0.000000 | 0.711452 | 0.000000 | 1006.405667 | 0.910329 | 0.456337 | 0.475646 |

```text
‖μ_tự cài − μ_sklearn‖ = 0.0e+00
```

**Nhận xét.** Với PCA $k = 300$, code tự cài và `PCA(svd_solver="full")` có cùng mean, cùng tỷ lệ phương sai giữ lại 0,7115, cùng loss tái tạo 1006,406 và cùng macro-F1 0,9103. Không gian con lệch $1{,}5 \cdot 10^{-4}$ và phương sai lệch tương đối nhiều nhất $4{,}5 \cdot 10^{-5}$. Code tự cài mất 89,8 giây, còn scikit-learn 0,46 giây.

### 10.3. LDA: tự cài và `LinearDiscriminantAnalysis`

scikit-learn dùng ma trận hiệp phương sai trong lớp $\Sigma = S_W / N$ và shrinkage dạng $(1 - \alpha)\Sigma + \alpha \frac{\mathrm{tr}(\Sigma)}{D} I$. Hướng của nó tỉ lệ với $\big(S_W + \frac{\alpha}{1 - \alpha}\frac{\mathrm{tr}(S_W)}{D} I\big)^{-1}(\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}})$, nên cùng hướng với code tự cài khi

$$
\alpha = \frac{\varepsilon}{\varepsilon + \mathrm{tr}(S_W)/D}.
$$

Code tự cài được so với `solver="lsqr"` dùng đúng $\alpha$ này, và với `solver="svd"` mặc định (không shrinkage).

```python
epsilon = selected["lda_shrinkage"]
ours_lda, our_lda_seconds = timed(lambda: LDA(epsilon).fit(X_train, y_train))
alpha = epsilon / (epsilon + np.trace(ours_lda.within_scatter_) / D)
lsqr, lsqr_seconds = timed(lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage=alpha).fit(X_train, y_train))
plain, plain_seconds = timed(lambda: LinearDiscriminantAnalysis(solver="svd").fit(X_train, y_train))
print(f"ε = {epsilon:g} tương ứng shrinkage α = ε / (ε + tr(S_W)/D) = {alpha:.6f} của sklearn")


def scaled(w):
    return w / np.sqrt(np.mean((X_train @ w) ** 2))


rows = []
for name, w, seconds in (("tự cài", ours_lda.direction_, our_lda_seconds),
                         ("sklearn lsqr, cùng shrinkage", lsqr.coef_.ravel(), lsqr_seconds),
                         ("sklearn svd, không shrinkage", plain.coef_.ravel(), plain_seconds)):
    w = scaled(w)
    rows.append({"LDA": name,
                 "cos với hướng tự cài": w @ ours_lda.direction_ / np.linalg.norm(w) / np.linalg.norm(ours_lda.direction_),
                 "J(w) trên train": fisher_ratio(X_train @ w, y_train),
                 "macro-F1 validation": validation_f1((X_train @ w)[:, None], (X_val @ w)[:, None]),
                 "thời gian nhanh nhất (giây)": min(seconds), "thời gian TB (giây)": np.mean(seconds)})
show_table(pd.DataFrame(rows), digits=6)
```

```text
ε = 1 tương ứng shrinkage α = ε / (ε + tr(S_W)/D) = 0.223804 của sklearn
```

| LDA | cos với hướng tự cài | J(w) trên train | macro-F1 validation | thời gian nhanh nhất (giây) | thời gian TB (giây) |
|---|---|---|---|---|---|
| tự cài | 1.000000 | 66.187229 | 0.963673 | 0.063018 | 0.065179 |
| sklearn lsqr, cùng shrinkage | 1.000000 | 66.187229 | 0.963673 | 0.219251 | 0.224783 |
| sklearn svd, không shrinkage | 0.816558 | 84.279834 | 0.948300 | 0.552305 | 0.566785 |

**Nhận xét.** Với cùng shrinkage ($\alpha = 0{,}2238$), `solver="lsqr"` cho đúng hướng của code tự cài (cos = 1), cùng $J$ = 66,19 trên train và cùng macro-F1 0,9637. `solver="svd"` không có shrinkage cho hướng lệch đáng kể (cos = 0,817), $J$ trên train cao hơn (84,28) nhưng macro-F1 thấp hơn (0,9483), gần đúng như $\varepsilon = 0{,}01$ ở mục 8.1 ($J$ = 84,21, macro-F1 0,9483). Code tự cài nhanh nhất: 0,063 giây, so với 0,22 giây (`lsqr`) và 0,55 giây (`svd`).

### 10.4. Giải thích các chênh lệch

- **Code tự cài gần khớp ARPACK và LAPACK nhưng không khớp tuyệt đối.** Code dừng khi các Rayleigh quotient đổi ít hơn $10^{-8} \lambda_1$ giữa hai vòng; đó là mức thay đổi, không phải sai số thật. Trong orthogonal iteration, vector $v_j$ tách khỏi $v_{j+1}$ với tốc độ phụ thuộc tỉ số $\lambda_{j+1}/\lambda_j$, nên khi hai giá trị kỳ dị gần bằng nhau, hai vector tương ứng vẫn còn xoay lẫn vào nhau lúc dừng. Kiểm tra riêng (ngoài notebook) cho thấy sai số lớn nhất của SVD rơi đúng vào cặp $\sigma_{143}$, $\sigma_{144}$, hai giá trị chỉ cách nhau 0,02%, với hai sai số gần bằng nhau ($7{,}81 \cdot 10^{-5}$ và $7{,}77 \cdot 10^{-5}$). Phép xoay đó nằm bên trong không gian con, nên tổng năng lượng, loss tái tạo và macro-F1 vẫn trùng với scikit-learn, còn phép chiếu $P$ chỉ lệch $2{,}8 \cdot 10^{-5}$. PCA cho kết quả cùng kiểu: phương sai lệch tương đối nhiều nhất $4{,}5 \cdot 10^{-5}$ nhưng loss và macro-F1 trùng.
- **Randomized lệch nhiều hơn.** Mặc định `TruncatedSVD(algorithm="randomized")` dùng `n_iter=5` và `n_oversamples=10`: chiếu $X$ lên $k + 10$ hướng ngẫu nhiên, nhân thêm 5 lần với $X X^T$ rồi dừng, không kiểm tra hội tụ. Mỗi lần nhân, phần lẫn vào từ các hướng ngoài top-$k$ chỉ nhỏ đi theo tỉ số giữa các giá trị kỳ dị ngoài và trong top-$k$, mà với phổ giảm chậm thì tỉ số này gần 1, nên 5 vòng chưa đủ. Các hướng lẫn vào có $\sigma$ gần bằng các hướng đúng, nên loss chỉ tăng 0,5% và macro-F1 gần như không đổi.
- **Code tự cài chậm hơn.** Orthogonal iteration mỗi vòng chỉ tiến theo tỉ số $\lambda_{k+1}/\lambda_k$, rất gần 1 với phổ này, nên cần 1843 vòng cho SVD $k = 150$, mỗi vòng một tích $(X^T X) Q$ và một phân rã QR. ARPACK dùng phương pháp Lanczos: không gian Krylov giữ lại thông tin của mọi bước trước, nên hội tụ nhanh hơn nhiều khi các trị riêng sát nhau. `PCA(svd_solver="full")` gọi LAPACK tính SVD đầy đủ bằng thuật toán trực tiếp, thời gian không phụ thuộc khoảng cách giữa các trị riêng, và ma trận $3611 \times 1000$ đủ nhỏ để làm trong chưa tới 1 giây. Randomized nhanh nhất vì chỉ có vài phép nhân ma trận. Code tự cài ưu tiên dễ hiểu và kiểm chứng được, không ưu tiên tốc độ.
- **LDA.** Code tự cài và `lsqr` cùng giải $(S_W + \varepsilon I) w = \mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}$ với cùng mức shrinkage sau khi đổi $\alpha$ sang $\varepsilon$, nên cùng hướng. Code tự cài nhanh hơn vì dùng `np.linalg.solve` (phân rã LU) cho hệ vuông, còn `lsqr` gọi `scipy.linalg.lstsq` (dựa trên SVD) và tính thêm ma trận hiệp phương sai của từng lớp. `solver="svd"` không có shrinkage, chỉ bỏ các hướng mà phương sai trong lớp gần bằng 0, nên giống $\varepsilon$ rất nhỏ: $J$ trên train cao hơn nhưng macro-F1 validation thấp hơn, đúng hiện tượng overfit ở mục 8.1.

## 11. Kết luận

```python
base = test.set_index("method").loc["baseline", "macro_f1"]
show_table(pd.DataFrame([
    {"Pipeline": row.method, "Số chiều": row.dimensions, "Macro-F1 test": row.macro_f1,
     "Chênh lệch so với không giảm chiều": row.macro_f1 - base}
    for row in test.itertuples()
]))
```

| Pipeline | Số chiều | Macro-F1 test | Chênh lệch so với không giảm chiều |
|---|---|---|---|
| baseline | 1000 | 0.9468 | 0.0000 |
| svd | 150 | 0.9365 | -0.0103 |
| pca | 300 | 0.9400 | -0.0068 |
| lda | 1 | 0.9637 | 0.0169 |

Bảng trên là macro-F1 test của bốn pipeline. Những điều rút ra:

1. Pipeline TF-IDF → SVD/PCA → Logistic Regression được tự cài bằng NumPy. Mỗi bước đi theo mô hình → loss → tối ưu → score, và kết quả khớp scikit-learn (mục 10).
2. $k$ được chọn trên validation bằng quy tắc ghi trước: SVD $k = 150$, PCA $k = 300$. Macro-F1 bão hòa từ khoảng $k = 150$ dù score SVD/PCA vẫn tăng, và bootstrap cho thấy các $k$ từ 100 trở lên không khác nhau chắc chắn.
3. Trên test, SVD (150 chiều) đạt 0,9365 và PCA (300 chiều) đạt 0,9400, thấp hơn bản không giảm chiều (0,9468) 0,010 và 0,007, đổi lại số chiều giảm 6,7 và 3,3 lần.
4. LDA dùng nhãn, chỉ một chiều, đạt 0,9637 trên test, cao nhất trong bốn pipeline; đổi lại phải chọn shrinkage cẩn thận vì $\varepsilon$ nhỏ thì overfit.
5. Công thức TF-IDF (tf logarit, idf làm trơn, chuẩn hóa L2) được giữ vì không biến thể nào tốt hơn rõ rệt trên validation, cả khi có và không có SVD.
6. Hạn chế: validation và test chỉ có 96 và 97 tin spam nên khoảng tin cậy rộng; SVD/PCA tự cài chậm hơn scikit-learn từ 27 đến gần 200 lần; mô hình bỏ sót kiểu spam ít gặp trong train (tin thứ ba ở ô tự gõ).

## 12. Tài liệu tham khảo

- T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. ACM DocEng. Dữ liệu: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- C. D. Manning, P. Raghavan, H. Schütze (2008). *Introduction to Information Retrieval*, chương 6 (TF-IDF, các biến thể tf và idf) và chương 18 (SVD, xấp xỉ hạng thấp).
- G. Salton, C. Buckley (1988). *Term-weighting approaches in automatic text retrieval*. Information Processing & Management 24(5).
- S. E. Robertson, K. Spärck Jones (1976). *Relevance weighting of search terms*. JASIS 27(3) (idf xác suất).
- L. N. Trefethen, D. Bau (1997). *Numerical Linear Algebra*, SIAM: SVD, QR và lặp trực giao.
- C. Eckart, G. Young (1936). *The approximation of one matrix by another of lower rank*. Psychometrika 1(3).
- R. A. Fisher (1936). *The use of multiple measurements in taxonomic problems*. Annals of Eugenics 7(2).
- C. M. Bishop (2006). *Pattern Recognition and Machine Learning*, mục 4.1.4 (Fisher LDA), mục 4.3 (Logistic Regression) và chương 12 (PCA).
- B. Efron, R. J. Tibshirani (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- N. Halko, P.-G. Martinsson, J. A. Tropp (2011). *Finding structure with randomness*. SIAM Review 53(2) (SVD ngẫu nhiên, `algorithm="randomized"`).
- R. B. Lehoucq, D. C. Sorensen, C. Yang (1998). *ARPACK Users' Guide*. SIAM (`algorithm="arpack"`).
- F. Pedregosa và cộng sự (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12.
