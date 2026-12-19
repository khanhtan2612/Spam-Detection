# Phát hiện SMS spam bằng SVD và PCA

Đồ án môn Toán cho Khoa học Máy tính. Project so sánh **TF-IDF + Logistic Regression** với hai cách giảm chiều không dùng nhãn trước khi phân loại, **SVD** và **PCA**, và một cách giảm chiều có dùng nhãn, **LDA** của Fisher. Mọi thuật toán (TF-IDF, SVD, PCA, LDA, Logistic Regression, các độ đo, bootstrap) đều được **tự cài bằng NumPy**. pandas chỉ dùng để đọc và ghi bảng, matplotlib chỉ dùng để vẽ. scikit-learn chỉ dùng để **đối chiếu** ở mục 10 của notebook và trong tests, không nằm trong mô hình.

## 1. Bắt đầu từ đâu?

| Muốn xem | Mở file |
|---|---|
| Cơ sở toán học: định nghĩa, định lý, chứng minh, công thức (1)–(49) và bảng tra công thức → code | [script.md](script.md) |
| Bài làm chính: công thức → code → kết quả → nhận xét | [svd_pca_spam.ipynb](svd_pca_spam.ipynb) |
| Bản đã chạy, đọc được không cần Jupyter | [KET_QUA_MO_HINH.md](KET_QUA_MO_HINH.md) |
| Mỗi file và mỗi hàm làm gì | [GIAI_THICH_CODE.md](GIAI_THICH_CODE.md) |
| Kịch bản thuyết trình 8–10 phút | [outputs/KICH_BAN_THUYET_TRINH_SVD_PCA.md](outputs/KICH_BAN_THUYET_TRINH_SVD_PCA.md) |

Thứ tự đọc gợi ý: đọc [script.md](script.md) để nắm phần toán, rồi đọc notebook (hoặc KET_QUA_MO_HINH.md) để xem từng công thức được cài và kiểm chứng ra sao. Khi cần sửa code, dùng bảng tra ở cuối script.md cùng với GIAI_THICH_CODE.md.

## 2. Bài toán và mạch trình bày

Input là một tin nhắn SMS tiếng Anh. Output là nhãn `ham` (tin thường) hoặc `spam` (tin rác), kèm xác suất P(spam).

```text
SMS → TF-IDF (1000 chiều) ─┬──────────────────→ Logistic Regression   (không giảm chiều)
                           ├─ SVD (k chiều) ──→ Logistic Regression
                           ├─ PCA (k chiều) ──→ Logistic Regression
                           └─ LDA (1 chiều) ──→ Logistic Regression
```

Mọi bước học đều đi theo cùng một mạch **mô hình → loss → tối ưu → score**:

| | Mô hình | Loss | Tối ưu | Score |
|---|---|---|---|---|
| SVD / PCA | $X \approx X_k = Z V_k^T$ | $\Vert X - X_k \Vert_F^2 = \sum_{j \gt k} \sigma_j^2$ | orthogonal iteration (nhân ma trận + QR) | tỷ lệ năng lượng (SVD) / phương sai (PCA) giữ lại |
| LDA | $z = w^T x$ (1 chiều) | $w^T (S_W + \varepsilon I) w$ với $w^T(\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}) = 1$ | nghiệm đóng (giải một hệ tuyến tính) | tỉ số Fisher |
| Logistic Regression | $p = \sigma(Xw + b)$ | cross-entropy + $\frac{\lambda}{2N}\Vert w \Vert^2$ | gradient descent | accuracy, precision, recall, F1, macro-F1 |

Phần Logistic Regression đi đủ 5 bước, mỗi bước là một hoặc hai hàm trong [src/logistic.py](src/logistic.py): mô hình (`sigmoid`, `predict_proba`) → loss (`loss`) → gradient (`gradient`, có gradient check) → tối ưu bằng gradient descent (`fit`) → dự đoán và score (`predict`, `score`).

## 3. Dữ liệu

Dữ liệu lấy từ [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) của Tiago Almeida và José María Gómez Hidalgo, giấy phép **CC BY 4.0**. Repository không chứa dataset.

- Đọc **5.574** dòng, bỏ **415** tin trùng nội dung, còn **5.159** tin: 4.517 ham và 642 spam (12,4%).
- `stratified_split(df, (0.7, 0.15, 0.15), seed=42)` chia theo từng lớp thành **3.611 train / 774 validation / 774 test**. Tỷ lệ spam của ba tập lần lượt là 12,4% / 12,4% / 12,5% (validation có 96 spam, test có 97 spam).
- Train dùng để học vocabulary, idf, $V_k$, $\mu$, $S_W$, $w$, $b$. Validation dùng để chọn k của SVD/PCA, chọn shrinkage $\varepsilon$ của LDA và so các biến thể TF-IDF. Test chỉ được dùng **một lần** sau khi đã khóa mọi tham số và fit lại trên train + validation.

## 4. Kết quả

**Chọn k trên validation** (fit riêng từng k trên 3.611 tin train). Quy tắc ghi trước khi chạy: lấy k có macro-F1 cao nhất; các k kém giá trị cao nhất không quá 0,002 thì lấy k nhỏ nhất. Khoảng 95% là bootstrap 1.000 lần trên 774 tin validation, giữ nguyên dự đoán.

| k | 10 | 20 | 50 | 100 | 150 | 200 | 300 | 400 | 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro-F1 SVD | 0,8349 | 0,8547 | 0,8759 | 0,9065 | **0,9112** | 0,9037 | 0,9103 | 0,9103 | 0,9103 |
| Macro-F1 PCA | 0,8441 | 0,8503 | 0,8759 | 0,9027 | 0,9075 | 0,9037 | **0,9103** | 0,9103 | 0,9103 |
| Năng lượng giữ lại (SVD) | 10,6% | 16,2% | 28,9% | 43,1% | 52,9% | 60,6% | 71,9% | 80,2% | 86,4% |
| Phương sai giữ lại (PCA) | 8,2% | 13,9% | 26,9% | 41,5% | 51,6% | 59,4% | 71,1% | 79,6% | 86,0% |
| Thời gian fit SVD (giây) | 2,4 | 3,0 | 10,2 | 47,5 | 48,7 | 59,9 | 132,1 | 153,5 | 156,5 |
| Thời gian fit PCA (giây) | 1,4 | 1,8 | 4,8 | 26,9 | 54,3 | 69,1 | 157,4 | 174,3 | 315,2 |

Bản không giảm chiều (1.000 chiều) đạt 0,9215 trên validation. Theo quy tắc, **SVD chọn k = 150** và **PCA chọn k = 300** (PCA ở k = 150 kém giá trị cao nhất 0,0028, vượt ngưỡng 0,002). Không k nào rơi vào biên của lưới. Lý do chi tiết nằm ở notebook mục 7.3: macro-F1 đã bão hòa từ k = 150 (mọi giá trị từ 150 đến 500 nằm trong [0,9037; 0,9112]), trong khi năng lượng giữ lại vẫn tăng (52,9% ở k = 150, 86,4% ở k = 500) và thời gian fit SVD tăng khoảng 3 lần (48,7 lên 156,5 giây). Bootstrap trên validation cho thấy k = 10, 20, 50 kém k* rõ ràng, còn các k từ 100 trở lên không khác k* một cách chắc chắn. Riêng PCA, k = 150 chỉ kém k = 300 trung bình 0,0027 (khoảng 95% [−0,0191; 0,0128]); quy tắc đã ghi trước nên vẫn chọn k = 300, nhưng nếu ngưỡng là 0,003 thì PCA đã chọn k = 150.

**LDA** chọn shrinkage $\varepsilon$ trên validation theo quy tắc tương tự (trong ngưỡng 0,002 thì lấy $\varepsilon$ lớn nhất): macro-F1 là 0,9483 / 0,9516 / **0,9637** / 0,9548 / 0,9422 với $\varepsilon$ = 0,01 / 0,1 / **1** / 10 / 100, nên chọn **$\varepsilon = 1$**.

**So sánh bốn pipeline** (validation: fit trên train; test: fit lại trên 4.385 tin train + validation, đánh giá 774 tin test một lần):

| Tập | Pipeline | Số chiều | Accuracy | Precision spam | Recall spam | F1 spam | Macro-F1 | Thời gian fit (giây) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | Không giảm chiều | 1.000 | 0,9690 | 0,9737 | 0,7708 | 0,8605 | 0,9215 | 17,3 |
| Validation | SVD | 150 | 0,9651 | 0,9600 | 0,7500 | 0,8421 | 0,9112 | 48,7 |
| Validation | PCA | 300 | 0,9651 | 0,9726 | 0,7396 | 0,8402 | 0,9103 | 157,4 |
| Validation | LDA | 1 | 0,9845 | 0,9565 | 0,9167 | 0,9362 | 0,9637 | 0,60 |
| Test | Không giảm chiều | 1.000 | 0,9780 | 0,9762 | 0,8454 | 0,9061 | **0,9468** | 27,5 |
| Test | SVD | 150 | 0,9742 | 0,9753 | 0,8144 | 0,8876 | **0,9365** | 49,3 |
| Test | PCA | 300 | 0,9755 | 0,9756 | 0,8247 | 0,8939 | **0,9400** | 104,5 |
| Test | LDA | 1 | 0,9845 | 0,9670 | 0,9072 | 0,9362 | **0,9637** | 0,71 |

Khoảng bootstrap 95% của macro-F1 test: [0,9201; 0,9707] (không giảm chiều), [0,9066; 0,9622] (SVD), [0,9103; 0,9652] (PCA), [0,9417; 0,9818] (LDA). Số chính xác nằm trong [validation_metrics.csv](outputs/results/validation_metrics.csv) và [test_metrics.csv](outputs/results/test_metrics.csv). Các hình đi kèm: [loss theo epoch](outputs/figures/loss_curve.png), [confusion matrix](outputs/figures/test_confusion.png), [macro-F1 và recall theo k](outputs/figures/validation_f1.png), [score SVD/PCA theo k](outputs/figures/retention.png).

**Đọc kết quả**

- SVD (150 chiều) và PCA (300 chiều) thấp hơn bản không giảm chiều 0,010 và 0,007 macro-F1 trên test. Cả ba chỉ báo nhầm 2/677 tin ham; khác biệt nằm ở spam bị bỏ sót: 15/97 (không giảm chiều), 18/97 (SVD), 17/97 (PCA).
- Macro-F1 của SVD/PCA đứng yên ở 0,9103 từ k = 300 đến 500. Khi k = 1.000, SVD/PCA chỉ là một phép đổi cơ sở trực chuẩn nên Logistic Regression cho cùng nghiệm với bản không giảm chiều (script.md, mục 9.2). Vậy phần chênh lệch 0,011 trên validation nằm ở các hướng ứng với 13,6% năng lượng nhỏ nhất: SVD/PCA bỏ chúng vì chúng ít năng lượng, không phải vì chúng không giúp phân biệt spam.
- LDA chỉ dùng **1 chiều** nhưng cao nhất trên cả validation và test, nhờ dùng nhãn để chọn hướng chiếu. Trên validation, chênh lệch ghép cặp so với bản không giảm chiều là +0,0420 (khoảng 95% [0,0178; 0,0682]), và LDA tốt hơn ở cả 1.000 mẫu bootstrap. Trên test, LDA bỏ sót 9/97 tin spam và báo nhầm 3/677 tin ham.
- **TF-IDF** giữ tf logarit, idf làm trơn và chuẩn hóa L2 (lý do ở script.md mục 6.2). Trong 7 biến thể thử trên validation (đổi một thành phần mỗi lần), không biến thể nào có khoảng 95% của chênh lệch ghép cặp nằm hẳn trên 0: cao nhất là tf nhị phân với bản không giảm chiều (+0,0036, khoảng [−0,0077; 0,0172]) và tf augmented với SVD k = 150 (+0,0031, khoảng [−0,0120; 0,0198]).
- Gradient descent hội tụ ở cả bốn pipeline của lần fit cuối (train + validation): loss giảm sau mọi epoch, và vòng lặp dừng vì $|\Delta J| \lt 10^{-10}$ sau 2.077–9.765 epoch, chưa chạm giới hạn 20.000.

**Ưu và nhược điểm của SVD/PCA so với LDA** (chi tiết ở notebook mục 9.2):

| | SVD / PCA | LDA |
|---|---|---|
| Dùng nhãn | Không | Có |
| Mục tiêu | Giữ nhiều năng lượng / phương sai nhất | Tách hai lớp nhiều nhất (tỉ số Fisher) |
| Số chiều tối đa | Đến hạng của ma trận (đồ án dùng tới 500) | C − 1 = 1 với hai lớp |
| Rủi ro overfit | Bước giảm chiều không nhìn nhãn nên không overfit nhãn | Cao khi shrinkage nhỏ: với $\varepsilon = 0{,}01$, tỉ số Fisher trên train là 84,21 nhưng trên validation chỉ 32,61 |
| Chi phí trên dữ liệu này | Lặp hàng nghìn vòng; fit 48,7 giây (SVD, k = 150), 157,4 giây (PCA, k = 300) | Một hệ tuyến tính 1000 × 1000, không lặp; fit 0,60 giây |
| Kết quả test | 0,9365 (SVD), 0,9400 (PCA) | 0,9637 |

**Đối chiếu với scikit-learn** (notebook mục 10, cùng `X_train`, cùng k* và ε*): SVD và PCA tự cài cho cùng không gian con với `TruncatedSVD(algorithm="arpack")` và `PCA(svd_solver="full")` ($\Vert P - P' \Vert_F$ là $2{,}8 \cdot 10^{-5}$ và $1{,}5 \cdot 10^{-4}$), cùng loss tái tạo và cùng macro-F1 validation; `algorithm="randomized"` với tham số mặc định lệch hơn ($\sigma$ lệch 3,8%) nhưng macro-F1 chỉ kém 0,0009. LDA tự cài trùng hướng với `LinearDiscriminantAnalysis(solver="lsqr")` khi đổi $\varepsilon = 1$ thành $\alpha = 0{,}2238$ (cos = 1). Code tự cài chậm hơn nhiều: SVD mất 29,0 giây so với 1,07 giây (ARPACK), PCA mất 89,8 giây so với 0,46 giây, vì orthogonal iteration cần hàng nghìn vòng khi các giá trị kỳ dị đứng sát nhau.

**So với bản trước.** Baseline bản trước đạt macro-F1 test 0,9310, bản này đạt 0,9468. Chênh lệch đến từ cách chia tập mới (`stratified_split` tự viết cho ra một tập test khác), không phải từ thuật toán. Khi chạy code mới (cùng hàm `fit_and_score`) trên đúng cách chia của bản trước, baseline cho macro-F1 test **0,9310**, trùng với bản trước. Đây là kiểm tra làm riêng một lần, không nằm trong notebook; file chia tập của bản trước (`outputs/results/split_assignments.csv`) chỉ có trên máy, không đưa lên Git. Cùng lần kiểm tra đó, SVD và PCA với k = 100 cho 0,8802, nhỉnh hơn bản trước (0,872 và 0,876), có thể vì bản này lặp đến khi phân rã hội tụ thay vì dùng phép xấp xỉ ngẫu nhiên.

## 5. Cấu trúc thư mục

```text
.
├── README.md                  # Tài liệu này
├── script.md                  # Cơ sở toán học: định lý, chứng minh, bảng tra công thức → code
├── GIAI_THICH_CODE.md          # Giải thích từng file, từng hàm
├── KET_QUA_MO_HINH.md          # Notebook đã chạy, xuất ra Markdown
├── svd_pca_spam.ipynb          # Bài làm chính
├── requirements.txt           # numpy, pandas, matplotlib, scikit-learn (chỉ để đối chiếu) + công cụ chạy notebook
├── slide/                     # Sơ đồ pipeline (PNG) dùng khi thuyết trình
├── src/
│   ├── data.py                # Đọc, làm sạch, stratified_split
│   ├── tfidf.py               # TF-IDF tự cài, có các biến thể tf/idf
│   ├── decomposition.py       # Orthogonal iteration, SVD, PCA (loss, score), LDA (tỉ số Fisher)
│   ├── logistic.py            # Logistic Regression: mô hình → loss → gradient → GD → score
│   ├── metrics.py             # Confusion matrix, precision, recall, F1, macro-F1, bootstrap
│   ├── pipeline.py            # Ghép TF-IDF → SVD/PCA/LDA → Logistic Regression; lưu/đọc model
│   ├── train.py               # Chọn k, ε → refit → test
│   ├── plots.py               # Vẽ biểu đồ
│   └── predict.py             # Dự đoán một SMS bằng model đã lưu
├── scripts/                   # Chạy notebook và xuất Markdown
├── tests/                     # Kiểm thử (unittest)
├── data/raw/                  # Dataset UCI (không đưa lên Git)
└── outputs/
    ├── results/               # CSV/JSON kết quả
    ├── figures/               # Biểu đồ PNG
    ├── models/                # Model .npz + .json của 3 pipeline (không đưa lên Git; LDA không lưu)
    └── KICH_BAN_THUYET_TRINH_SVD_PCA.md
```

## 6. Chạy lại và kiểm chứng

```text
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.train
python -m scripts.run_notebook
```

`src.train` chạy toàn bộ thí nghiệm (chọn k, chọn ε, refit, test) và vẽ lại hình; `scripts.run_notebook` chạy notebook từ đầu (lặp lại các bước đó kèm giải thích, thí nghiệm TF-IDF và đối chiếu scikit-learn), ghi đè kết quả trong `outputs/` và xuất `KET_QUA_MO_HINH.md`. Ô chọn k fit riêng 18 cấu hình SVD/PCA nên mất khoảng 24 phút trên máy chạy đồ án.

Thư mục `tests/` kiểm tra: SVD/PCA tự viết khớp `np.linalg.svd`/`np.linalg.eigh` (σ và projector của không gian con), LDA khớp công thức đóng và đạt tỉ số Fisher lớn nhất, đối chiếu với scikit-learn (tự bỏ qua nếu chưa cài), gradient check, ví dụ confusion matrix/F1 tính tay, bootstrap, ba tập không trùng nhau và giữ tỷ lệ lớp, các công thức tf/idf, TF-IDF không học từ validation. `np.linalg.svd`/`eigh` chỉ dùng trong test để đối chiếu, không dùng trong pipeline.

## 7. Giới hạn

Kết quả dựa trên một lần chia dữ liệu và vocabulary 1.000 từ của SMS tiếng Anh. Bootstrap chỉ đo dao động do chọn tin nhắn đánh giá, không đo dao động do chọn tập train. Lưới k dừng ở 500, nên đồ án không biết macro-F1 thay đổi thế nào giữa k = 500 và k = 1.000. Xác suất spam là ước lượng của mô hình, chưa được hiệu chỉnh.
