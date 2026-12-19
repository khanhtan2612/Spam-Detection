# Giải thích code: phát hiện SMS spam bằng SVD và PCA

Tài liệu này cho biết mỗi file làm gì, mỗi hàm ứng với công thức nào và nên đọc theo thứ tự nào. Chứng minh và giải thích toán của từng công thức nằm ở [script.md](script.md); code, output và hình đã chạy nằm ở [KET_QUA_MO_HINH.md](KET_QUA_MO_HINH.md).

Toàn bộ thuật toán được tự cài bằng **NumPy**. pandas chỉ dùng để đọc và ghi bảng, matplotlib chỉ dùng để vẽ. `np.linalg.svd` và `np.linalg.eigh` chỉ xuất hiện trong `tests/` để đối chiếu kết quả. scikit-learn chỉ xuất hiện ở mục 10 của notebook và trong lớp `SklearnComparisonTests` của `tests/test_decomposition.py`, để đối chiếu; `src/` không import scikit-learn.

Code trong `src/`, `tests/`, `scripts/` và các ô code của notebook không có comment hay docstring. Phần giải thích nằm ở tài liệu này, ở [script.md](script.md) và ở các ô markdown của notebook.

## 1. Đọc theo thứ tự nào?

```text
data.py → tfidf.py → decomposition.py → logistic.py → metrics.py
(dữ liệu)  (văn bản→X)  (SVD, PCA, LDA)    (mô hình→loss→gradient→GD)  (score, bootstrap)
                              ↘             ↓
                                pipeline.py (ghép 3 bước, lưu/đọc model)
                                      ↓
                                train.py (chọn k, ε → refit → test) → plots.py, predict.py
```

Notebook [svd_pca_spam.ipynb](svd_pca_spam.ipynb) đi đúng thứ tự này và gọi lại các hàm trong `src/`. Muốn sửa thuật toán thì sửa trong `src/`, rồi chạy lại notebook.

## 2. Bản đồ 31 ô code của notebook

| Ô | Mục | Việc làm | Hàm chính |
|---:|---|---|---|
| 1 | Chuẩn bị | Tìm thư mục project, import, hàm hiển thị bảng | `show_table`, `show_figure` |
| 2 | 2. Dữ liệu | Tải (nếu thiếu), làm sạch, chia 70/15/15, vẽ số tin mỗi lớp | `download_data`, `prepare_data` |
| 3 | 3. TF-IDF | Học vocabulary và idf trên train, xem một hàng của X | `TfidfVectorizer` |
| 4 | 3.1 Vì sao chọn công thức | Đo độ dài tin, tỷ lệ từ lặp (f ≥ 2), df lớn nhất, khoảng giá trị idf | `tokenize`, `Counter` |
| 5 | 3.2 Thí nghiệm TF-IDF | 8 cấu hình tf/idf với bản không giảm chiều, macro-F1 validation và chênh lệch bootstrap | `run_tfidf_variants` |
| 6 | 4. SVD | Orthogonal iteration với k = 100; phần dư `XᵀXv_j − λ_j v_j`; so loss với 100 hướng ngẫu nhiên | `TruncatedSVD` |
| 7 | 5. PCA | Như SVD nhưng trừ mean trước; so hướng v_1 của SVD với μ | `PCA` |
| 8 | 6.1 Mô hình | Giá trị σ(z) | `sigmoid` |
| 9 | 6.2 Loss | J tại w = 0, b = 0 bằng log 2 | `loss` |
| 10 | 6.3 Gradient | Gradient check trên 50 tin | `gradient_check` |
| 11 | 6.4 Tối ưu | Tính L bằng `top_eigenvectors` với k = 1 (power iteration), thử η = 0,5 / 2 / 50 | `top_eigenvectors`, `plot_learning_rates` |
| 12 | 6.4 Tối ưu | Huấn luyện baseline bằng GD, kiểm tra J giảm đều | `fit` |
| 13 | 6.5 Score | Ví dụ 6 tin tính tay | `confusion_matrix`, `classification_scores` |
| 14 | 6.5 Score | Score của baseline trên validation | `score` |
| 15 | 7. Chọn k | Fit riêng từng k ∈ {10, 20, 50, 100, 150, 200, 300, 400, 500} cho SVD và PCA, đo macro-F1 validation kèm khoảng bootstrap, chọn k | `run_validation_sweep`, `choose_k` |
| 16 | 7.1 Bootstrap | Chênh lệch macro-F1 có ghép cặp giữa các k và k* | `paired_difference` |
| 17 | 7.2 Hình | Score SVD/PCA theo k đến 500, kiểm tra "k cột đầu của lần fit lớn nhất" khớp fit riêng, vẽ macro-F1 và recall theo k | `plot_retention`, `plot_validation_f1` |
| 18 | 7.4 TF-IDF với SVD | 8 cấu hình tf/idf qua SVD với k* | `run_tfidf_variants` |
| 19 | 8. LDA | Hướng trong code khớp công thức đóng; so tỉ số Fisher với 1000 hướng ngẫu nhiên; tìm các cột giống nhau làm S_W suy biến | `LDA`, `fisher_ratio` |
| 20 | 8.1 Chọn ε | 5 giá trị shrinkage trên validation; ghi `validation_metrics.csv`, `selected_k.json` | `run_lda_sweep`, `choose_shrinkage` |
| 21 | 8.2 So sánh | Bốn pipeline trên validation; chênh lệch LDA − không giảm chiều | `paired_difference` |
| 22 | 9. Test | Refit trên train + validation, đánh giá test một lần, vẽ loss theo epoch | `refit_and_test`, `plot_loss_curves` |
| 23 | 9. Test | Confusion matrix của 4 pipeline trên test | `plot_confusion_matrices` |
| 24 | 9.1 Bảng so sánh | Validation và test của 4 pipeline trong một bảng | pandas |
| 25 | 9.3 Dùng model | Load model đã lưu, dự đoán 2 tin mới | `load_pipeline`, `predict_message` |
| 26 | 9.3 Dùng model | Tự gõ tin nhắn, ba model đã lưu cùng dự đoán (bỏ trống rồi Enter để dừng) | `input`, `load_pipeline`, `predict_message` |
| 27 | 10. scikit-learn | Import scikit-learn, hàm đo thời gian, khoảng cách hai phép chiếu, macro-F1 | `timed`, `projector_gap` |
| 28 | 10.1 SVD | Tự cài so với `TruncatedSVD` arpack và randomized | `TruncatedSVD` |
| 29 | 10.2 PCA | Tự cài so với `PCA(svd_solver="full")` | `PCA` |
| 30 | 10.3 LDA | Tự cài so với `LinearDiscriminantAnalysis` (lsqr cùng shrinkage, svd không shrinkage) | `LDA`, `fisher_ratio` |
| 31 | 11. Kết luận | Macro-F1 test và chênh lệch so với bản không giảm chiều | pandas |

## 3. Dữ liệu: `src/data.py`

| Hàm | Làm gì |
|---|---|
| `normalize_text(text)` | Chữ thường, gộp khoảng trắng. Dùng chung khi làm sạch, huấn luyện và dự đoán. |
| `download_data(path)` | Tải file `SMSSpamCollection` từ UCI nếu máy chưa có. |
| `load_data(path)` | Đọc từng dòng `nhãn<TAB>tin nhắn`, rồi gọi `clean_data`. |
| `clean_data(raw)` | Bỏ tin rỗng, bỏ nội dung có hai nhãn mâu thuẫn, giữ một bản cho mỗi nội dung. |
| `stratified_split(df, (0.7, 0.15, 0.15), seed=42)` | Xáo riêng từng lớp bằng `np.random.default_rng(42)`, cắt `round(0.7·n)` tin cho train, `round(0.15·n)` cho validation, phần còn lại cho test. |

Loại trùng làm **trước** khi chia, nên một nội dung không thể nằm ở hai tập. Chia theo từng lớp giúp ba tập có cùng tỷ lệ spam.

## 4. TF-IDF: `src/tfidf.py`

- `tokenize(text)`: tách từ bằng regex `\b\w\w+\b`, tức chuỗi chữ hoặc số dài từ 2 ký tự.
- `TfidfVectorizer(max_features=1000, min_df=2, tf="log", idf="smooth")`: hai tham số cuối chọn cách tính tf và idf. Mặc định là công thức của đồ án.
- `fit(texts)`: giữ các từ có `df ≥ 2`, rồi lấy 1000 từ có tổng số lần xuất hiện lớn nhất. Từ hòa nhau được xếp theo thứ tự chữ cái. Sau đó tính idf theo `IDF_FORMULAS[idf]`.
- `transform(texts)`: với mỗi tin, tính tf theo `TF_FORMULAS[tf]`, nhân với idf, rồi chia cho chuẩn L2 của hàng. Từ không có trong vocabulary bị bỏ qua. Tin không chứa từ nào trong vocabulary cho hàng toàn số 0 (20 tin trong train), nên mọi hàng có chuẩn ≤ 1.

| Tên | Công thức | Ghi chú |
|---|---|---|
| `tf="log"` (mặc định) | `1 + log f` | |
| `tf="raw"` | `f` | |
| `tf="binary"` | `1` | |
| `tf="length"` | `f / n`, n là số từ của tin | sau chuẩn hóa L2 cho đúng kết quả của `raw` |
| `tf="augmented"` | `0,5 + 0,5·f / f_max`, f_max là số lần lặp của từ lặp nhiều nhất trong tin | n và f_max đếm trên mọi từ của tin, kể cả từ ngoài vocabulary |
| `idf="smooth"` (mặc định) | `log((1+N)/(1+df)) + 1` | |
| `idf="plain"` | `log(N/df)` | |
| `idf="prob"` | `log((N−df)/df)` | âm khi df > N/2 |
| `idf="none"` | `1` | |

`fit` chỉ được gọi trên train. Validation và test chỉ đi qua `transform`, nên từ chỉ có trong validation không bao giờ lọt vào vocabulary. Ma trận được lưu dạng dense: 3.611 × 1.000 số thực chỉ khoảng 29 MB.

## 5. SVD, PCA và LDA: `src/decomposition.py`

| Hàm / lớp | Công thức |
|---|---|
| `top_eigenvectors(A, k)` | Orthogonal iteration: `Q ← QR(A·Q)`, λ_j = q_jᵀ A q_j. Mỗi vòng chỉ nhân `A·Q` một lần: tích này vừa dùng để tính λ_j, vừa là đầu vào của QR ở vòng sau. Dừng khi mọi λ_j đổi ít hơn `1e-8·λ_1` giữa hai vòng. Nếu chạm 5000 vòng mà chưa đạt thì in cảnh báo. |
| `TruncatedSVD.fit(X)` | `A = XᵀX`, lấy k vector riêng lớn nhất làm `V_k`, σ_j = √λ_j. |
| `transform(X)` | `Z = X·V_k` |
| `inverse_transform(Z)` | `X_k = Z·V_kᵀ` |
| `loss()` | `‖X − X_k‖²_F = Σ_{j>k} σ_j² = ‖X‖²_F − Σ_{j≤k} σ_j²` |
| `score()` | `Σ_{j≤k} σ_j² / ‖X‖²_F` (tỷ lệ năng lượng giữ lại) |
| `PCA` | Kế thừa `TruncatedSVD`. `fit` học `μ` từ train rồi làm SVD trên `X − μ`. `explained_variance_ = σ_j²/(N−1)`. `score()` là tỷ lệ phương sai giữ lại. |
| `fisher_ratio(z, y)` | Tỉ số Fisher của đặc trưng một chiều: `(m_spam − m_ham)² / ((s²_ham + s²_spam)/N)`, với s²_c là tổng bình phương độ lệch trong lớp c và N là số tin. Chia cho N để so được J giữa train và validation. |
| `LDA(shrinkage)` | `fit(X, y)`: mean từng lớp `mean_ham_`, `mean_spam_`; `within_scatter_` là S_W; giải `(S_W + ε·I) w = μ_spam − μ_ham` bằng `np.linalg.solve`; chia w để trung bình `z²` trên tập fit bằng 1 (`direction_`). `transform(X)` trả cột `X·w` (1 chiều, `k = 1`). `score()` là tỉ số Fisher trên tập fit. |

Hàm `fit` của cả ba lớp nhận `(X, y)`; SVD và PCA bỏ qua `y`, nên pipeline gọi chung `reducer.fit_transform(X, y)`.

Tại sao orthogonal iteration hội tụ: mỗi lần nhân với `A = XᵀX`, thành phần theo hướng v_j được nhân với λ_j. Các hướng có λ lớn vì vậy lấn át dần, còn QR giữ các cột trực chuẩn để chúng không cùng đổ về v_1. Khi các λ_j gần bằng nhau (k lớn), vòng lặp hội tụ chậm hơn. Số vòng thực tế được ghi trong cột `decomposition_iterations` của `outputs/results/*_metrics.csv`.

Trị riêng hội tụ nhanh hơn vector riêng: sai số vector cỡ căn bậc hai sai số trị riêng. Vì vậy test chạy với `tol = 1e-14` (chặt hơn mặc định `1e-8`) trên một ma trận nhỏ 40 × 8, rồi so σ với NumPy tới `1e-8` và projector của không gian con tới `1e-6`. Với dữ liệu thật và `tol = 1e-8`, notebook kiểm tra phần dư `‖XᵀXv_j − λ_j v_j‖/λ_1` và so loss với 100 hướng ngẫu nhiên. Dự đoán của Logistic Regression (có phạt L2) chỉ phụ thuộc vào không gian con mà V_k sinh ra, không phụ thuộc cách chọn cơ sở trực chuẩn trong không gian đó.

LDA không lặp: hướng chiếu là nghiệm của một hệ tuyến tính 1000 × 1000. Vì S_W suy biến trên TF-IDF (có những cặp từ cho hai cột giống hệt nhau), code luôn cộng `ε·I` (shrinkage) trước khi giải. Lý do chia tỉ lệ `w`: khi trung bình `z²` bằng 1 thì `Σ z_i² = N`, nên cận `L ≤ 0,5 + λ/N` của gradient descent (mục 6) vẫn đúng và η = 2 vẫn an toàn.

## 6. Logistic Regression: `src/logistic.py`

Lớp `LogisticRegressionGD` đi đúng mạch 5 bước **mô hình → loss → gradient → tối ưu → score**. Các hàm được sắp trong file theo đúng thứ tự này; công thức của từng hàm ghi ở bảng dưới và ở Phần 7 của [script.md](script.md):

| Bước | Hàm | Công thức |
|---|---|---|
| 1. Mô hình | `sigmoid`, `predict_proba` | `z = Xw + b`, `p = σ(z) = 1/(1 + e^(−z))`, z cắt vào `[−500, 500]` |
| 2. Loss | `loss` | `J = −(1/N) Σ [y log p + (1−y) log(1−p)] + (λ/2N)‖w‖²`, p clip vào `[1e-12, 1−1e-12]` |
| 3. Gradient | `gradient` | `∂J/∂w = (1/N)Xᵀ(p − y) + (λ/N)w`, `∂J/∂b = (1/N)Σ(p − y)` |
| 4. Tối ưu | `fit` | `w ← w − η∂J/∂w`, `b ← b − η∂J/∂b`; lưu `loss_history_`; dừng khi đủ epoch hoặc `|ΔJ| < tol` |
| 5. Dự đoán và score | `predict`, `score` | spam nếu `p ≥ 0.5`; accuracy, precision/recall/F1 lớp spam, macro-F1 (gọi `metrics.py`) |

`gradient_check(X, y)` so gradient công thức với sai phân trung tâm `(J(θ+ε) − J(θ−ε))/2ε` tại một điểm ngẫu nhiên và trả sai số lớn nhất. Yêu cầu sai số < 1e-6.

**Siêu tham số đã chọn:** λ = 1, η = 2, tối đa 20.000 epoch, tol = 1e-10.

- λ = 1 cho cùng hàm mục tiêu với hệ số `C = 1` của bản trước.
- η = 2. GD bảo đảm J giảm khi `η < 2/L`, với L là hằng số Lipschitz của gradient: `L ≤ ¼·λ_max([X 1]ᵀ[X 1])/N + λ/N` vì σ' ≤ 1/4. Trị riêng lớn nhất không vượt tổng đường chéo, `λ_max ≤ Σ_i(‖x_i‖² + 1) ≤ 2N`, vì mỗi hàng có chuẩn ≤ 1. Với Z của SVD/PCA cũng có `‖Z‖²_F ≤ N`, và đặc trưng LDA được chia tỉ lệ để `Σ z_i² = N`. Suy ra `L ≤ 0,5 + λ/N` cho cả bốn pipeline. Notebook tính cận trên này trên dữ liệu thật (0,2575, tức J chắc chắn giảm khi η < 7,77) bằng `top_eigenvectors` với k = 1, và cho thấy η = 50 làm loss dao động.
- tol = 1e-10 và 20.000 epoch: mọi lần huấn luyện đều dừng vì `|ΔJ| < tol` trước khi chạm giới hạn epoch (cột `gd_epochs` trong kết quả).

## 7. Score function và bootstrap: `src/metrics.py`

| Hàm | Làm gì |
|---|---|
| `confusion_matrix(y_true, y_pred)` | Trả `[[TN, FP], [FN, TP]]`, với 1 = spam. Hàng là nhãn thật, cột là nhãn dự đoán. |
| `precision_recall_f1(tp, fp, fn)` | `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `F1 = 2PR/(P+R)`. Mẫu số bằng 0 thì trả 0. |
| `classification_scores(y_true, y_pred)` | accuracy, precision/recall/F1 lớp spam, F1 lớp ham (đổi vai: TP_ham = TN, FP_ham = FN, FN_ham = FP), macro-F1 = trung bình F1 hai lớp. |
| `bootstrap_indices(n, n_boot=1000, seed=42)` | Ma trận `n_boot × n` chỉ số lấy có hoàn lại bằng `np.random.default_rng(seed)`. Cùng `n` và `seed` thì cho cùng ma trận. |
| `bootstrap_macro_f1(y_true, y_pred, n_boot=1000, seed=42)` | Với mỗi hàng chỉ số, tính lại macro-F1 từ dự đoán đã có (không huấn luyện lại). Trả mảng `n_boot` giá trị. |

Vì mọi cấu hình dùng cùng `seed`, hai mảng bootstrap của hai cấu hình được tính trên cùng các bộ chỉ số, nên hiệu từng phần tử là chênh lệch **có ghép cặp**.

Ví dụ 6 tin tính tay (TP = 1, FN = 1, FP = 1, TN = 3, macro-F1 = 0,625) có trong notebook mục 6.5 và trong `tests/test_metrics.py`.

## 8. Ghép pipeline và lưu model: `src/pipeline.py`

- `SpamPipeline(method, k=None, shrinkage=None, tf="log", idf="smooth")`: `method` là `baseline`, `svd`, `pca` hoặc `lda`. `fit` lần lượt học TF-IDF → reducer (nếu có) → Logistic Regression trên tập fit. `predict`, `predict_proba` và `score` chỉ dùng lại tham số đã học.
- `make_reducer(method, k, shrinkage)` tạo `TruncatedSVD`, `PCA`, `LDA` hoặc `None`.
- `save_pipeline(model, path)` ghi `path.npz` (idf, V_k, σ, ‖X‖²_F, μ và phương sai nếu là PCA, w, b) bằng `np.savez`, và `path.json` (method, k, vocabulary). Chỉ ba pipeline trong `SAVED_METHODS` được lưu; LDA không được lưu.
- `load_pipeline(path)` đọc lại hai file đó, không fit lại.
- Hằng số: `SEED = 42`, `MAX_FEATURES = 1000`, `MIN_DF = 2`, `K_VALUES = (10, 20, 50, 100, 150, 200, 300, 400, 500)`, `SHRINKAGE_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)`, `TOLERANCE = 0.002`, `METHODS = ("baseline", "svd", "pca", "lda")`, `SAVED_METHODS = ("baseline", "svd", "pca")`.

## 9. Thí nghiệm: `src/train.py`

`run()` (hoặc `python -m src.train`) thực hiện các bước:

1. `prepare_data`: đọc, làm sạch, chia tập, lưu `data_summary.json`.
2. `run_validation_sweep`: với baseline và mỗi k của SVD/PCA, gọi `fit_and_score` (fit riêng trên train, score trên validation), rồi `add_bootstrap` thêm độ lệch chuẩn và khoảng 95% của macro-F1. σ của lần fit k = 500 được lưu ở `spectrum.json` để vẽ score theo k.
3. `run_lda_sweep`: như trên cho 5 giá trị shrinkage của LDA. Bảng của bước 2 và 3 được ghép lại, lưu ở `validation_metrics.csv`.
4. `choose_all`: `choose_k` lấy k có macro-F1 validation cao nhất, rồi trong các k kém giá trị cao nhất không quá `TOLERANCE` thì lấy k **nhỏ nhất**; `choose_shrinkage` làm tương tự nhưng lấy ε **lớn nhất**. Kết quả lưu ở `selected_k.json`.
5. `refit_and_test`: `final_model` tạo 4 pipeline với tham số đã khóa, fit lại trên train + validation, đánh giá test một lần. Kết quả lưu ở `test_metrics.csv` (có cột bootstrap), `confusion_matrices.json`, `loss_history.json`, `demo_predictions.json`; model của `SAVED_METHODS` được lưu trong `outputs/models/`.

Cuối cùng `save_run_config` ghi lại mọi tham số và quy tắc chọn, và `make_plots` vẽ lại các biểu đồ.

Hai hàm chỉ notebook gọi:

- `run_tfidf_variants(splits, method="baseline", k=None)`: chạy 8 cấu hình trong `TFIDF_VARIANTS` (đổi tf hoặc idf, mỗi lần một thành phần), trả bảng macro-F1 validation kèm chênh lệch bootstrap so với cấu hình mặc định.
- `paired_difference(y_true, y_pred, y_reference)`: chênh lệch macro-F1 có ghép cặp giữa hai bộ dự đoán: trung bình, phân vị 2,5% và 97,5%, tỷ lệ mẫu bootstrap mà bộ thứ nhất tốt hơn.

Các cột trong CSV: `method`, `k`, `shrinkage`, `dimensions`; `accuracy`, `spam_precision`, `spam_recall`, `spam_f1`, `ham_f1`, `macro_f1` (score của classifier); `reconstruction_loss`, `retained_ratio` (loss và score của SVD/PCA trên tập fit); `fisher_ratio_fit`, `fisher_ratio_eval` (tỉ số Fisher của LDA trên tập fit và tập đánh giá); `decomposition_iterations`, `gd_epochs` (số vòng lặp đến khi hội tụ); `final_train_loss` (J cuối của GD); `fit_seconds` (thời gian fit TF-IDF + giảm chiều + GD); `macro_f1_std`, `macro_f1_low`, `macro_f1_high` (bootstrap).

## 10. Biểu đồ, dự đoán, scripts và số luồng tính toán

- [src/plots.py](src/plots.py): mỗi hình là một hàm, vẽ từ số đã lưu. Màu cố định theo pipeline (`COLORS`): không giảm chiều xám, SVD xanh dương, PCA cam, LDA xanh lá; PCA còn dùng nét đứt và marker vuông để không phải phân biệt bằng màu. `plot_validation_f1` vẽ hai panel (macro-F1 có thanh khoảng bootstrap, recall spam) theo k trên trục log, vòng tròn rỗng đánh dấu k được chọn. Confusion matrix vẽ bằng `plt.imshow` và `plt.text` ghi số lên từng ô. Các hình lưu trong `outputs/figures/`: `class_distribution`, `retention`, `learning_rate`, `validation_f1`, `loss_curve`, `test_confusion`.
- [src/predict.py](src/predict.py): `predict_message(model, text)` trả nhãn và P(spam). Dòng lệnh: `python -m src.predict --model outputs/models/svd --text "..."`.
- [scripts/run_notebook.py](scripts/run_notebook.py): chạy notebook từ đầu rồi xuất `KET_QUA_MO_HINH.md`. Mỗi ô được chạy tối đa `CELL_TIMEOUT = 3600` giây, vì ô chọn k fit riêng 18 cấu hình SVD/PCA, trong đó k = 500 là chậm nhất.
- [scripts/ipynb_to_markdown.py](scripts/ipynb_to_markdown.py): chỉ chuyển notebook đã chạy thành Markdown, không chạy lại.
- [src/\_\_init\_\_.py](src/__init__.py) và `run_notebook.py` đặt `OPENBLAS_NUM_THREADS` bằng một nửa số luồng CPU (số lõi thật trên máy có siêu phân luồng), nếu người dùng chưa tự đặt. Khi để OpenBLAS dùng mọi luồng logic, phép QR của ma trận 1000 × 500 chạy chậm hơn khoảng 4 lần trên máy chạy đồ án, vì các luồng tranh nhau cùng một lõi. Biến này chỉ đổi tốc độ, không đổi kết quả.

## 11. Kiểm thử: `tests/`

Chạy: `python -m unittest discover -s tests -v`

| File | Kiểm tra |
|---|---|
| `test_data.py` | Làm sạch đúng; ba tập không trùng nhau, phủ đủ dữ liệu, giữ tỷ lệ lớp; cùng seed cho cùng kết quả. |
| `test_tfidf.py` | Công thức tf-idf khớp ví dụ tính tay; `min_df`/`max_features`; hàng có chuẩn 1, hoặc bằng 0 nếu tin không có từ nào trong vocabulary; từ chỉ có trong validation không vào vocabulary; từng cách tính tf và idf khớp công thức; tf theo độ dài cho cùng kết quả với tf thô sau chuẩn hóa L2; idf xác suất âm khi df > N/2; mặc định vẫn là `log` và `smooth`. |
| `test_decomposition.py` | SVD/PCA tự viết khớp `np.linalg.svd`/`np.linalg.eigh` (σ, phương sai, projector của không gian con); loss = Σ_{j>k} σ_j²; k cột đầu của lần fit k lớn khớp lần fit riêng; PCA dùng mean của train; cảnh báo khi chưa hội tụ. LDA: hướng khớp công thức đóng; không shrinkage thì tỉ số Fisher bằng `dᵀS_W⁻¹d` và là lớn nhất; có shrinkage vẫn hơn mọi hướng ngẫu nhiên; chỉ cho 1 chiều; đặc trưng có trung bình bình phương bằng 1. `SklearnComparisonTests` (tự bỏ qua nếu chưa cài scikit-learn) so với `TruncatedSVD(algorithm="arpack")`, `PCA(svd_solver="full")` và `LinearDiscriminantAnalysis(solver="lsqr")` cùng shrinkage. |
| `test_logistic.py` | Gradient check < 1e-6; J(0) = log 2; loss không tăng khi huấn luyện; ∇J ≈ 0 tại điểm dừng; λ lớn cho w nhỏ hơn. |
| `test_metrics.py` | Ví dụ 6 tin tính tay; trường hợp không dự đoán spam nào; mỗi mẫu bootstrap đúng là macro-F1 của các tin được lấy lại; cùng seed cho mẫu ghép cặp. |
| `test_pipeline.py` | Bốn pipeline học được dữ liệu nhỏ; LDA cho 1 đặc trưng học từ train; predict không đổi tham số đã học; lưu/đọc model cho cùng xác suất; tham số tf/idf đến được vectorizer; quy tắc chọn k (trong ngưỡng 0,002 thì lấy k nhỏ hơn) và chọn shrinkage (lấy giá trị lớn hơn). |
| `test_notebook_export.py` | Xuất Markdown giữ đúng code, output, hình; từ chối notebook chưa chạy hoặc có lỗi. |
