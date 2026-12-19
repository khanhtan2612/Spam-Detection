# SVD, PCA, LDA VÀ LOGISTIC REGRESSION: CƠ SỞ TOÁN HỌC CHO BÀI TOÁN PHÁT HIỆN SMS SPAM

Tài liệu này trình bày phần toán đứng sau notebook [svd_pca_spam.ipynb](svd_pca_spam.ipynb) và code trong [src/](src/). Mỗi kết quả gồm phát biểu, chứng minh ngắn, rồi chỉ ra chỗ nó được dùng trong code. Số liệu thực nghiệm lấy từ lần chạy hiện tại, xem [KET_QUA_MO_HINH.md](KET_QUA_MO_HINH.md) và [outputs/results/](outputs/results/) (phổ $\sigma_j$, $\Vert X \Vert_F^2$ và $\Vert X_c \Vert_F^2$ nằm trong `spectrum.json`).

Sơ đồ tổng quan: [pipeline_tuan_tu.png](slide/pipeline_tuan_tu.png) (14 bước theo thứ tự), [pipeline_model.png](slide/pipeline_model.png) (công thức của từng khối) và [pipeline_code_cong_thuc.png](slide/pipeline_code_cong_thuc.png) (mỗi bước ứng với file, hàm, công thức và kết quả nào).

## Cách dùng tài liệu

Mọi bước học trong đồ án đi theo cùng một mạch: **mô hình → loss → tối ưu → score**.

| | Mô hình | Loss | Tối ưu | Score |
|---|---|---|---|---|
| SVD / PCA | SVD: $X \approx ZV_k^\mathsf{T}$; PCA: $X \approx ZV_k^\mathsf{T} + \mathbf{1}\mu^\mathsf{T}$ (Phần 1–2) | $\sum_{j \gt k}\sigma_j^2$, với $\sigma_j$ của $X$ (SVD) hoặc của $X_c$ (PCA) (Phần 3) | orthogonal iteration (Phần 4) | tỉ lệ năng lượng / phương sai giữ lại (mục 2.5, 3.4) |
| LDA | $z = w^\mathsf{T}x$, một chiều (mục 5.1) | phân tán trong lớp $w^\mathsf{T}(S_W + \varepsilon I)w$ với $w^\mathsf{T}d = 1$ (mục 5.2, 5.4) | nghiệm đóng: giải một hệ tuyến tính (mục 5.2) | tỉ số Fisher $J(w)$ (mục 5.1) |
| Logistic Regression | $p = \sigma(Xw + b)$ (mục 7.1) | cross-entropy + L2 (mục 7.2) | gradient descent (mục 7.3–7.6) | accuracy, precision, recall, F1, macro-F1 (Phần 8) |

Muốn đọc để hiểu: đi lần lượt từ Phần 1 đến Phần 9. Muốn sửa hoặc kiểm tra code: dùng [bảng tra công thức → code](#bảng-tra-công-thức--code--notebook) ở cuối tài liệu.

**Ký hiệu.** $X \in \mathbb{R}^{N \times D}$ là ma trận TF-IDF: $N$ hàng (tin nhắn), $D$ cột (từ); trong đồ án $N = 3.611$ tin train và $D = 1.000$ từ. $x_i^\mathsf{T}$ là hàng thứ $i$. $\mathbf{1}$ là vectơ toàn số 1. $\Vert A \Vert_F^2 = \sum_{i,j} a_{ij}^2 = \mathrm{tr}(A^\mathsf{T}A)$ là bình phương chuẩn Frobenius. Nhãn $y_i = 1$ nếu tin là spam, $y_i = 0$ nếu là ham. Với ma trận đối xứng, "chéo hóa trực giao" nghĩa là viết $S = Q\Lambda Q^\mathsf{T}$ với $Q$ trực giao và $\Lambda$ chéo. $U_k$, $\Sigma_k$, $V_k$ là $k$ cột (hoặc $k$ giá trị) đầu của $U$, $\Sigma$, $V$. $\Vert X \Vert_F^2 = \sum_i\sigma_i^2$ được gọi là **năng lượng** của $X$. Ở Phần 5, $\mu_{\mathrm{ham}}$, $\mu_{\mathrm{spam}}$ là mean của từng lớp, $d = \mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}$ và $S_W$ là ma trận phân tán trong lớp.

**Lưu ý các ký hiệu có nhiều nghĩa.** $\lambda_i$ (có chỉ số) là trị riêng, còn $\lambda$ (không chỉ số, chỉ ở Phần 7) là hệ số phạt L2, tham số `lam` trong code; trị riêng lớn nhất luôn viết $\lambda_{\max}(\cdot)$. Tương tự, $\sigma_i$ (có chỉ số) là giá trị kỳ dị, còn $\sigma(\cdot)$ là hàm sigmoid. $J(w)$ ở Phần 5 là tỉ số Fisher (càng lớn càng tốt), còn $J(w, b)$ ở Phần 7 là loss của Logistic Regression (càng nhỏ càng tốt). $\varepsilon$ là độ chính xác máy ở mục 1.3, hệ số shrinkage của LDA ở Phần 5 (tham số `shrinkage` trong code) và bước sai phân ở mục 7.6.

---

## PHẦN 1: SINGULAR VALUE DECOMPOSITION (SVD)

### 1.1. Định nghĩa

Cho $A \in \mathbb{R}^{m \times n}$ bất kỳ. Một **phân tích giá trị kỳ dị** của $A$ là cách viết

$$
A = U \Sigma V^\mathsf{T}, \qquad (1)
$$

trong đó $U \in \mathbb{R}^{m \times m}$ và $V \in \mathbb{R}^{n \times n}$ trực giao ($U^\mathsf{T}U = I_m$, $V^\mathsf{T}V = I_n$), còn $\Sigma \in \mathbb{R}^{m \times n}$ chỉ có phần tử khác 0 trên đường chéo chính, $\Sigma_{ii} = \sigma_i$, với $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_p \ge 0$, $p = \min(m, n)$.

Các số $\sigma_i$ là **giá trị kỳ dị**; các cột $u_i$ của $U$ và $v_i$ của $V$ là vectơ kỳ dị trái và phải. Từ (1) suy ra

$$
A v_i = \sigma_i u_i, \qquad A^\mathsf{T} u_i = \sigma_i v_i, \qquad i = 1, \dots, p. \qquad (2)
$$

### 1.2. Hai bổ đề về $A^\mathsf{T}A$

**Bổ đề 1.** $A^\mathsf{T}A$ là ma trận đối xứng và nửa xác định dương.

*Chứng minh.* $(A^\mathsf{T}A)^\mathsf{T} = A^\mathsf{T}A$. Với mọi $x$: $x^\mathsf{T}A^\mathsf{T}Ax = \Vert Ax \Vert^2 \ge 0$. $∎$

**Bổ đề 2 (định lý phổ).** Mọi ma trận đối xứng thực $S$ chéo hóa trực giao được: $S = Q\Lambda Q^\mathsf{T}$ với $Q$ trực giao và $\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_n)$ thực. Nếu $S$ nửa xác định dương thì mọi $\lambda_i \ge 0$.

*Chứng minh phần cuối.* Với $q_i$ là cột thứ $i$ của $Q$: $\lambda_i = q_i^\mathsf{T} S q_i \ge 0$. Phần đầu là định lý phổ, được coi là đã biết. $∎$

### 1.3. Định lý tồn tại SVD (chứng minh xây dựng)

**Định lý 1.** Mọi ma trận $A \in \mathbb{R}^{m \times n}$ đều có một phân tích dạng (1).

*Chứng minh.* Theo Bổ đề 1 và 2,

$$
A^\mathsf{T}A = V \Lambda V^\mathsf{T}, \qquad \lambda_1 \ge \dots \ge \lambda_n \ge 0, \qquad (3)
$$

với $V = [v_1 \cdots v_n]$ trực giao. Đặt $\sigma_i = \sqrt{\lambda_i}$ và gọi $r$ là số chỉ số có $\sigma_i \gt 0$ (tức $r = \mathrm{rank}(A)$).

**Bước 1** ($Av_i$ đôi một trực giao). Với mọi $i, j$:

$$
(Av_i)^\mathsf{T}(Av_j) = v_i^\mathsf{T}(A^\mathsf{T}A)v_j = \lambda_j v_i^\mathsf{T}v_j = \lambda_j \delta_{ij}. \qquad (4)
$$

Vậy $\Vert Av_i \Vert = \sigma_i$ và $Av_i = 0$ khi $i \gt r$.

**Bước 2** (xây dựng $u_i$). Với $i \le r$ đặt

$$
u_i = \frac{A v_i}{\sigma_i}. \qquad (5)
$$

Theo (4), $u_i^\mathsf{T}u_j = \delta_{ij}$. Bổ sung (Gram–Schmidt) thành cơ sở trực chuẩn $u_1, \dots, u_m$ và đặt $U = [u_1 \cdots u_m]$.

**Bước 3** (kiểm tra). Phần tử $(i, j)$ của $U^\mathsf{T}AV$ là $u_i^\mathsf{T}Av_j$. Nếu $j \le r$, $Av_j = \sigma_j u_j$ nên phần tử bằng $\sigma_j\delta_{ij}$. Nếu $j \gt r$, $Av_j = 0$. Vậy $U^\mathsf{T}AV = \Sigma$, tức $A = U\Sigma V^\mathsf{T}$. $∎$

**Trong code.** Áp dụng cho $A = X$ (tức $m = N$, $n = D$): chỉ cần các vectơ riêng của $X^\mathsf{T}X$ là đủ để có $V_k$. Ma trận này cỡ $D \times D = 1.000 \times 1.000$, nhỏ hơn $XX^\mathsf{T}$ cỡ $N \times N$. Code không tính $U$: tọa độ mới của các tin nhắn là $Z = XV_k = U_k\Sigma_k$ theo (2). Vectơ riêng được tìm bằng orthogonal iteration (Phần 4), không dùng hàm SVD hay hàm trị riêng có sẵn; bước QR dùng `np.linalg.qr`. `np.linalg.svd` và `np.linalg.eigh` chỉ xuất hiện trong `tests/test_decomposition.py` để đối chiếu.

**Nhận xét số học.** Vì đi qua $\lambda_i = \sigma_i^2$, sai số làm tròn cỡ $\lambda_1\varepsilon$ trên $\lambda_i$ (với $\varepsilon \approx 2{,}2 \cdot 10^{-16}$ là độ chính xác máy) trở thành sai số cỡ $\sigma_1\sqrt{\varepsilon}$ trên các $\sigma_i$ nhỏ. Với các $\sigma_i$ lớn được giữ lại trong đồ án ($\sigma_{100} \approx 2{,}9$ so với $\sigma_1 \approx 11{,}2$), ảnh hưởng này không đáng kể.

### 1.4. Dạng compact và dạng tổng các ma trận hạng một

Vì $\sigma_i = 0$ khi $i \gt r$:

$$
A = U_r\Sigma_rV_r^\mathsf{T} = \sum_{i=1}^{r}\sigma_i u_i v_i^\mathsf{T}. \qquad (6)
$$

Các ma trận $u_iv_i^\mathsf{T}$ có chuẩn Frobenius bằng 1 và đôi một trực giao: $\langle u_iv_i^\mathsf{T}, u_jv_j^\mathsf{T}\rangle_F = (u_i^\mathsf{T}u_j)(v_i^\mathsf{T}v_j) = \delta_{ij}$. Do đó

$$
\Vert A \Vert_F^2 = \sum_{i=1}^{r}\sigma_i^2. \qquad (7)
$$

**Trong code.** Nhờ (7), score của SVD $\sum_{i \le k}\sigma_i^2 / \Vert X \Vert_F^2$ luôn nằm trong $[0, 1]$, và mẫu số được tính trực tiếp bằng $\Vert X \Vert_F^2$ mà không cần toàn bộ phổ (`total_energy_`). Mỗi hàng TF-IDF khác 0 có độ dài 1 (mục 6.1), nên $\Vert X \Vert_F^2$ bằng số hàng khác 0: $3.591$, vì có 20 tin train không chứa từ nào trong vocabulary.

---

## PHẦN 2: PRINCIPAL COMPONENT ANALYSIS (PCA)

### 2.1. Tâm hóa và ma trận hiệp phương sai

Cho $X$ với $N \ge 2$ hàng. Vectơ trung bình và ma trận đã tâm hóa:

$$
\mu = \frac{1}{N}X^\mathsf{T}\mathbf{1} \in \mathbb{R}^D, \qquad X_c = X - \mathbf{1}\mu^\mathsf{T}. \qquad (8)
$$

Ma trận hiệp phương sai mẫu

$$
C = \frac{1}{N-1}X_c^\mathsf{T}X_c \qquad (9)
$$

đối xứng, nửa xác định dương (Bổ đề 1). Với hướng đơn vị $w$, tọa độ chiếu $z_i = w^\mathsf{T}(x_i - \mu)$ có trung bình 0 và phương sai mẫu

$$
\mathrm{Var}(z) = \frac{1}{N-1}\Vert X_cw \Vert^2 = w^\mathsf{T}Cw. \qquad (10)
$$

### 2.2. Thành phần chính thứ nhất: bài toán cực đại phương sai

**Định lý 2.** Nghiệm của bài toán

$$
\max_{\Vert w \Vert = 1} w^\mathsf{T}Cw \qquad (11)
$$

là vectơ riêng $v_1$ ứng với trị riêng lớn nhất $\lambda_1$ của $C$, và giá trị cực đại bằng $\lambda_1$.

*Chứng minh.* Chéo hóa $C = V\Lambda V^\mathsf{T}$ và đặt $y = V^\mathsf{T}w$, thì $\Vert y \Vert = 1$ và $w^\mathsf{T}Cw = \sum_i \lambda_i y_i^2 \le \lambda_1\sum_i y_i^2 = \lambda_1$, dấu bằng khi $w = v_1$. $∎$

Thành phần thứ $j$ là nghiệm của (11) với thêm ràng buộc $w \perp v_1, \dots, v_{j-1}$; lập luận tương tự (cho $y_1 = \dots = y_{j-1} = 0$) cho nghiệm $v_j$. Tổng quát, $\mathrm{span}(v_1, \dots, v_k)$ cực đại tổng phương sai $\mathrm{tr}(W^\mathsf{T}CW)$ trên mọi $W \in \mathbb{R}^{D \times k}$ có cột trực chuẩn; đây cũng là hệ quả của Định lý 5 ở Phần 3 áp dụng cho $X_c$.

### 2.3. PCA là SVD của ma trận đã tâm hóa

**Định lý 3.** Gọi $X_c = U\Sigma V^\mathsf{T}$ là SVD của ma trận đã tâm hóa. Khi đó

$$
C = \frac{1}{N-1}V\Sigma^\mathsf{T}\Sigma V^\mathsf{T}, \qquad (12)
$$

tức các vectơ kỳ dị phải $v_i$ của $X_c$ là vectơ riêng của $C$, với trị riêng

$$
\lambda_i = \frac{\sigma_i^2}{N-1}. \qquad (13)
$$

*Chứng minh.* $X_c^\mathsf{T}X_c = V\Sigma^\mathsf{T}U^\mathsf{T}U\Sigma V^\mathsf{T} = V(\Sigma^\mathsf{T}\Sigma)V^\mathsf{T}$, chia cho $N - 1$. Đây là một phép chéo hóa trực giao của $C$. $∎$

**Trong code.** Lớp `PCA` kế thừa `TruncatedSVD`: học $\mu$ trên tập fit, lập $X_c^\mathsf{T}X_c = (N-1)C$ (không chia cho $N - 1$) rồi chạy đúng orthogonal iteration như nhánh SVD. `explained_variance_` được đặt bằng $\sigma_i^2/(N-1)$ theo (13). Dữ liệu mới trừ đúng $\mu$ đã học, không tự tính lại mean. ("Tập fit" là train khi chọn $k$, và train + validation ở lần fit cuối trước khi đánh giá test; quy ước này áp dụng cho mọi tham số học được trong tài liệu.)

### 2.4. Các điểm PCA không tương quan

Điểm PCA là $Z = X_cV_k$ với $V_k = [v_1 \cdots v_k]$.

**Mệnh đề 4.** Các cột của $Z$ có trung bình 0 và

$$
\frac{1}{N-1}Z^\mathsf{T}Z = \mathrm{diag}(\lambda_1, \dots, \lambda_k). \qquad (14)
$$

*Chứng minh.* $\mathbf{1}^\mathsf{T}Z = (\mathbf{1}^\mathsf{T}X - N\mu^\mathsf{T})V_k = 0$ theo (8). Dùng $X_cV_k = U_k\Sigma_k$ (từ (2)): $Z^\mathsf{T}Z = \Sigma_kU_k^\mathsf{T}U_k\Sigma_k = \Sigma_k^2$, rồi áp dụng (13). $∎$

Vậy PCA không chỉ đổi hệ trục mà còn **khử tương quan**: hai tọa độ bất kỳ của $Z$ có hiệp phương sai mẫu bằng 0.

### 2.5. Tỉ lệ phương sai giữ lại (score của PCA)

Tổng phương sai là $\mathrm{tr}(C) = \frac{1}{N-1}\Vert X_c \Vert_F^2$ (theo (7)). Khi tổng này khác 0, tỉ lệ phương sai giữ lại bởi $k$ thành phần đầu là

$$
\mathrm{score}_{\mathrm{PCA}}(k) = \frac{\sum_{i \le k}\lambda_i}{\sum_i \lambda_i} = \frac{\sum_{i \le k}\sigma_i^2}{\Vert X_c \Vert_F^2}. \qquad (15)
$$

Mẫu số có thể tính từ $X$ mà không lập $X_c$:

$$
\Vert X_c \Vert_F^2 = \Vert X \Vert_F^2 - N\Vert \mu \Vert^2, \qquad (16)
$$

vì $X^\mathsf{T}\mathbf{1} = N\mu$. Trên train: $\Vert X_c \Vert_F^2 = 3.591 - 103{,}2 = 3.487{,}8$. Code tính trực tiếp tổng bình phương của $X - \mu$ và cho cùng kết quả.

### 2.6. Vì sao phải tâm hóa

Nếu làm SVD thẳng trên $X$ (cách làm này còn gọi là LSA), hướng $v_1$ cực đại $\Vert Xw \Vert^2$ chứ không phải phương sai. Hai đại lượng liên hệ qua

$$
\frac{1}{N}X^\mathsf{T}X = \frac{1}{N}X_c^\mathsf{T}X_c + \mu\mu^\mathsf{T}. \qquad (17)
$$

*Chứng minh.* $X = X_c + \mathbf{1}\mu^\mathsf{T}$, và các số hạng chéo bằng 0 vì $X_c^\mathsf{T}\mathbf{1} = N\mu - N\mu = 0$. $∎$

Số hạng $\mu\mu^\mathsf{T}$ có hạng không quá một và tác động theo hướng trung bình $\mu$. Với mọi hướng đơn vị $w$, công thức (17) cho

$$
\frac{1}{N}\Vert Xw \Vert^2 = \frac{N-1}{N}w^\mathsf{T}Cw + (w^\mathsf{T}\mu)^2. \qquad (18)
$$

Vì vậy SVD không tâm hóa tối ưu moment bậc hai quanh gốc, còn PCA tối ưu phương sai quanh trung bình. Nếu số hạng trung bình đủ lớn, hướng kỳ dị đầu có thể nghiêng mạnh về phía $\mu$; tính không âm của TF-IDF không bảo đảm điều này luôn xảy ra. Với $X$ không âm và khác 0, có thể chọn $u_1, v_1$ không âm, nên các điểm chiếu đầu tiên đều không âm; nhưng độ lớn của chúng vẫn có thể giúp phân biệt các nhóm tin nhắn.

Tâm hóa là trừ vị trí trung bình, không phải chiếu bỏ hướng $\mu$, nên các thành phần PCA không nhất thiết trực giao với $\mu$. Trên dữ liệu của đồ án, notebook đo được $\vert \cos(v_1^{\mathrm{SVD}}, \mu) \vert = 0{,}989$: hướng mạnh nhất của SVD gần như chính là hướng của "tin nhắn trung bình".

---

## PHẦN 3: ĐỊNH LÝ ECKART–YOUNG–MIRSKY

### 3.1. Phát biểu

Cho $A = \sum_{i=1}^{r}\sigma_iu_iv_i^\mathsf{T}$ và $k \lt r$. Đặt

$$
A_k = \sum_{i=1}^{k}\sigma_iu_iv_i^\mathsf{T} = U_k\Sigma_kV_k^\mathsf{T}. \qquad (19)
$$

**Định lý 5 (Eckart–Young 1936, Mirsky 1960).** Với mọi $B$ có $\mathrm{rank}(B) \le k$,

$$
\Vert A - B \Vert_F^2 \ \ge \ \Vert A - A_k \Vert_F^2 \ = \ \sum_{i=k+1}^{r}\sigma_i^2. \qquad (20)
$$

Đây chính là **loss** của SVD trong đồ án: sai số tái tạo khi chỉ giữ $k$ chiều. Định lý nói rằng không có ma trận hạng $k$ nào có loss nhỏ hơn $A_k$.

### 3.2. Chứng minh đẳng thức

$A - A_k = \sum_{i \gt k}\sigma_iu_iv_i^\mathsf{T}$ là tổng các ma trận hạng một trực giao, nên theo lập luận dẫn đến (7), $\Vert A - A_k \Vert_F^2 = \sum_{i \gt k}\sigma_i^2$. $∎$

Ngoài ra $A_k = AV_kV_k^\mathsf{T}$, vì $AV_k = U_k\Sigma_k$ theo (2). Tức là $A_k$ là phép chiếu trực giao các hàng của $A$ lên $\mathrm{span}(v_1, \dots, v_k)$.

**Đồng nhất thức phần dư.** Với mọi $V \in \mathbb{R}^{n \times k}$ có cột trực chuẩn,

$$
\Vert A - AVV^\mathsf{T} \Vert_F^2 = \Vert A \Vert_F^2 - \Vert AV \Vert_F^2. \qquad (21)
$$

*Chứng minh.* $P = VV^\mathsf{T}$ là phép chiếu trực giao. Với mỗi hàng $a^\mathsf{T}$ của $A$, theo Pythagoras $\Vert a \Vert^2 = \Vert Pa \Vert^2 + \Vert a - Pa \Vert^2$ và $\Vert Pa \Vert = \Vert V^\mathsf{T}a \Vert$; cộng theo mọi hàng. $∎$

**Trong code.** `loss()` tính sai số tái tạo bằng (21): $\Vert X \Vert_F^2 - \sum_{j \le k}\sigma_j^2$, không cần lập ma trận phần dư. Lưu ý (21) đúng với **mọi** $V$ trực chuẩn, nên so (21) với cách tính trực tiếp không kiểm tra được SVD có đúng hay không. Việc kiểm tra SVD đúng dựa vào phần dư $\Vert Av_j - \hat\lambda_jv_j \Vert$ (mục 4.4) và các test đối chiếu với `np.linalg.svd`/`eigh`. Phép so với 100 hướng ngẫu nhiên trong notebook chỉ minh họa (20): không gian SVD cho loss nhỏ hơn hẳn (2.043 so với 3.232).

### 3.3. Chứng minh tính tối ưu

**Bổ đề 3 (thương Rayleigh trên không gian con).** Cho $S$ đối xứng cỡ $n \times n$ với trị riêng $\lambda_1 \ge \dots \ge \lambda_n$ và vectơ riêng trực chuẩn $q_1, \dots, q_n$. Nếu $W$ là không gian con có $\dim W = n - k$, thì $W$ chứa một hệ trực chuẩn $w_1, \dots, w_{n-k}$ với

$$
\sum_{l=1}^{n-k}w_l^\mathsf{T}Sw_l \ \ge \ \sum_{l=1}^{n-k}\lambda_{k+l}.
$$

*Chứng minh.* Quy nạp theo $l$. Giả sử đã chọn được $w_1, \dots, w_{l-1}$ trực chuẩn trong $W$. Không gian $W_l = W \cap \lbrace w_1, \dots, w_{l-1} \rbrace^\perp$ có số chiều $\ge n - k - l + 1$, còn $E_l = \mathrm{span}(q_1, \dots, q_{k+l})$ có số chiều $k + l$. Tổng hai số chiều lớn hơn $n$, nên $W_l \cap E_l$ chứa một vectơ đơn vị $w_l$. Viết $w_l = \sum_{i \le k+l}c_iq_i$ với $\sum c_i^2 = 1$, ta có $w_l^\mathsf{T}Sw_l = \sum_{i \le k+l}\lambda_ic_i^2 \ge \lambda_{k+l}$. Cộng các bất đẳng thức với $l = 1, \dots, n - k$. $∎$

*Chứng minh Định lý 5.* Lấy $B$ có $\mathrm{rank}(B) \le k$. Hạt nhân $\ker B$ có số chiều $\ge n - k$; chọn $W \subset \ker B$ với $\dim W = n - k$. Với $w \in W$ thì $Bw = 0$ nên $(A - B)w = Aw$. Gọi $w_1, \dots, w_{n-k}$ là hệ trong Bổ đề 3 (với $S = A^\mathsf{T}A$, trị riêng $\sigma_1^2 \ge \dots \ge \sigma_n^2$) và bổ sung thành cơ sở trực chuẩn $w_1, \dots, w_n$ của $\mathbb{R}^n$. Chuẩn Frobenius không đổi khi đổi cơ sở trực chuẩn, nên

$$
\Vert A - B \Vert_F^2 = \sum_{l=1}^{n}\Vert (A - B)w_l \Vert^2 \ \ge \ \sum_{l=1}^{n-k}\Vert Aw_l \Vert^2 = \sum_{l=1}^{n-k}w_l^\mathsf{T}A^\mathsf{T}Aw_l \ \ge \ \sum_{i=k+1}^{n}\sigma_i^2 = \sum_{i=k+1}^{r}\sigma_i^2. \qquad (22)
$$

$∎$

**Nhận xét.** Chứng minh chỉ dùng hai sự kiện: $B$ hạng thấp nên có hạt nhân lớn, và trên hạt nhân đó $A - B$ trùng với $A$. Vì vậy không ma trận hạng $k$ nào tránh được phần năng lượng $\sum_{i \gt k}\sigma_i^2$.

### 3.4. Ý nghĩa đối với đồ án

- Áp dụng cho $X$: trong mọi không gian con $k$ chiều, phép chiếu lên $\mathrm{span}(v_1, \dots, v_k)$ giữ được nhiều năng lượng nhất. **Score** của SVD là phần năng lượng đó, $\sum_{i \le k}\sigma_i^2 / \Vert X \Vert_F^2$.
- Áp dụng cho $X_c$: PCA giữ nhiều phương sai nhất (score (15)).
- Số liệu trên train, với k = 10 / 50 / 100 / 150 / 300 / 500: score của SVD là 10,6% / 28,9% / 43,1% / 52,9% / 71,9% / 86,4%, của PCA là 8,2% / 26,9% / 41,5% / 51,6% / 71,1% / 86,0%. Ở k = 100, loss của SVD là 2.043, trong khi chiếu lên 100 hướng ngẫu nhiên cho loss 3.232. Trong các phép chiếu trực giao cùng số chiều, không gian SVD cho loss nhỏ nhất; nếu có các $\sigma$ bằng nhau ở ranh giới $k$ thì không gian tối ưu không duy nhất.
- Định lý chỉ nói về sai số tái tạo, **không nói gì về phân loại**. Một hướng mang ít năng lượng vẫn có thể phân biệt spam tốt. Vì vậy $k$ phải được chọn bằng score của bộ phân loại trên validation (mục 8.5), không phải bằng năng lượng.

---

## PHẦN 4: TÍNH $V_k$ BẰNG ORTHOGONAL ITERATION

Phần này giải thích hàm `top_eigenvectors` trong [src/decomposition.py](src/decomposition.py): tìm $k$ vectơ riêng lớn nhất của $A = X^\mathsf{T}X$ (hoặc $X_c^\mathsf{T}X_c$) chỉ bằng phép nhân ma trận và phân tích QR.

### 4.1. Power iteration (k = 1)

Viết vectơ khởi tạo ngẫu nhiên $q_0 = \sum_j c_jv_j$ theo các vectơ riêng của $A$. Nhân $t$ lần với $A$:

$$
A^tq_0 = \sum_j c_j\lambda_j^tv_j = \lambda_1^t\Big(c_1v_1 + \sum_{j \ge 2}c_j\Big(\frac{\lambda_j}{\lambda_1}\Big)^tv_j\Big). \qquad (23)
$$

Nếu $\lambda_1 \gt \lambda_2$ và $c_1 \ne 0$ (xảy ra với xác suất 1 khi $q_0$ ngẫu nhiên), sau khi chuẩn hóa, $A^tq_0$ tiến về $\pm v_1$ với tốc độ $(\lambda_2/\lambda_1)^t$.

### 4.2. Orthogonal iteration (k vectơ)

Bắt đầu từ $Q_0 \in \mathbb{R}^{D \times k}$ có cột trực chuẩn ngẫu nhiên, lặp lại phép phân tích QR của $AQ_t$:

$$
Q_{t+1}R_{t+1} = AQ_t. \qquad (24)
$$

Giả sử $\lambda_k \gt \lambda_{k+1}$ và $V_k^\mathsf{T}Q_0$ khả nghịch (xảy ra với xác suất 1 khi $Q_0$ ngẫu nhiên). Khi đó mọi $R_t$ khả nghịch nên $\mathrm{span}(Q_t) = \mathrm{span}(A^tQ_0)$, và theo lập luận (23), không gian con này tiến về $\mathrm{span}(v_1, \dots, v_k)$ với tốc độ $(\lambda_{k+1}/\lambda_k)^t$. Hơn nữa, $j$ cột đầu của $Q_t$ chính là kết quả của cùng phép lặp với $j$ cột (vì $R_t$ tam giác trên), nên khi các trị riêng phân biệt, cột thứ $j$ tiến về $\pm v_j$. QR có hai vai trò: giữ các cột trực chuẩn, và ngăn mọi cột cùng đổ về $v_1$ như khi chỉ nhân $A$ liên tiếp. Code còn đổi dấu cột theo dấu đường chéo của $R$ để các cột không đổi dấu qua các vòng.

### 4.3. Ước lượng trị riêng và điều kiện dừng

Sau mỗi vòng, trị riêng được ước lượng bằng thương Rayleigh $\hat\lambda_j = q_j^\mathsf{T}Aq_j$. Vòng lặp dừng khi

$$
\max_j \big\vert \hat\lambda_j^{(t)} - \hat\lambda_j^{(t-1)} \big\vert \lt 10^{-8} \hat\lambda_1, \qquad (25)
$$

hoặc khi đã chạy đủ 5.000 vòng; trường hợp sau sẽ in cảnh báo. Khi đó $\sigma_j = \sqrt{\hat\lambda_j}$ và $V_k = Q$.

Thương Rayleigh chính xác hơn vectơ: nếu $q = (\cos\theta) v_j + (\sin\theta) v_\perp$ với $v_\perp$ là vectơ riêng khác ứng với $\lambda_\perp$, thì

$$
q^\mathsf{T}Aq - \lambda_j = \sin^2\theta \cdot (\lambda_\perp - \lambda_j), \qquad (26)
$$

tức sai số trị riêng tỉ lệ với **bình phương** sai số góc. Vì vậy bộ test (chạy với ngưỡng chặt $10^{-14}$ trên ma trận nhỏ $40 \times 8$) so $\sigma$ với NumPy tới $10^{-8}$, còn không gian con chỉ so tới $10^{-6}$.

### 4.4. Áp dụng trên dữ liệu SMS

- Số vòng lặp trên train (fit riêng từng k): SVD cần 263 / 1.352 / 2.414 / 1.843 / 2.980 / 3.410 vòng và PCA cần 341 / 893 / 2.405 / 2.541 / 3.886 / 4.847 vòng với k = 10 / 50 / 100 / 150 / 300 / 500 (đủ 9 giá trị của k nằm trong `validation_metrics.csv`). Các giá trị kỳ dị đứng cạnh nhau rất sát (chẳng hạn $\sigma_{99} \approx 2{,}888$ và $\sigma_{100} \approx 2{,}875$, nên $\lambda_{100}/\lambda_{99} \approx 0{,}991$). Các tỉ số $\lambda_{j+1}/\lambda_j$ gần 1 và điều kiện dừng (25) theo dõi mọi $\hat\lambda_j$, nên (24) hội tụ chậm. Số vòng không tăng đều theo k vì nó phụ thuộc vào các tỉ số này, nhất là ở gần ranh giới $k$.
- Mỗi vòng code chỉ nhân $A$ với $Q$ một lần: tích $AQ_t$ vừa cho thương Rayleigh $\hat\lambda_j$ của vòng này, vừa là đầu vào của phép QR ở vòng sau. Thời gian mỗi vòng vì vậy gồm một phép nhân $D \times D$ với $D \times k$ và một phép QR của ma trận $D \times k$, cùng tăng theo $k$.
- Theo mục 4.2, $j$ cột đầu của $Q_t$ chính là kết quả của phép lặp với $j$ cột. Notebook (mục 7.2) kiểm tra hệ quả này: score tính từ $k$ giá trị kỳ dị đầu của lần fit $k = 500$ khớp với lần fit riêng cho từng $k$, chênh lệch lớn nhất cỡ $5 \cdot 10^{-9}$ (SVD) và $1 \cdot 10^{-9}$ (PCA); bảng trong notebook làm tròn tới 6 chữ số nên in ra 0,000000.
- Notebook kiểm tra phần dư $\max_j \Vert Av_j - \hat\lambda_jv_j \Vert / \hat\lambda_1$ với $A = X^\mathsf{T}X$ (SVD) hoặc $A = X_c^\mathsf{T}X_c$ (PCA): cỡ $2 \cdot 10^{-5}$ và $3{,}5 \cdot 10^{-5}$.
- Bộ phân loại phía sau chỉ phụ thuộc vào **không gian con** $\mathrm{span}(V_k)$, không phụ thuộc cách chọn cơ sở trực chuẩn trong đó. Nếu $Z' = ZO$ với $O$ là ma trận trực giao, đặt $w' = O^\mathsf{T}w$ thì $Z'w' = Zw$ và $\Vert w' \Vert = \Vert w \Vert$, nên mô hình (36) và loss (37) ở Phần 7 đều không đổi. Do đó các $v_j$ có trị riêng gần bằng nhau có thể xoay lẫn nhau mà không ảnh hưởng kết quả phân loại.

---

## PHẦN 5: LDA — GIẢM CHIỀU CÓ DÙNG NHÃN

SVD và PCA chọn hướng theo năng lượng hoặc phương sai, không nhìn nhãn. Phần này giải thích lớp `LDA` trong [src/decomposition.py](src/decomposition.py): Linear Discriminant Analysis của Fisher, chọn hướng chiếu sao cho hai lớp tách nhau nhiều nhất. Ở đây LDA chỉ dùng như một bước giảm chiều; bộ phân loại phía sau vẫn là Logistic Regression.

### 5.1. Ma trận phân tán và tỉ số Fisher

Gọi $\mathcal{C}_{\mathrm{ham}}$, $\mathcal{C}_{\mathrm{spam}}$ là tập chỉ số của hai lớp trong tập fit, có $N_{\mathrm{ham}}$ và $N_{\mathrm{spam}}$ tin. Đặt

$$
\mu_c = \frac{1}{N_c}\sum_{i \in \mathcal{C}_c}x_i, \qquad S_W = \sum_{c \in \lbrace \mathrm{ham}, \mathrm{spam} \rbrace}\ \sum_{i \in \mathcal{C}_c}(x_i - \mu_c)(x_i - \mu_c)^\mathsf{T}, \qquad (27)
$$

$$
d = \mu_{\mathrm{spam}} - \mu_{\mathrm{ham}}, \qquad S_B = dd^\mathsf{T}. \qquad (28)
$$

$S_W$ (ma trận phân tán trong lớp) đo độ "dày" của từng lớp quanh tâm của nó; $S_B$ (ma trận phân tán giữa hai lớp) đo khoảng cách giữa hai tâm. Cả hai đối xứng và nửa xác định dương theo Bổ đề 1, vì $S_W = \tilde{X}^\mathsf{T}\tilde{X}$ với $\tilde{X}$ là ma trận mà mỗi hàng $x_i$ đã trừ tâm lớp của nó, còn $S_B = dd^\mathsf{T}$.

Chiếu lên hướng $w$: $z_i = w^\mathsf{T}x_i$. Trong lớp $c$, mean của $z$ là $m_c = w^\mathsf{T}\mu_c$ và tổng bình phương độ lệch là $s_c^2 = \sum_{i \in \mathcal{C}_c}\big(w^\mathsf{T}(x_i - \mu_c)\big)^2$. Cộng hai lớp được $s_{\mathrm{ham}}^2 + s_{\mathrm{spam}}^2 = w^\mathsf{T}S_Ww$, còn $(m_{\mathrm{spam}} - m_{\mathrm{ham}})^2 = (w^\mathsf{T}d)^2 = w^\mathsf{T}S_Bw$. **Tỉ số Fisher** là

$$
J(w) = \frac{(m_{\mathrm{spam}} - m_{\mathrm{ham}})^2}{(s_{\mathrm{ham}}^2 + s_{\mathrm{spam}}^2)/N} = N\frac{w^\mathsf{T}S_Bw}{w^\mathsf{T}S_Ww}. \qquad (29)
$$

Mẫu số là phương sai trong lớp (gộp hai lớp), nên $J$ cho biết bình phương khoảng cách hai tâm bằng bao nhiêu lần phương sai đó. Nhiều sách định nghĩa $J$ không có hệ số $N$; hệ số này không đổi hướng $w$ tốt nhất, nhưng giúp so $J$ giữa hai tập có số tin khác nhau (train 3.611 tin, validation 774 tin). $J(cw) = J(w)$ với mọi $c \ne 0$, nên chỉ **hướng** của $w$ là quan trọng. Code: `fisher_ratio(z, y)` tính vế giữa của (29) trực tiếp từ $z$, nên dùng được cho cả tập fit lẫn validation.

### 5.2. Nghiệm đóng

**Định lý 6.** Nếu $S_W$ xác định dương thì với mọi $w \ne 0$,

$$
J(w) \le N d^\mathsf{T}S_W^{-1}d, \qquad (30)
$$

và dấu bằng xảy ra khi và chỉ khi $w = cS_W^{-1}d$ với $c \ne 0$.

*Chứng minh.* Chéo hóa $S_W = Q\Lambda Q^\mathsf{T}$ (Bổ đề 2) với mọi $\lambda_j \gt 0$, rồi đặt $S_W^{1/2} = Q\Lambda^{1/2}Q^\mathsf{T}$: ma trận này đối xứng, khả nghịch và $S_W^{1/2}S_W^{1/2} = S_W$. Đặt $a = S_W^{1/2}w$ và $b = S_W^{-1/2}d$. Theo bất đẳng thức Cauchy–Schwarz,

$$
(w^\mathsf{T}d)^2 = (a^\mathsf{T}b)^2 \le \Vert a \Vert^2\Vert b \Vert^2 = (w^\mathsf{T}S_Ww)(d^\mathsf{T}S_W^{-1}d).
$$

Chia hai vế cho $w^\mathsf{T}S_Ww \gt 0$ rồi nhân với $N$ được (30). Dấu bằng khi $a$ cùng phương với $b$, tức $S_W^{1/2}w = cS_W^{-1/2}d$, hay $w = cS_W^{-1}d$. $∎$

**Nhìn theo mạch loss → tối ưu.** Vì $J$ không đổi khi nhân $w$ với một hằng số, có thể cố định tử số $w^\mathsf{T}d = 1$. Khi đó cực đại $J$ tương đương cực tiểu **loss** là độ phân tán trong lớp:

$$
\min_{w^\mathsf{T}d = 1}\ w^\mathsf{T}S_Ww. \qquad (31)
$$

Nhân tử Lagrange cho $2S_Ww = \nu d$, tức $w \propto S_W^{-1}d$, khớp Định lý 6. Khác với SVD/PCA (lặp đến khi hội tụ) và Logistic Regression (gradient descent), bước tối ưu của LDA chỉ là **giải một hệ tuyến tính**.

### 5.3. Hai lớp chỉ cho một chiều

LDA nhiều chiều tìm các nghiệm của bài toán trị riêng suy rộng $S_Bw = \lambda S_Ww$, tức $S_W^{-1}dd^\mathsf{T}w = \lambda w$. Ma trận $S_W^{-1}dd^\mathsf{T}$ có hạng 1, nên chỉ có **một** trị riêng khác 0, $\lambda = d^\mathsf{T}S_W^{-1}d$, ứng với $w = S_W^{-1}d$ (đúng hướng đạt dấu bằng trong (30)). Tổng quát, với $C$ lớp và mean chung $\mu$, $S_B = \sum_c N_c(\mu_c - \mu)(\mu_c - \mu)^\mathsf{T}$ là tổng của $C$ ma trận hạng 1 với ràng buộc $\sum_c N_c(\mu_c - \mu) = 0$, nên có hạng không quá $C - 1$: **LDA cho tối đa $C - 1$ chiều**. (Với $C = 2$, $S_B$ dạng tổng quát này bằng $\frac{N_{\mathrm{ham}}N_{\mathrm{spam}}}{N}dd^\mathsf{T}$, chỉ khác (28) một hằng số.) Bài toán spam có $C = 2$ nên LDA cho đúng **1 chiều**, không có "k" để chọn như SVD/PCA.

### 5.4. $S_W$ suy biến và shrinkage

Định lý 6 cần $S_W$ khả nghịch, nhưng trên TF-IDF điều này không đúng. Nếu hai từ $a$, $b$ luôn xuất hiện cùng nhau với cùng trọng số trong mọi tin của tập fit (hai cột của $X$ giống hệt nhau), thì với $v = e_a - e_b$ ta có $x_i^\mathsf{T}v = 0$ với mọi $i$, nên $v^\mathsf{T}S_Wv = \sum_i \big((x_i - \mu_c)^\mathsf{T}v\big)^2 = 0$, tức $S_Wv = 0$. Trên train, notebook (mục 8) tìm được đúng hai cặp như vậy: (*2lands*, *suite342*) và (*redeemed*, *un*). Vậy $S_W$ có ít nhất hai hướng ứng với trị riêng 0 và không khả nghịch.

Cách xử lý của đồ án là **shrinkage**: cộng $\varepsilon I$ vào $S_W$. Viết $S_W = \sum_j\lambda_jq_jq_j^\mathsf{T}$ với $\lambda_j \ge 0$ (Bổ đề 2):

$$
w_\varepsilon = (S_W + \varepsilon I)^{-1}d = \sum_{j=1}^{D}\frac{q_j^\mathsf{T}d}{\lambda_j + \varepsilon}q_j, \qquad \varepsilon \gt 0. \qquad (32)
$$

- $S_W + \varepsilon I$ có mọi trị riêng $\ge \varepsilon \gt 0$ nên luôn khả nghịch. Code giải hệ $(S_W + \varepsilon I)w = d$ bằng `np.linalg.solve`.
- $w_\varepsilon$ là nghiệm của (31) khi thay $S_W$ bằng $S_W + \varepsilon I$, tức loss có thêm phạt $\varepsilon\Vert w \Vert^2$: cùng ý tưởng với phạt L2 của Logistic Regression ở (37).
- Hướng $q_j$ có $\lambda_j$ nhỏ là hướng mà các tin trong cùng lớp gần như trùng nhau **trên tập fit**. Không shrinkage, các hướng này được nhân với $1/\lambda_j$ rất lớn, nên $J$ trên tập fit rất cao nhưng không lặp lại trên dữ liệu mới: đó là overfit. Shrinkage thay $1/\lambda_j$ bằng $1/(\lambda_j + \varepsilon)$, chặn hệ số của các hướng này ở mức $1/\varepsilon$.
- Hai đầu: khi $\varepsilon \to \infty$ thì $\varepsilon w_\varepsilon \to d$, hướng chiếu chỉ còn là đường nối hai tâm; khi $\varepsilon \to 0$ thì hệ số của các hướng có $\lambda_j$ nhỏ nhưng khác 0 tăng lên rất lớn, ta quay về LDA gốc và dễ overfit nhất. (Với hai cặp cột giống nhau ở trên, $d^\mathsf{T}v = 0$, nên các hướng có trị riêng bằng 0 có hệ số 0 trong (32).)

$\varepsilon$ được chọn trên validation trong lưới $\lbrace 0{,}01; 0{,}1; 1; 10; 100 \rbrace$. Trên train, trị riêng lớn nhất của $S_W$ là 42,6 (tính bằng `top_eigenvectors` với $k = 1$) và trị riêng trung bình là $\mathrm{tr}(S_W)/D = 3{,}47$. Lưới vì vậy đi từ mức nhỏ hơn hẳn phần lớn trị riêng (shrinkage gần như không tác động) tới mức lớn hơn trị riêng lớn nhất ($w_\varepsilon$ gần với $d$). Quy tắc chọn ở mục 8.5.

**Vì sao không dùng PCA → LDA?** Một cách khác để tránh $S_W$ suy biến là chiếu xuống $k$ chiều bằng PCA rồi mới làm LDA. Cách này phải chọn thêm $k$, và PCA bỏ đúng các hướng phương sai nhỏ, trong khi thực nghiệm (mục 9.2) cho thấy các hướng đó vẫn mang tín hiệu spam: SVD và PCA ở $k = 500$ vẫn kém bản đủ 1.000 chiều. Shrinkage giữ cả 1.000 chiều, chỉ có một tham số và vẫn có nghiệm đóng.

**Liên hệ với scikit-learn.** `LinearDiscriminantAnalysis(solver="lsqr", shrinkage=α)` dùng ma trận hiệp phương sai $\Sigma = S_W/N$ và shrinkage dạng $(1 - \alpha)\Sigma + \alpha\frac{\mathrm{tr}(\Sigma)}{D}I$. Nhân với $N/(1 - \alpha)$ thì được $S_W + \frac{\alpha}{1 - \alpha}\frac{\mathrm{tr}(S_W)}{D}I$, nên hai cách cho cùng hướng khi $\alpha = \varepsilon/(\varepsilon + \mathrm{tr}(S_W)/D)$. Notebook (mục 10.3) và `tests/test_decomposition.py` dùng đúng quan hệ này để đối chiếu.

### 5.5. Thang đo và nối với Logistic Regression

Code chia $w_\varepsilon$ cho một hằng số để đặc trưng có trung bình bình phương bằng 1 trên tập fit:

$$
w = \frac{w_\varepsilon}{\sqrt{\frac{1}{N}\sum_{i=1}^{N}(w_\varepsilon^\mathsf{T}x_i)^2}}, \qquad z_i = w^\mathsf{T}x_i, \qquad \sum_{i=1}^{N}z_i^2 = N. \qquad (33)
$$

$J$ không đổi khi chia tỉ lệ, còn $\sum_i z_i^2 = N$ là đúng điều kiện để cận $L \le \frac{1}{2} + \frac{\lambda}{N}$ ở (42) vẫn đúng, nên $\eta = 2$ vẫn an toàn cho pipeline LDA.

Logistic Regression trên một đặc trưng $z$ học hai tham số $\beta$, $b$: $p = \sigma(\beta z + b) = \sigma(\beta w^\mathsf{T}x + b)$. Vậy pipeline LDA cũng là một **bộ phân loại tuyến tính trên không gian từ**, giống pipeline không giảm chiều; khác ở chỗ hướng $w$ do tiêu chí Fisher quyết định, còn gradient descent chỉ học độ dốc $\beta$ và ngưỡng $b$ trên đường thẳng đó.

---

## PHẦN 6: ÁP DỤNG CHO DỮ LIỆU VĂN BẢN

### 6.1. Biểu diễn TF-IDF

Tin nhắn được chuyển về chữ thường rồi tách từ bằng regex `\b\w\w+\b`. Từ điển gồm các từ (unigram) xuất hiện trong ít nhất 2 tin train, giữ 1.000 từ có tổng số lần xuất hiện lớn nhất. Với $\mathrm{tf}_{it}$ là số lần từ $t$ xuất hiện trong tin $i$, $\mathrm{df}_t$ là số tin train chứa $t$:

$$
\tilde{x}_{it} = (1 + \log\mathrm{tf}_{it})\Big(\log\frac{1 + N}{1 + \mathrm{df}_t} + 1\Big), \qquad x_i = \frac{\tilde{x}_i}{\Vert \tilde{x}_i \Vert}. \qquad (34)
$$

Công thức của $\tilde{x}_{it}$ dùng khi $\mathrm{tf}_{it} \gt 0$; nếu từ $t$ không có trong tin thì $\tilde{x}_{it} = 0$. Nếu $\tilde{x}_i = 0$ (tin không chứa từ nào trong từ điển) thì giữ $x_i = 0$.

Thừa số $1 + \log\mathrm{tf}$ làm giảm ảnh hưởng của từ lặp nhiều lần; thừa số idf hạ trọng số các từ có trong rất nhiều tin; chuẩn hóa hàng khiến $x_i^\mathsf{T}x_j$ là cosin góc giữa hai tin khác 0. $N$ và $\mathrm{df}_t$ chỉ được tính trên tập fit (mục 2.3). Tin không chứa từ nào trong từ điển thành vectơ 0, nên $\Vert X \Vert_F^2$ bằng số hàng khác 0 chứ không nhất thiết bằng số tin. Trên train, mỗi tin trung bình chỉ dùng khoảng 10 trong 1.000 từ (1,04% phần tử khác 0).

### 6.2. Vì sao chọn công thức tf, idf và chuẩn hóa L2 này

Mỗi thừa số trong (34) có vài cách tính khác trong tài liệu truy hồi thông tin (Manning và cộng sự, chương 6; Salton và Buckley 1988). Gọi $f$ là số lần từ xuất hiện trong tin, $n$ là số từ của tin, $f_{\max}$ là số lần xuất hiện của từ lặp nhiều nhất trong tin.

| Cách tính tf | Công thức | Ưu điểm | Nhược điểm với SMS ngắn |
|---|---|---|---|
| thô | $f$ | giữ đủ số lần lặp | một từ lặp nhiều lần chiếm gần hết độ dài của hàng sau chuẩn hóa |
| nhị phân | 1 nếu $f \gt 0$ | không bị từ lặp lấn át | bỏ hẳn thông tin lặp lại |
| theo độ dài | $f/n$ | so được tin dài và tin ngắn | hệ số $1/n$ chung cho cả hàng bị chuẩn hóa L2 triệt tiêu, nên cho đúng kết quả của tf thô |
| augmented | $0{,}5 + 0{,}5f/f_{\max}$ | bị chặn trong $[0{,}5; 1]$ | mọi từ có mặt nhận ít nhất 0,5; tin ngắn thường có $f_{\max} = 1$ nên gần như nhị phân |
| **logarit (đang dùng)** | $1 + \log f$ | tăng chậm: $f = 1, 2, 4$ cho $1;\ 1{,}69;\ 2{,}39$ | khi hầu hết $f = 1$ thì gần giống nhị phân |

| Cách tính idf | Công thức | Ưu điểm | Nhược điểm |
|---|---|---|---|
| không làm trơn | $\log(N/\mathrm{df})$ | đúng định nghĩa gốc | từ có trong mọi tin bị trọng số 0 |
| xác suất | $\log((N - \mathrm{df})/\mathrm{df})$ | suy ra từ mô hình xác suất (Robertson và Spärck Jones 1976) | âm khi $\mathrm{df} \gt N/2$, không xác định khi $\mathrm{df} = N$ |
| không dùng idf | 1 | đơn giản nhất | từ phổ biến như "to", "you" nặng ngang từ hiếm |
| **làm trơn (đang dùng)** | $\log((1 + N)/(1 + \mathrm{df})) + 1$ | luôn dương, không chia cho 0, từ phổ biến vẫn được giữ với trọng số nhỏ | số hạng $+1$ thu hẹp khoảng cách giữa từ hiếm và từ phổ biến |

**Chuẩn hóa L2** có hai lý do. Thứ nhất, $x_i^\mathsf{T}x_j$ trở thành cosin giữa hai tin, nên tin dài và tin ngắn được so trên cùng thang. Thứ hai, $\Vert x_i \Vert \le 1$ là điều kiện để chứng minh $\eta = 2$ an toàn ở (42); vì vậy mọi biến thể đều giữ chuẩn hóa L2. Có một hệ quả: với chuẩn hóa L2, tf theo độ dài cho **đúng** cùng ma trận với tf thô, vì nhân cả hàng với $1/n$ không đổi hướng của hàng (`tests/test_tfidf.py` kiểm tra điều này).

**Đặc điểm của dữ liệu.** Trên train, tin nhắn rất ngắn: trung vị 11 từ, 90% số tin có không quá 27 từ. Trong 37.726 cặp (tin, từ) khác 0, chỉ 7,9% có $f \ge 2$ và $f$ lớn nhất là 18, nên các cách tính tf chỉ khác nhau ở một phần nhỏ phần tử của $X$. Từ có df lớn nhất là "to" (1.120/3.611 tin), nhỏ hơn $N/2 = 1.806$, nên trên vocabulary này idf xác suất chưa bị âm và idf không làm trơn chưa cho từ nào trọng số 0. idf làm trơn nằm trong $[2{,}170; 7{,}806]$, tức từ hiếm nhất nặng gấp khoảng 3,6 lần từ phổ biến nhất.

**Thí nghiệm trên validation.** Notebook (mục 3.2 và 7.4) đổi **một thành phần mỗi lần** (4 cách tính tf khác với idf làm trơn, 3 cách tính idf khác với tf logarit) và so macro-F1 validation với cấu hình mặc định bằng chênh lệch bootstrap có ghép cặp (mục 8.4). Quy tắc ghi trước khi chạy: chỉ đổi công thức nếu cả khoảng 95% của chênh lệch nằm trên 0. Không biến thể nào đạt quy tắc này. Với bản không giảm chiều (mục 3.2), cao nhất là tf nhị phân: 0,9252 so với 0,9215, chênh +0,0036, khoảng $[-0{,}0077; 0{,}0172]$. Với SVD $k = 150$ (mục 7.4), cao nhất lại là tf augmented: 0,9141 so với 0,9112, chênh +0,0031, khoảng $[-0{,}0120; 0{,}0198]$, còn tf nhị phân chỉ hơn 0,0002. Biến thể cao nhất đổi theo cấu hình và mọi khoảng đều chứa hoặc chạm 0, nên em giữ tf logarit, idf làm trơn và chuẩn hóa L2.

### 6.3. Chiếu tin nhắn mới

Với tin mới $x$ (đã qua cùng bộ TF-IDF), biểu diễn $k$ chiều là

$$
z = V_k^\mathsf{T}x \quad (\mathrm{SVD}), \qquad z = V_k^\mathsf{T}(x - \mu) \quad (\mathrm{PCA}), \qquad z = w^\mathsf{T}x \quad (\mathrm{LDA}). \qquad (35)
$$

Biểu diễn SVD và LDA là ánh xạ tuyến tính theo $x$; biểu diễn PCA là ánh xạ affine theo $x$, tuyến tính theo $x - \mu$. Cả hai chỉ dùng tham số học từ tập fit. Đặt $y = x$ với SVD và $y = x - \mu$ với PCA. Vì $V_k$ có cột trực chuẩn: $\Vert z \Vert \le \Vert y \Vert$ và $z_i^\mathsf{T}z_j = y_i^\mathsf{T}V_kV_k^\mathsf{T}y_j$. Phép đổi tọa độ bảo toàn tích vô hướng của phần đã chiếu vào không gian con, nhưng nói chung không bảo toàn khoảng cách hay góc giữa các vectơ gốc.

Code giữ nguyên thang tọa độ sau khi chiếu của SVD/PCA (không chuẩn hóa hay "whitening" từng tọa độ) để chúng dùng cùng một mức phạt L2 với bản không giảm chiều; riêng tọa độ của LDA được chia tỉ lệ theo (33). Logistic Regression trên $z$ học một siêu phẳng trong $\mathbb{R}^k$, tương đương với vectơ trọng số $V_k\beta$ nằm trong $\mathrm{span}(V_k)$ của không gian từ gốc; với PCA, phần $-\beta^\mathsf{T}V_k^\mathsf{T}\mu$ được gộp vào hệ số chặn $b$.

---

## PHẦN 7: LOGISTIC REGRESSION — TỪ LOSS FUNCTION ĐẾN GRADIENT DESCENT

Phần này giải thích lớp `LogisticRegressionGD` trong [src/logistic.py](src/logistic.py). Ở đây $X$ là ma trận đặc trưng đưa vào bộ phân loại: TF-IDF (không giảm chiều), $Z$ (SVD/PCA) hoặc cột $z$ một chiều (LDA).

### 7.1. Mô hình

$$
z_i = w^\mathsf{T}x_i + b, \qquad p_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}} = P(y_i = 1 \mid x_i). \qquad (36)
$$

Lấy nghịch đảo: $\log\frac{p_i}{1 - p_i} = z_i$, tức mô hình giả sử log-odds của spam là hàm tuyến tính của đặc trưng. Code: `sigmoid`, `predict_proba`.

### 7.2. Loss function: Binary Cross-Entropy + L2

Mô hình cho xác suất của nhãn quan sát được là $P(y_i \mid x_i) = p_i^{y_i}(1 - p_i)^{1 - y_i}$. Cực đại likelihood $\prod_i P(y_i \mid x_i)$ tương đương cực tiểu trung bình của $-\log$ likelihood. Thêm phạt L2 cho $w$ (không phạt $b$):

$$
J(w, b) = -\frac{1}{N}\sum_{i=1}^{N}\Big[y_i\log p_i + (1 - y_i)\log(1 - p_i)\Big] + \frac{\lambda}{2N}\Vert w \Vert^2. \qquad (37)
$$

Đồ án dùng $\lambda = 1$, cho cùng hàm mục tiêu với bản trước (bản trước viết mức phạt dưới dạng tham số nghịch đảo $1/\lambda = 1$). Khi tính, $p$ được cắt vào $[10^{-12}, 1 - 10^{-12}]$ để tránh $\log 0$. Tại $w = 0, b = 0$, mọi $p_i = 0{,}5$ nên $J = \log 2 \approx 0{,}6931$. Code: `loss`.

### 7.3. Gradient

Đạo hàm sigmoid: $\sigma'(z) = \sigma(z)(1 - \sigma(z))$. Với $\ell_i = -[y_i\log p_i + (1 - y_i)\log(1 - p_i)]$:

$$
\frac{\partial\ell_i}{\partial z_i} = -y_i\frac{p_i(1 - p_i)}{p_i} + (1 - y_i)\frac{p_i(1 - p_i)}{1 - p_i} = p_i - y_i.
$$

Theo quy tắc dây chuyền với $\partial z_i/\partial w = x_i$ và $\partial z_i/\partial b = 1$:

$$
\frac{\partial J}{\partial w} = \frac{1}{N}X^\mathsf{T}(p - y) + \frac{\lambda}{N}w, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N}(p_i - y_i). \qquad (38)
$$

Code: `gradient`.

### 7.4. Tính lồi

Gọi $D'$ là số cột của $X$ ($D' = D = 1.000$ cho bản không giảm chiều, $D' = k$ cho SVD/PCA, $D' = 1$ cho LDA). Đặt $M = [X \ \mathbf{1}]$ và $S = \mathrm{diag}\big(p_i(1 - p_i)\big)$. Ma trận Hessian của $J$ theo $\theta = (w, b)$ là

$$
H = \frac{1}{N}M^\mathsf{T}SM + \frac{\lambda}{N}E, \qquad E = \mathrm{diag}(1, \dots, 1, 0). \qquad (39)
$$

Ở đây $E$ có $D'$ số 1 trên đường chéo (ứng với $w$) và một số 0 (ứng với $b$). Cả hai số hạng đều nửa xác định dương ($S$ có đường chéo không âm), nên $J$ là hàm lồi: mọi điểm có gradient bằng 0 đều là cực tiểu toàn cục. Đây là lý do gradient descent tìm được nghiệm tốt nhất, không bị kẹt ở cực tiểu địa phương.

### 7.5. Gradient descent và cách chọn learning rate

Cập nhật

$$
w \leftarrow w - \eta\frac{\partial J}{\partial w}, \qquad b \leftarrow b - \eta\frac{\partial J}{\partial b}, \qquad (40)
$$

bắt đầu từ $w = 0$, $b = 0$. Mỗi lần cập nhật (40) trên toàn bộ tập fit gọi là một **epoch**. Code: `fit`, lưu $J$ sau mỗi epoch vào `loss_history_`.

**Khi nào $J$ chắc chắn giảm?** Gọi $L$ là hằng số Lipschitz của gradient, tức $\lambda_{\max}(H) \le L$ tại mọi điểm. Khai triển Taylor bậc hai cho

$$
J(\theta - \eta\nabla J) \le J(\theta) - \eta\Big(1 - \frac{L\eta}{2}\Big)\Vert\nabla J\Vert^2, \qquad (41)
$$

nên $J$ giảm sau mỗi bước khi $0 \lt \eta \lt 2/L$ (trừ khi đã ở cực tiểu).

**Chặn $L$.** Vì $p(1 - p) \le 1/4$ nên ma trận $\frac{1}{4}I - S$ nửa xác định dương; ma trận $I - E$ cũng vậy. Từ (39):

$$
L \le \frac{1}{4N}\lambda_{\max}(M^\mathsf{T}M) + \frac{\lambda}{N} \le \frac{1}{4N}\mathrm{tr}(M^\mathsf{T}M) + \frac{\lambda}{N} = \frac{1}{4N}\sum_{i=1}^{N}\big(\Vert x_i \Vert^2 + 1\big) + \frac{\lambda}{N} \le \frac{1}{2} + \frac{\lambda}{N}. \qquad (42)
$$

Bước cuối dùng $\Vert x_i \Vert \le 1$ với TF-IDF. Với các pipeline giảm chiều, (42) vẫn đúng vì chỉ cần $\sum_i \Vert z_i \Vert^2 \le N$: với SVD, $\Vert XV_k \Vert_F^2 \le \Vert X \Vert_F^2 \le N$; với PCA, $\Vert X_cV_k \Vert_F^2 \le \Vert X_c \Vert_F^2 \le \Vert X \Vert_F^2 \le N$ theo (16); với LDA, $\sum_i z_i^2 = N$ theo (33). Vậy $2/L \ge 4/(1 + 2\lambda/N) \approx 4$ cho cả bốn pipeline, và đồ án chọn **$\eta = 2$**.

Trên dữ liệu thật, notebook tính cận $\frac{1}{4N}\lambda_{\max}(M^\mathsf{T}M) + \frac{\lambda}{N} = 0{,}2575$ bằng chính `top_eigenvectors` với $k = 1$ (power iteration), tức $J$ chắc chắn giảm khi $\eta \lt 7{,}77$. Thử nghiệm cho thấy $\eta = 50$ làm loss dao động, $\eta = 0{,}5$ giảm chậm, còn $\eta = 2$ giảm đều và nhanh.

### 7.6. Điều kiện dừng và gradient check

Vòng lặp dừng khi $|J^{(t)} - J^{(t-1)}| \lt 10^{-10}$ hoặc sau 20.000 epoch. Với baseline trên train, GD dừng sau 8.298 epoch, $J$ giảm đều từ 0,6931 xuống 0,1524, và $\Vert\partial J/\partial w\Vert \approx 7 \cdot 10^{-6}$ tại điểm dừng. Bốn mô hình cuối (fit trên train + validation) dừng sau 2.077 (LDA, chỉ có hai tham số) đến 9.765 epoch (bản không giảm chiều).

Để chắc công thức (38) đúng, `gradient_check` so nó với sai phân trung tâm

$$
\frac{\partial J}{\partial\theta_j} \approx \frac{J(\theta + \varepsilon e_j) - J(\theta - \varepsilon e_j)}{2\varepsilon}, \qquad \varepsilon = 10^{-6}, \qquad (43)
$$

có sai số $O(\varepsilon^2)$. Trên 50 tin nhắn và 1.001 tham số, sai số lớn nhất là $2{,}1 \cdot 10^{-9}$, nhỏ hơn ngưỡng $10^{-6}$.

---

## PHẦN 8: SCORE FUNCTION

Loss dùng để **học**; score dùng để **đánh giá**. Code: `predict`, `score` trong `src/logistic.py` và [src/metrics.py](src/metrics.py).

### 8.1. Từ xác suất đến nhãn

Dự đoán $\hat y_i = 1$ (spam) nếu $p_i \ge 0{,}5$, tức $z_i \ge 0$; ngược lại $\hat y_i = 0$. Đếm bốn loại kết quả:

| | Dự đoán ham | Dự đoán spam |
|---|---|---|
| **Thật là ham** | TN | FP (báo nhầm) |
| **Thật là spam** | FN (bỏ sót) | TP |

### 8.2. Các độ đo

$$
\mathrm{accuracy} = \frac{TP + TN}{N}, \qquad P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R} = \frac{2TP}{2TP + FP + FN}. \qquad (44)
$$

$F_1$ là trung bình điều hòa của precision và recall, nên chỉ cao khi cả hai cùng cao. $F_1^{\mathrm{ham}}$ tính bằng cùng công thức khi coi ham là lớp dương (đổi vai TP ↔ TN, FP ↔ FN). Khi mẫu số bằng 0, code quy ước độ đo bằng 0.

$$
F_1^{\mathrm{macro}} = \frac{F_1^{\mathrm{spam}} + F_1^{\mathrm{ham}}}{2}. \qquad (45)
$$

**Vì sao không dùng accuracy để chọn mô hình?** Spam chỉ chiếm 12,4–12,5% mỗi tập, nên mô hình luôn đoán ham đã đạt accuracy khoảng 87,5% mà $F_1^{\mathrm{spam}} = 0$. Macro-F1 cho hai lớp trọng số bằng nhau nên không che được việc bỏ sót spam.

### 8.3. Ví dụ tính tay

Sáu tin nhắn, 2 spam và 4 ham. Giả sử mô hình bắt được 1 spam, bỏ sót 1 spam và báo nhầm 1 ham: TP = 1, FN = 1, FP = 1, TN = 3.

- accuracy = 4/6 ≈ 0,667;
- spam: P = 1/2, R = 1/2, nên $F_1^{\mathrm{spam}} = 0{,}5$;
- ham: P = 3/4, R = 3/4, nên $F_1^{\mathrm{ham}} = 0{,}75$;
- macro-F1 = (0,5 + 0,75)/2 = 0,625.

Ví dụ này có trong notebook (mục 6.5) và trong `tests/test_metrics.py`.

### 8.4. Độ dao động của macro-F1: bootstrap

Validation chỉ có 774 tin, trong đó 96 spam: đoán đúng thêm hay bỏ sót **một** tin spam đã làm macro-F1 đổi khoảng 0,003–0,004. Để biết một chênh lệch có lớn hơn mức dao động do chọn mẫu hay không, đồ án dùng bootstrap theo phân vị. Lấy $B = 1.000$ bộ chỉ số $I_1, \dots, I_B$, mỗi bộ gồm $n$ chỉ số lấy có hoàn lại từ $\lbrace 1, \dots, n \rbrace$ (`np.random.default_rng(42)`), rồi tính

$$
F^{(b)} = F_1^{\mathrm{macro}}\big(y_{I_b}, \hat{y}_{I_b}\big), \qquad b = 1, \dots, B, \qquad (46)
$$

với $\hat{y}$ là dự đoán **đã có**, không huấn luyện lại. Khoảng 95% là phân vị 2,5% và 97,5% của $F^{(1)}, \dots, F^{(B)}$.

Mọi cấu hình dùng **cùng** các bộ $I_b$, nên chênh lệch giữa hai cấu hình $A$ và $B$ được tính theo cặp:

$$
\Delta^{(b)} = F_A^{(b)} - F_B^{(b)}, \qquad b = 1, \dots, B. \qquad (47)
$$

Nếu khoảng 95% của $\Delta$ chứa 0 thì chênh lệch giữa $A$ và $B$ chưa vượt quá mức dao động của tập đánh giá. Ghép cặp quan trọng vì hai cấu hình thường cùng đúng hoặc cùng sai trên những tin dễ và khó, nên $\Delta^{(b)}$ dao động ít hơn nhiều so với từng $F^{(b)}$. Lưu ý bootstrap ở đây chỉ đo dao động do chọn **tin nhắn đánh giá**; nó không đo dao động do chọn tập train. Code: `bootstrap_indices`, `bootstrap_macro_f1` trong [src/metrics.py](src/metrics.py); `add_bootstrap`, `paired_difference` trong [src/train.py](src/train.py).

### 8.5. Chọn k, ε và đánh giá test một lần

Gọi $F$ là macro-F1 trên validation và $\delta = 0{,}002$. Quy tắc được ghi trước khi chạy:

$$
k^* = \min\big\lbrace k \in \mathcal{K} : F(k) \ge \max_{k' \in \mathcal{K}} F(k') - \delta \big\rbrace, \qquad \mathcal{K} = \lbrace 10, 20, 50, 100, 150, 200, 300, 400, 500 \rbrace, \qquad (48)
$$

$$
\varepsilon^* = \max\big\lbrace \varepsilon \in \mathcal{E} : F(\varepsilon) \ge \max_{\varepsilon' \in \mathcal{E}} F(\varepsilon') - \delta \big\rbrace, \qquad \mathcal{E} = \lbrace 0{,}01; 0{,}1; 1; 10; 100 \rbrace. \qquad (49)
$$

Tức là lấy giá trị cho macro-F1 cao nhất, nhưng nếu một giá trị "đơn giản hơn" (ít chiều hơn, hoặc shrinkage mạnh hơn) kém giá trị cao nhất không quá $\delta$ thì ưu tiên giá trị đơn giản hơn. $\delta = 0{,}002$ nhỏ hơn mức thay đổi khi đoán đúng thêm một tin spam (mục 8.4), nên chỉ những cấu hình chênh nhau chưa tới một tin nhắn mới được coi là ngang nhau. Nếu $k^*$ rơi vào biên của $\mathcal{K}$ thì phải mở rộng lưới rồi chạy lại. Mỗi $k$ được fit **riêng**, nên thời gian đo được là thời gian thật của đúng giá trị $k$ đó.

Kết quả: $k^* = 150$ cho SVD, $k^* = 300$ cho PCA và $\varepsilon^* = 1$ cho LDA; không giá trị nào rơi vào biên. Sau khi khóa các tham số này, bốn pipeline được fit lại trên train + validation và đánh giá test **đúng một lần**. Test không được dùng để chọn bất kỳ tham số nào, nên điểm test là ước lượng không bị "nhìn trộm" của chất lượng trên dữ liệu mới.

---

## PHẦN 9: KẾT LUẬN VÀ LIÊN HỆ THỰC NGHIỆM

### 9.1. Những gì đã chứng minh

1. **SVD tồn tại với mọi ma trận** (Định lý 1), và chứng minh mang tính xây dựng: vectơ kỳ dị phải là vectơ riêng của $A^\mathsf{T}A$, $\sigma_i = \sqrt{\lambda_i}$.
2. **PCA là SVD của dữ liệu đã tâm hóa** (Định lý 3): trị riêng của hiệp phương sai là $\sigma_i^2/(N-1)$, thành phần đầu cực đại phương sai (Định lý 2), các điểm PCA không tương quan (Mệnh đề 4).
3. **Eckart–Young–Mirsky** (Định lý 5): $A_k$ là xấp xỉ hạng $k$ tốt nhất, với loss $\sum_{i \gt k}\sigma_i^2$.
4. **Orthogonal iteration** (phác thảo, với giả thiết $\lambda_k \gt \lambda_{k+1}$) tiến về không gian con của $k$ vectơ riêng lớn nhất, với tốc độ $(\lambda_{k+1}/\lambda_k)^t$.
5. **LDA của Fisher** (Định lý 6): hướng tốt nhất là $S_W^{-1}d$; hai lớp chỉ cho một chiều; shrinkage (32) làm bài toán luôn giải được và đóng vai trò phạt L2.
6. **Logistic Regression** có loss lồi, gradient dạng $\frac{1}{N}X^\mathsf{T}(p - y) + \frac{\lambda}{N}w$, và gradient descent với $\eta = 2$ chắc chắn làm loss giảm cho cả bốn pipeline.
7. **Tâm hóa thay đổi mục tiêu tối ưu** (mục 2.6): SVD tối ưu moment bậc hai quanh gốc, PCA tối ưu phương sai quanh trung bình.

### 9.2. Liên hệ với kết quả thực nghiệm

| Pipeline | Số chiều | Macro-F1 validation | Macro-F1 test | Khoảng bootstrap 95% (test) | Spam bị bỏ sót (test) | Thời gian fit trên train (giây) |
|---|---:|---:|---:|---:|---:|---:|
| Không giảm chiều (TF-IDF) | 1.000 | 0,9215 | 0,9468 | [0,9201; 0,9707] | 15/97 | 17,3 |
| SVD | 150 | 0,9112 | 0,9365 | [0,9066; 0,9622] | 18/97 | 48,7 |
| PCA | 300 | 0,9103 | 0,9400 | [0,9103; 0,9652] | 17/97 | 157,4 |
| LDA ($\varepsilon = 1$) | 1 | 0,9637 | 0,9637 | [0,9417; 0,9818] | 9/97 | 0,60 |

Thời gian fit gồm TF-IDF, bước giảm chiều và gradient descent, đo trên máy chạy đồ án nên chỉ dùng để so sánh tương đối.

- **Phổ suy giảm chậm trên dữ liệu này.** 150 chiều (15% số cột) chỉ giữ 52,9% năng lượng (SVD), 300 chiều giữ 71,1% phương sai (PCA), và 500 chiều vẫn chỉ giữ 86,4% / 86,0%. Đây là quan sát trên ma trận cụ thể; độ thưa tự nó không bảo đảm mọi ma trận văn bản đều như vậy.
- **Tối ưu tái tạo không bảo đảm tối ưu phân loại.** Macro-F1 validation tăng nhanh tới khoảng $k = 150$ rồi gần như đứng yên: SVD và PCA cho đúng 0,9103 ở cả $k = 300, 400, 500$, vẫn thấp hơn bản không giảm chiều (0,9215). Khi $k = D = 1.000$, $V_k$ là ma trận trực giao vuông nên theo lập luận ở mục 4.4 (với PCA thì thêm hệ số chặn $b$), Logistic Regression trên $Z$ có cùng nghiệm với Logistic Regression trên $X$. Vậy phần chênh lệch 0,011 còn lại nằm ở các hướng $j = 501, \dots, 1.000$, tức phần 13,6% năng lượng nhỏ nhất mà Định lý 5 cho phép bỏ đi. Lý do chọn $k^*$ cụ thể (bão hòa, năng lượng giữ lại, thời gian, bootstrap) được trình bày ở notebook mục 7.3.
- **Dùng nhãn giúp giảm chiều mạnh hơn nhiều.** LDA chỉ giữ **một** chiều nhưng có macro-F1 cao nhất trên cả validation và test. Trên validation, chênh lệch ghép cặp (47) giữa LDA và bản không giảm chiều là +0,0420, khoảng 95% $[0{,}0178; 0{,}0682]$, và LDA tốt hơn ở cả 1.000 mẫu bootstrap. LDA bắt thêm 6 tin spam trên test so với bản không giảm chiều, đổi lại 1 tin ham bị báo nhầm. Đồ án chưa có thí nghiệm riêng để giải thích vì sao một hướng Fisher lại vượt cả Logistic Regression trên đủ 1.000 chiều; một khả năng là với 1.000 trọng số, phạt L2 ($\lambda = 1$) kéo xác suất của nhiều tin spam xuống dưới 0,5 (recall validation chỉ 0,771), còn với LDA, Logistic Regression chỉ học hai tham số trên một trục đã được chuẩn hóa.
- **LDA dễ overfit khi shrinkage nhỏ.** Khi $\varepsilon$ tăng từ 0,01 lên 100, tỉ số Fisher trên train giảm đều từ 84,21 xuống 22,97, còn trên validation tăng tới 34,49 ở $\varepsilon = 1$ rồi giảm (32,61 ở $\varepsilon = 0{,}01$ và 20,57 ở $\varepsilon = 100$). Ở $\varepsilon = 0{,}01$, $J$ trên train gấp 2,6 lần trên validation: hướng đó khớp quá sát train. Đây đúng là vai trò phạt L2 của shrinkage (32): $\varepsilon$ nhỏ cho hướng khớp sát train, $\varepsilon$ lớn kéo hướng về $d$. Macro-F1 validation cũng cao nhất ở $\varepsilon = 1$ (0,9637). Sau khi fit lại trên train + validation, $J$ là 60,68 trên tập fit và 43,30 trên test.
- **SVD và PCA cho kết quả gần nhau.** Theo (17), $X^\mathsf{T}X$ và $X_c^\mathsf{T}X_c$ khác nhau một hiệu chỉnh hạng không quá một; điều này chỉ ràng buộc các trị riêng đan xen nhau, không bảo đảm hai không gian con hay chất lượng phân loại gần nhau. Thực nghiệm cho thấy hai đường macro-F1 theo $k$ gần như trùng nhau (trùng hẳn từ $k = 200$), còn $k^*$ khác nhau (150 và 300) chỉ vì ở $k = 150$ PCA bắt ít hơn SVD đúng một tin spam. Một lý do có thể là hướng đầu của SVD gần trùng $\mu$ ($\cos = 0{,}989$), còn Logistic Regression đã có hệ số chặn $b$ để xử lý phần trung bình.
- **Đối chiếu với scikit-learn** (notebook mục 10). Cùng `X_train`, cùng $k^*$ và $\varepsilon^*$. SVD tự cài khớp `TruncatedSVD(algorithm="arpack")`: $\Vert P - P' \Vert_F = 2{,}8 \cdot 10^{-5}$, sai số tương đối lớn nhất của $\sigma$ là $7{,}8 \cdot 10^{-5}$ (rơi vào cặp $\sigma_{143}$, $\sigma_{144}$ chỉ cách nhau 0,02%, hai vectơ tương ứng còn xoay lẫn nhau như đã nói ở mục 4.4), cùng loss tái tạo và cùng macro-F1. `algorithm="randomized"` với tham số mặc định lệch hơn ($\sigma$ lệch 3,8%, $\Vert P - P' \Vert_F = 3{,}99$) nhưng macro-F1 chỉ kém 0,0009. PCA tự cài khớp `PCA(svd_solver="full")` ($\Vert P - P' \Vert_F = 1{,}5 \cdot 10^{-4}$, cùng loss và macro-F1). LDA tự cài trùng hướng với `LinearDiscriminantAnalysis(solver="lsqr")` khi $\alpha = \varepsilon/(\varepsilon + \mathrm{tr}(S_W)/D) = 0{,}2238$ (cos = 1); `solver="svd"` không có shrinkage cho cos = 0,817 và macro-F1 0,9483, giống $\varepsilon$ rất nhỏ. Code tự cài chậm hơn nhiều: 29,0 giây so với 1,07 giây (ARPACK) cho SVD và 89,8 giây so với 0,46 giây cho PCA, vì orthogonal iteration hội tụ theo tỉ số $\lambda_{k+1}/\lambda_k$ gần 1, trong khi ARPACK dùng phương pháp Lanczos và LAPACK dùng thuật toán trực tiếp.

### 9.3. Ý nghĩa hình học

SVD cho một cách nhìn thống nhất: mọi ánh xạ tuyến tính $x \mapsto Ax$ là một phép trực giao ($V^\mathsf{T}$, có thể gồm xoay hoặc đối xứng), rồi co giãn theo các trục ($\Sigma$), rồi một phép trực giao nữa ($U$). Phổ $\lbrace\sigma_i\rbrace$ cho biết dữ liệu "dày" theo những hướng nào; PCA chọn các hướng dày nhất quanh tâm, SVD không tâm hóa chọn quanh gốc tọa độ, và Định lý Eckart–Young bảo đảm không có không gian con cùng số chiều nào giữ được nhiều hơn. LDA nhìn theo hướng ngược lại: nó không tìm hướng dày nhất mà tìm hướng trên đó hai lớp **mỏng** nhất so với khoảng cách giữa hai tâm. Phần thực nghiệm minh họa và đối chiếu các quan hệ này trên dữ liệu thật, trong giới hạn sai số số học và điều kiện dừng của vòng lặp.

---

## Bảng tra: công thức → code → notebook

| Công thức | Nội dung | Code | Notebook |
|---|---|---|---|
| (34) | TF-IDF và các biến thể tf, idf | `TfidfVectorizer.fit`, `transform`, `TF_FORMULAS`, `IDF_FORMULAS` — [src/tfidf.py](src/tfidf.py) | mục 3 |
| (3), (24)–(25) | Vectơ riêng của $X^\mathsf{T}X$ bằng orthogonal iteration | `top_eigenvectors` — [src/decomposition.py](src/decomposition.py) | mục 4 |
| (2), (19) | $Z = XV_k$, $X_k = ZV_k^\mathsf{T}$ | `TruncatedSVD.transform`, `inverse_transform` | mục 4 |
| (20)–(21) | Loss tái tạo | `TruncatedSVD.loss` | mục 4–5 |
| (7), (15) | Score năng lượng / phương sai | `TruncatedSVD.score` (PCA kế thừa) | mục 4–5, 7.2 |
| (8), (13), (16) | Tâm hóa, phương sai thành phần | `PCA.fit`, `explained_variance_` | mục 5 |
| (27)–(28) | Mean từng lớp, $S_W$, $d$ | `LDA.fit` (`mean_ham_`, `mean_spam_`, `within_scatter_`) | mục 8 |
| (29) | Tỉ số Fisher | `fisher_ratio`, `LDA.score` | mục 8, 8.1 |
| (30)–(32) | Nghiệm đóng, shrinkage | `LDA.fit` (`np.linalg.solve`) | mục 8 |
| (33) | Thang đo của đặc trưng LDA | `LDA.fit` (`direction_`), `LDA.transform` | mục 8 |
| (35) | Chiếu tin nhắn mới | `SpamPipeline.features` — [src/pipeline.py](src/pipeline.py) | mục 9.3 |
| (36) | Mô hình | `sigmoid`, `predict_proba` — [src/logistic.py](src/logistic.py) | mục 6.1 |
| (37) | Loss | `loss` | mục 6.2 |
| (38), (43) | Gradient, gradient check | `gradient`, `gradient_check` | mục 6.3 |
| (40)–(42) | Gradient descent, chọn $\eta$ | `fit` | mục 6.4 |
| (44)–(45) | Score function | `predict`, `score`; `confusion_matrix`, `classification_scores` — [src/metrics.py](src/metrics.py) | mục 6.5 |
| (46)–(47) | Bootstrap, chênh lệch ghép cặp | `bootstrap_indices`, `bootstrap_macro_f1`; `add_bootstrap`, `paired_difference` — [src/train.py](src/train.py) | mục 3.2, 7.1, 8.2 |
| (48)–(49) | Chọn $k$ và $\varepsilon$, test một lần | `run_validation_sweep`, `run_lda_sweep`, `choose_k`, `choose_shrinkage`, `refit_and_test` | mục 7, 8.1, 9 |

Kiểm thử tương ứng nằm trong [tests/](tests/): `test_decomposition.py` (Phần 1–5, kể cả đối chiếu với scikit-learn nếu đã cài), `test_tfidf.py` (mục 6.1–6.2), `test_logistic.py` (Phần 7), `test_metrics.py` (Phần 8), `test_data.py` và `test_pipeline.py` (chia tập, chọn $k$ và $\varepsilon$, lưu và đọc model).

---

## TÀI LIỆU THAM KHẢO

1. C. Eckart, G. Young. *The approximation of one matrix by another of lower rank.* Psychometrika 1(3), 1936, 211–218.
2. L. Mirsky. *Symmetric gauge functions and unitarily invariant norms.* Quarterly Journal of Mathematics 11, 1960, 50–59.
3. L. N. Trefethen, D. Bau. *Numerical Linear Algebra.* SIAM, 1997: SVD, QR, power iteration và orthogonal (simultaneous) iteration.
4. G. Strang. *Linear Algebra and Learning from Data.* Wellesley-Cambridge Press, 2019, chương I.8–I.9.
5. C. M. Bishop. *Pattern Recognition and Machine Learning.* Springer, 2006: mục 4.1.4 (Fisher LDA), mục 4.3 (Logistic Regression), chương 12 (PCA).
6. S. Boyd, L. Vandenberghe. *Convex Optimization.* Cambridge University Press, 2004, chương 9 (gradient descent, điều kiện giảm (41)).
7. C. D. Manning, P. Raghavan, H. Schütze. *Introduction to Information Retrieval.* Cambridge University Press, 2008, chương 6 (TF-IDF và các biến thể tf, idf).
8. T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami. *Contributions to the study of SMS spam filtering: new collection and results.* ACM DocEng 2011. Dữ liệu: UCI Machine Learning Repository, SMS Spam Collection.
9. R. A. Fisher. *The use of multiple measurements in taxonomic problems.* Annals of Eugenics 7(2), 1936, 179–188.
10. G. Salton, C. Buckley. *Term-weighting approaches in automatic text retrieval.* Information Processing & Management 24(5), 1988, 513–523.
11. S. E. Robertson, K. Spärck Jones. *Relevance weighting of search terms.* Journal of the American Society for Information Science 27(3), 1976, 129–146.
12. B. Efron, R. J. Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
13. N. Halko, P.-G. Martinsson, J. A. Tropp. *Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions.* SIAM Review 53(2), 2011, 217–288.
14. R. B. Lehoucq, D. C. Sorensen, C. Yang. *ARPACK Users' Guide.* SIAM, 1998.
