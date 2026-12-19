# Kịch bản thuyết trình: Phát hiện SMS spam bằng SVD và PCA

**Người nói:** một sinh viên, xưng "em".
**Thời lượng:** khoảng 9 phút 40 giây (khung 8–10 phút), chưa tính hỏi đáp.
**Cách dùng:** đọc phần **Lời nói**. Phần **Trình chiếu** là gợi ý để làm slide, không đọc thành tiếng. Mốc thời gian là ước lượng, cần bấm giờ khi tập.

Mọi số liệu lấy từ lần chạy notebook hiện tại ([KET_QUA_MO_HINH.md](../KET_QUA_MO_HINH.md), [test_metrics.csv](results/test_metrics.csv), [validation_metrics.csv](results/validation_metrics.csv)). Ngoại lệ duy nhất là câu hỏi về bản trước; cách lấy số đó được ghi trong [README.md](../README.md), mục 4. Chứng minh đầy đủ của các công thức (để trả lời câu hỏi sâu) nằm trong [script.md](../script.md).

---

## 1. Mở đầu (0:00 – 0:40)

**Trình chiếu:** tên đề tài; hai tin ví dụ: "Can we meet at the library tomorrow?" và "Congratulations! You have won a free prize…".

**Lời nói**

> Em chào thầy cô và các bạn. Em xin trình bày đề tài "Phát hiện SMS spam bằng SVD và PCA".
>
> Mỗi tin nhắn chỉ dài vài dòng, nhưng khi chuyển thành số thì cần tới 1000 đặc trưng. Em muốn trả lời hai câu hỏi: dùng SVD hoặc PCA giảm số chiều thì máy còn nhận ra spam tốt không, và nên giữ bao nhiêu chiều. Em cũng so với LDA, một cách giảm chiều có dùng nhãn.
>
> Toàn bộ thuật toán, gồm TF-IDF, SVD, PCA, LDA và Logistic Regression, em tự cài bằng NumPy. Phần em muốn nhấn mạnh nhất là mạch đi từ loss function đến score function.

## 2. Dữ liệu (0:40 – 1:20)

**Trình chiếu:** 5.574 → 5.159 tin; bảng chia 3.611 / 774 / 774; tỷ lệ spam 12,4–12,5%; hình [class_distribution.png](figures/class_distribution.png).

**Lời nói**

> Em dùng bộ SMS Spam Collection của UCI, gồm 5.574 tin nhắn tiếng Anh có nhãn ham hoặc spam. Sau khi bỏ 415 tin trùng nội dung, còn 5.159 tin.
>
> Em chia theo từng lớp thành 3.611 tin train, 774 tin validation và 774 tin test, nên tập nào cũng có khoảng 12,4–12,5% spam. Train dùng để học, validation dùng để chọn tham số, còn test chỉ dùng đúng một lần ở cuối.
>
> Vì spam ít như vậy, một mô hình luôn đoán ham đã đạt accuracy khoảng 87,5%. Nên em chọn mô hình bằng macro-F1 chứ không bằng accuracy.

## 3. TF-IDF và vì sao chọn công thức này (1:20 – 2:15)

**Trình chiếu:** $\mathrm{tf} = 1 + \log f$, $\mathrm{idf} = \log\frac{1+N}{1+\mathrm{df}} + 1$, chuẩn hóa L2; ma trận 3.611 × 1.000, 1,04% khác 0; bảng 8 biến thể tf/idf (mục 3.2 của notebook).

**Lời nói**

> Em biến mỗi tin nhắn thành một hàng của ma trận X, mỗi cột là một trong 1000 từ phổ biến nhất của train. Trọng số là tf nhân idf: tf tăng chậm khi từ lặp lại, idf lớn khi từ hiếm. Sau đó em chuẩn hóa để mỗi hàng dài bằng 1.
>
> Em chọn tf dạng logarit để một từ lặp nhiều lần không lấn át cả tin, chọn idf làm trơn để idf luôn dương và không chia cho 0, và chuẩn hóa L2 vì đó cũng là điều kiện để chứng minh learning rate bằng 2 an toàn.
>
> Em có thử 7 cách tính khác trên validation. Không cách nào tốt hơn rõ rệt: cách cao nhất trung bình chỉ hơn 0,0036 macro-F1, tức khoảng một tin nhắn, khoảng bootstrap vẫn chứa 0, và khi qua SVD thì cách cao nhất lại là một cách khác. Nên em giữ công thức ban đầu.

## 4. SVD và PCA (2:15 – 3:25)

**Trình chiếu:** $X = U\Sigma V^T$, $Z = XV_k$; vòng lặp $Q \leftarrow \mathrm{QR}(X^TXQ)$; loss $= \sum_{j \gt k}\sigma_j^2$; $X_c = X - \mu$; hình [retention.png](figures/retention.png).

**Lời nói**

> SVD viết X thành U nhân Sigma nhân V chuyển vị. Giữ k hướng đầu thì mỗi tin chỉ còn k tọa độ, mỗi tọa độ là tổ hợp của cả 1000 từ.
>
> Em tìm V_k bằng orthogonal iteration: nhân với X chuyển vị X rồi dùng QR để giữ các cột vuông góc, lặp đến khi trị riêng không đổi nữa. Loss là sai số tái tạo, bằng tổng bình phương các sigma bị bỏ đi; Eckart–Young nói không ma trận hạng k nào có loss nhỏ hơn. Em kiểm tra: ở k bằng 100, loss của SVD là 2043, còn chiếu lên 100 hướng ngẫu nhiên thì loss là 3232.
>
> PCA chỉ khác là trừ mean trước, nên code PCA dùng lại đúng vòng lặp đó. Hình này cho thấy phổ giảm rất chậm: 150 chiều chỉ giữ 53% năng lượng, 500 chiều vẫn chỉ giữ 86%.

## 5. Từ loss function đến score function (3:25 – 6:05)

Đây là phần trọng tâm, dành khoảng 2 phút 40 giây.

**Trình chiếu (một slide cho mỗi bước):**

1. Mô hình: $z = Xw + b$, $p = \sigma(z) = \frac{1}{1+e^{-z}}$
2. Loss: $J = -\frac1N\sum[y\log p + (1-y)\log(1-p)] + \frac{\lambda}{2N}\Vert w\Vert^2$, λ = 1
3. Gradient: $\frac{\partial J}{\partial w} = \frac1N X^T(p - y) + \frac{\lambda}{N}w$, $\frac{\partial J}{\partial b} = \frac1N\sum(p - y)$; gradient check: sai số $2 \cdot 10^{-9}$
4. Gradient descent: $w \leftarrow w - \eta\nabla_w J$; hình [learning_rate.png](figures/learning_rate.png) và [loss_curve.png](figures/loss_curve.png)
5. Score: bảng TP/FP/FN/TN và ví dụ 6 tin

**Lời nói**

> Bây giờ em đi qua Logistic Regression theo đúng năm bước: mô hình, loss, gradient, tối ưu, rồi dự đoán và score.
>
> **Bước 1, mô hình.** Em tính điểm z bằng X nhân w cộng b, rồi đưa qua hàm sigmoid để được xác suất p là spam.
>
> **Bước 2, loss function.** Em dùng cross-entropy: tin spam mà mô hình cho p nhỏ thì trừ log p rất lớn, tức là đoán sai mà tự tin thì bị phạt nặng. Em cộng thêm phạt L2 với lambda bằng 1. Khi w và b bằng 0, loss ban đầu bằng log 2, tức 0,693.
>
> **Bước 3, gradient.** Vì đạo hàm của sigmoid bằng p nhân 1 trừ p, gradient rất gọn: X chuyển vị nhân sai số p trừ y, chia N, cộng phần của L2. Em kiểm tra bằng sai phân hữu hạn trên 50 tin: sai số chỉ khoảng 2 nhân 10 mũ trừ 9.
>
> **Bước 4, tối ưu.** Gradient descent trừ đi eta nhân gradient. Lý thuyết cho biết nếu eta nhỏ hơn 2 chia L, với L là mức thay đổi nhanh nhất của gradient, thì loss chắc chắn giảm. Em tính được L bằng 0,26, tức ngưỡng an toàn là 7,8. Eta bằng 50 làm loss dao động, eta bằng 0,5 thì quá chậm, nên em chọn eta bằng 2. Hình loss theo epoch cho thấy cả bốn pipeline đều có loss giảm sau mọi epoch.
>
> **Bước 5, score function.** Em dự đoán spam khi p từ 0,5 trở lên, rồi đếm TP, FP, FN, TN. Ví dụ 6 tin, mô hình bắt 1 spam, bỏ sót 1 spam, báo nhầm 1 ham: F1 spam bằng 0,5, F1 ham bằng 0,75, macro-F1 bằng 0,625, và code cho đúng các số này.
>
> SVD và PCA cũng đi đúng mạch đó: loss là sai số tái tạo, score là tỷ lệ năng lượng giữ lại. Còn với cả bài toán, score cuối cùng là macro-F1 trên dữ liệu mô hình chưa thấy.

## 6. Chọn k (6:05 – 7:15)

**Trình chiếu:** hình [validation_f1.png](figures/validation_f1.png); quy tắc "macro-F1 cao nhất, trong ngưỡng 0,002 thì lấy k nhỏ nhất".

**Lời nói**

> Em thử 9 giá trị k từ 10 đến 500, fit riêng từng k trên train và đo macro-F1 trên validation. Quy tắc em ghi trước khi chạy: lấy k có macro-F1 cao nhất, nhưng nếu k nhỏ hơn chỉ kém không quá 0,002 thì lấy k nhỏ hơn. 0,002 nhỏ hơn mức thay đổi khi đoán đúng thêm một tin spam.
>
> Như hình, macro-F1 tăng nhanh đến khoảng k bằng 150 rồi gần như đứng yên. SVD cao nhất ở k bằng 150, với 0,911. PCA đạt cao nhất 0,910 từ k bằng 300 trở đi; ở k bằng 150, PCA bắt ít hơn SVD đúng một tin spam; so với chính nó ở k bằng 300 thì PCA bắt cùng số spam nhưng báo nhầm thêm một tin ham, nên kém mức cao nhất gần 0,003, vượt ngưỡng, và quy tắc chọn k bằng 300.
>
> Em chọn như vậy vì năm lý do. Một, macro-F1 đã bão hòa từ khoảng k bằng 150. Hai, 150 chiều giữ 53% năng lượng; thêm chiều thì năng lượng vẫn tăng nhưng macro-F1 không tăng. Ba, k lớn hơn chỉ tốn thời gian: SVD với k bằng 500 lâu gấp 3 lần k bằng 150. Bốn, bootstrap cho thấy các k từ 100 trở lên không khác nhau một cách chắc chắn. Năm, các k từ 50 trở xuống thì kém rõ ràng. Em cũng nói thẳng: với PCA, validation không phân biệt được k bằng 150 với 300; em giữ 300 vì quy tắc đã ghi trước khi chạy.

## 7. LDA: giảm chiều có dùng nhãn (7:15 – 8:00)

**Trình chiếu:** tỉ số Fisher $J(w)$ = bình phương khoảng cách hai tâm chia phương sai trong lớp; $w \propto (S_W + \varepsilon I)^{-1}(\mu_{\mathrm{spam}} - \mu_{\mathrm{ham}})$; bảng 5 giá trị ε.

**Lời nói**

> SVD và PCA không nhìn nhãn. LDA thì tìm hướng mà hai lớp tách nhau nhiều nhất, tức khoảng cách giữa hai tâm lớn so với độ dày của từng lớp. Nghiệm có công thức đóng, chỉ cần giải một hệ phương trình tuyến tính. Với hai lớp, LDA chỉ cho đúng một chiều.
>
> Ma trận S_W trên dữ liệu này suy biến vì có những cặp từ luôn đi cùng nhau, nên em cộng thêm epsilon nhân I. Em thử 5 giá trị epsilon từ 0,01 đến 100. Epsilon nhỏ thì hướng khớp quá sát train: tỉ số Fisher trên train là 84 nhưng trên validation chỉ 33. Epsilon quá lớn thì hướng bị kéo về đường nối hai tâm, cũng kém. Epsilon bằng 1 cho macro-F1 cao nhất.

## 8. Kết quả trên test (8:00 – 8:50)

**Trình chiếu:** bảng dưới; hình [test_confusion.png](figures/test_confusion.png).

| Pipeline | Số chiều | Recall spam | Macro-F1 test |
|---|---:|---:|---:|
| Không giảm chiều (TF-IDF) | 1.000 | 84,5% | 0,9468 |
| SVD | 150 | 81,4% | 0,9365 |
| PCA | 300 | 82,5% | 0,9400 |
| LDA | 1 | 90,7% | 0,9637 |

**Lời nói**

> Sau khi khóa k và epsilon, em fit lại trên train cộng validation và đánh giá test đúng một lần.
>
> Bản không giảm chiều đạt macro-F1 0,947. SVD 150 chiều đạt 0,937 và PCA 300 chiều đạt 0,940, tức thấp hơn khoảng 0,01. LDA chỉ một chiều nhưng đạt 0,964, cao nhất.
>
> Confusion matrix cho thấy khác biệt nằm ở spam bị bỏ sót: 15 trên 97 tin với bản không giảm chiều, 18 với SVD, 17 với PCA và chỉ 9 với LDA. Số tin ham bị báo nhầm chỉ 2 hoặc 3 trên 677.

## 9. Kết luận (8:50 – 9:40)

**Trình chiếu:** ba ý chính và giới hạn.

**Lời nói**

> Em rút ra ba điều.
>
> Thứ nhất, mọi bước học trong đồ án đi cùng một mạch: định nghĩa mô hình, đặt loss, tối ưu loss, rồi đánh giá bằng score.
>
> Thứ hai, SVD và PCA giảm số chiều được nhiều nhưng mất một ít chất lượng, và tăng k quá 300 không giúp gì thêm. Khi k bằng 1000 thì SVD chỉ là đổi hệ trục nên cho đúng kết quả bản không giảm chiều; vậy phần còn thiếu nằm ở những hướng ít năng lượng nhất mà SVD và PCA đã bỏ đi.
>
> Thứ ba, giữ nhiều năng lượng chưa chắc là giữ nhiều tín hiệu spam. LDA dùng nhãn nên chỉ một chiều đã tốt hơn cả 1000 chiều trên dữ liệu này.
>
> Đồ án còn giới hạn: em mới chia dữ liệu một lần, chỉ dùng SMS tiếng Anh, và khoảng bootstrap trên test của các pipeline còn chồng lên nhau.
>
> Phần trình bày của em đến đây là hết. Em cảm ơn thầy cô và các bạn đã lắng nghe.

---

## Câu hỏi thường gặp

**SVD, PCA và LDA có phải là mô hình phân loại không?**
Không. Chúng chỉ tạo biểu diễn ít chiều hơn. Logistic Regression mới là bộ phân loại.

**SVD và PCA khác nhau ở đâu?**
PCA trừ mean trước rồi mới làm SVD. SVD làm trực tiếp trên TF-IDF. Trong bài, hướng đầu của SVD gần trùng mean (cos = 0,989), và macro-F1 của hai cách trùng nhau từ k = 200 trở đi.

**150 chiều có phải là giữ lại 150 từ không?**
Không. Mỗi chiều là một tổ hợp tuyến tính của cả 1000 từ.

**Tại sao không dùng accuracy để chọn k?**
Spam chỉ chiếm 12,4–12,5% mỗi tập. Luôn đoán ham đã được accuracy khoảng 87,5% mà không bắt được spam nào. Macro-F1 lấy trung bình F1 của hai lớp nên không bị che như vậy.

**Ngưỡng 0,002 lấy từ đâu? Chênh lệch giữa các k có thật không?**
Validation có 96 tin spam; đoán đúng thêm một tin spam làm macro-F1 đổi khoảng 0,003–0,004, nên 0,002 nghĩa là "chênh chưa tới một tin nhắn". Em dùng bootstrap 1000 lần trên validation, giữ nguyên dự đoán, để đo dao động: các k từ 50 trở xuống kém k* rõ ràng, khoảng 95% nằm hẳn dưới 0; các k từ 100 trở lên thì khoảng chứa hoặc chạm 0, nghĩa là validation không phân biệt được. Chỉ có LDA hơn bản không giảm chiều một cách chắc chắn: hơn 0,042, khoảng 95% từ 0,018 đến 0,068.

**Tại sao LDA chỉ có 1 chiều?**
Ma trận phân tán giữa hai lớp là $dd^T$ với d là hiệu hai tâm, có hạng 1. Tổng quát, C lớp cho tối đa C − 1 chiều.

**LDA có bị overfit không?**
Có, khi epsilon nhỏ. Với epsilon bằng 0,01, tỉ số Fisher trên train là 84,2 nhưng trên validation chỉ 32,6, gấp 2,6 lần. Tăng epsilon làm tỉ số trên train giảm, còn trên validation tăng tới 34,5 ở epsilon bằng 1 rồi giảm. Vì vậy em phải chọn epsilon trên validation. Trên test, LDA đạt 0,9637, giống macro-F1 validation, nên em không thấy dấu hiệu chọn epsilon bị khớp theo validation.

**Tại sao chọn η = 2?**
L đo được ≈ 0,26, nên η < 2/L ≈ 7,8 bảo đảm loss giảm. Hơn nữa, mỗi hàng TF-IDF có độ dài không quá 1, nên L không vượt quá khoảng 0,5 cho mọi tập dữ liệu; đặc trưng của SVD/PCA cũng thỏa điều kiện này, còn đặc trưng LDA được chia tỉ lệ để thỏa đúng điều kiện đó. Vì vậy η = 2 an toàn cho cả bốn pipeline.

**Làm sao biết code SVD tự viết đúng?**
Bộ test so với `np.linalg.svd`, `np.linalg.eigh` trên ma trận nhỏ: giá trị kỳ dị khớp tới 10⁻⁸, không gian con khớp tới 10⁻⁶. Trên dữ liệu thật, notebook so với scikit-learn: SVD và PCA của em cho cùng không gian con với ARPACK và LAPACK của scikit-learn, sai khác chỉ cỡ 10⁻⁵ đến 10⁻⁴, cùng loss tái tạo và cùng macro-F1. LDA của em trùng hướng với LinearDiscriminantAnalysis khi dùng cùng mức shrinkage, cos bằng 1.

**Tại sao code tự viết chậm hơn scikit-learn?**
Em dùng orthogonal iteration: các giá trị kỳ dị đứng rất sát nhau nên mỗi vòng chỉ tiến một chút, SVD với k bằng 150 cần 1843 vòng và mất 29 giây. ARPACK dùng phương pháp Lanczos, hội tụ nhanh hơn nhiều, chỉ mất khoảng 1 giây; PCA của scikit-learn tính SVD đầy đủ bằng LAPACK trong chưa tới nửa giây. Em ưu tiên code dễ hiểu và kiểm chứng được. Riêng LDA thì code của em nhanh hơn scikit-learn, vì chỉ giải một hệ tuyến tính.

**Kết quả có khớp bản trước không?**
Khi chạy code mới trên đúng cách chia dữ liệu của bản trước, baseline cho macro-F1 test 0,9310, trùng bản trước. Con số 0,9468 khác là do cách chia mới tạo ra một tập test khác.

## Ghi nhớ khi tập nói

- Mạch chính: dữ liệu → TF-IDF → SVD/PCA → **loss → gradient → GD → score** → chọn k → LDA → test.
- Phần 5 là trọng tâm: không cắt, và nên chỉ vào hình loss giảm khi nói bước 4.
- Đọc số làm tròn: 0,947 / 0,937 / 0,940 / 0,964; bỏ sót 15 / 18 / 17 / 9 tin spam.
- Phân biệt macro-F1 validation (dùng để chọn k và ε) với macro-F1 test (chỉ xem một lần).
- Nếu bị thiếu giờ, rút phần 3 và phần 7 còn khoảng 30 giây mỗi phần.
