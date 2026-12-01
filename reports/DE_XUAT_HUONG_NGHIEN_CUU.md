# Đề xuất hướng nghiên cứu: *Repeat, Explore hay Collapse?*
## Đánh giá lại và cải tiến bài toán dự đoán liên kết động dạng sinh chuỗi (generative dynamic link prediction)

> Tên làm việc (tiếng Anh): **"Repeat, Explore, or Collapse? Rethinking Generative Dynamic Link Prediction"**
> Quy mô mục tiêu: một bài full paper ở hội nghị cỡ WWW / SIGIR / KDD / CIKM / WSDM (main track). Có phương án rút gọn thành bài reproducibility hoặc workshop nếu phần phương pháp không đạt (xem §11).
> Ngày lập: 05/11/2026. Dựa trên kết quả tái lập SimpleDyG trong repo này (UCI, ML-10M; 3 vòng chạy, khoảng 689 GPU-giờ).

---

## 0. Tóm tắt một trang

**Vấn đề.** Từ SimpleDyG (WWW'24) đã hình thành một dòng mô hình coi dynamic graph là chuỗi token, rồi *sinh* tập láng giềng của ego-node ở bước thời gian kế tiếp. Các công trình nối tiếp gồm RAG4DyG và TopDyG (WWW'25). Cả dòng này dùng chung 4 dataset (UCI, ML-10M, Hepth, MMConv), chung NDCG@5/Jaccard, và **không so với heuristic đơn giản nào**.

**Bằng chứng từ phần tái lập của chúng ta:**
1. Trên UCI, heuristic "lặp lại tập láng giềng của slot hoạt động gần nhất" (repeat last active slot) đạt NDCG@5 khoảng .29. Mức này **cao hơn mọi mô hình học**, kể cả SimpleDyG đã tái lập đúng số trong paper.
2. Trên ML-10M, cả 30/30 lượt chạy theo giao thức gốc và 14/15 lượt sau khi sửa lỗi đều **sụp đổ (collapse)**: hơn 70% truy vấn nhận cùng một tập dự đoán. Con số .147 ± .001 mà paper báo cho biến thể same_time trùng với điểm của một dự đoán hằng số (một node phổ biến).
3. Vai trò của *temporal alignment* (đóng góp được paper nhấn mạnh) **không có ý nghĩa thống kê** trên UCI khi kiểm định ghép cặp theo seed. Cả ba khoảng tin cậy 95% của same_time, no_time và per_ego_permute đều chứa 0.

**Khoảng trống.** Phía discriminative đã có các nghiên cứu phê bình: EdgeBank, TGB, Cornell et al. 2025, TGB-Seq. Phía hệ gợi ý đã tách *repeat/explore* từ lâu: RepeatNet, NBR Reality Check. Tuy vậy, **chưa công trình nào làm điều này cho giao thức sinh tập (set generation) của dòng SimpleDyG**. TopDyG đã nhận ra xu hướng dự đoán quá nhiều node "hub" và xử lý bằng PMI, nhưng không tách repeat/explore và không so với heuristic.

**Đóng góp đề xuất (4 phần):**
- **C1. Giao thức chẩn đoán.** Tách mục tiêu thành phần *repeat* (node đã có trong lịch sử ego) và phần *explore* (node mới). Bổ sung các chỉ số collapse, coverage, sai số kích thước tập, cùng một bộ heuristic không dùng oracle.
- **C2. Kiểm toán quy mô lớn.** Áp dụng cho SimpleDyG, RAG4DyG, TopDyG và các baseline DyGLib trên 4 dataset gốc cùng 3–4 dataset bổ sung, trong đó có dataset ít lặp lấy từ TGB-Seq.
- **C3. Phân tích phản thực tế (counterfactual) về vai trò của token thời gian**, có đối chứng hoán vị theo từng ego.
- **C4. Phương pháp RE-DyG.** Đây là bộ giải mã *repeat–explore* nhẹ, cắm được vào mọi mô hình sinh chuỗi. Nó gồm cơ chế sao chép (copy) có cổng từ lịch sử ego, đầu explore được hiệu chỉnh độ phổ biến (logit adjustment) và giải mã tập có kiểm soát kích thước. Phiên bản không cần huấn luyện (training-free) dùng làm sàn so sánh.

**Luận điểm trung tâm, có thể bác bỏ được:** phần lớn điểm số của các mô hình sinh chuỗi hiện nay đến từ *phần repeat*, và heuristic làm phần này tốt hơn. Trên phần explore, các mô hình có thể sụp về node phổ biến. Bộ giải mã tách rõ hai chế độ sẽ (a) không thua heuristic ở phần repeat và (b) cải thiện phần explore một cách có ý nghĩa thống kê.

---

## 1. Bối cảnh và bằng chứng sẵn có

### 1.1 Bài toán
Với mỗi ego-node *u*, cho lịch sử $H_u = (S_u^1, \dots, S_u^{T-1})$, trong đó $S_u^t$ là tập láng giềng của *u* ở slot *t*. Cần dự đoán tập $Y_u = S_u^T$. SimpleDyG mã hoá chuỗi thành `<|history|> <|time0|> v… <|time1|> v… … <|pre|> <|timeT|>` và sinh tự hồi quy cho tới `<|endofpre|>`.

### 1.2 Kết quả tái lập (tóm tắt từ `BAO_CAO_KET_QUA_THUC_NGHIEM.md`)

| Phát hiện | Số liệu chính | Ý nghĩa cho hướng mới |
|---|---|---|
| UCI tái lập được số của paper | SimpleDyG khớp Table 2 | Có nền tảng đáng tin để so sánh tiếp |
| Heuristic repeat last active slot thắng trên UCI | NDCG@5 khoảng .2928 (dedup) / .2526 | Phần repeat đóng vai trò chủ đạo, nhưng chưa ai đo riêng |
| ML-10M collapse | 30/30 lượt chạy (author_compat), 14/15 lượt (corrected). Corrected: full .120 ± .011, same_time = 0 | Mô hình sinh rơi vào mode phổ biến. Giao thức hiện tại không phát hiện được |
| Popular top-1 trên ML-10M | khoảng .1475 / .1397 | Số "SOTA" có thể chỉ là số của một hằng số |
| Temporal alignment trên UCI | Δ same −.0008, no +.0047, permute −.0070; mọi CI 95% chứa 0 | Khẳng định "temporal alignment quan trọng" cần kiểm lại |
| Lỗi giao thức gốc | Loss tính cả padding; NDCG giữ trùng lặp; baseline chọn *k* theo oracle | Giao thức mới phải sửa các lỗi này và công bố rõ |
| Chi phí | khoảng 689 GPU-giờ; riêng GraphMixer ML-10M khoảng 424, SimpleDyG khoảng 66 | Ngân sách phải ưu tiên. Không chạy lại GraphMixer lớn |

> **Lưu ý trung thực (đã kiểm tra ở Phase 0).** Pipeline của chúng ta chọn *k* của baseline **trên validation**. `jaccard_oracle_max_k` chỉ được lưu làm tham chiếu. Như vậy chỉ code gốc của tác giả có vấn đề oracle. Trong giao thức mới, **mọi phương pháp, kể cả heuristic, đều chọn *k* hoặc kích thước tập trên validation**; việc này đã được thực hiện trong `re_eval/` (xem `reports/PHASE0_BAO_CAO.md`).

---

## 2. Khảo sát tài liệu liên quan

### 2.1 Dòng mô hình sinh chuỗi cho dynamic graph

| Công trình | Nơi công bố | Ý chính | Có so heuristic? | Tách repeat/explore? |
|---|---|---|---|---|
| GLSM (Wang et al.) | World Wide Web J., 2020 | Mô hình chuỗi sinh liên kết tương lai, dùng self-tokenization | Không | Không |
| **SimpleDyG** (Wu, Fang, Liao) | WWW 2024 | Transformer chuẩn trên chuỗi ego-graph, có token thời gian (temporal alignment) | Không | Không |
| **RAG4DyG** (Wu, Fang, Liao) | arXiv 2408.14523 (v2 04/2025) | Truy hồi các "demonstration" tương tự theo thời gian và ngữ cảnh, kết hợp qua graph fusion | Không | Không |
| **TopDyG** (Zhang et al.) | WWW 2025 | Ti-Transformer đưa thông tin tam giác vào attention. Mi-Learning dùng PMI với prior theo bậc để phạt việc dự đoán node bậc cao | Không | Không, nhưng là *gần nhất* với vấn đề popularity |
| DG-Gen | arXiv 2412.15582 | Mô hình sinh cho CTDG, có chuyển sang link prediction | – | – |
| SDG (Nguyen M. Duc, Ta V. C.) | arXiv 2601.23233, 01/2026 | Khuếch tán (diffusion) mức chuỗi cho temporal link prediction | – | – |
| STEP | arXiv 2603.05874, 2026 | Dự báo chuỗi sự kiện không cần mạng nơ-ron (Poisson + motif) | Một phần | Không |

**Nhận xét.** RAG4DyG và TopDyG đều kế thừa nguyên giao thức của SimpleDyG: cùng 4 dataset và cùng NDCG@5/Jaccard. TopDyG báo mức cải thiện tương đối rất lớn, khoảng +43% NDCG@5 trên UCI. Nếu chính SimpleDyG đã thua heuristic trên UCI, cần biết TopDyG có vượt heuristic không và vượt ở *phần nào*. Đây là câu hỏi mở thật sự, và nó **không thể trả lời nếu không có đúng phân tích chúng ta đề xuất**.

### 2.2 Phê bình giao thức đánh giá và sức mạnh của heuristic (phía discriminative)

| Công trình | Nơi công bố | Phát hiện |
|---|---|---|
| Poursafaei et al., *Towards Better Evaluation for Dynamic Link Prediction* (EdgeBank, novelty/surprise index) | NeurIPS 2022 D&B | Heuristic ghi nhớ cạnh rất mạnh. Đề xuất negative sampling theo lịch sử và chỉ số novelty |
| TGB (Huang et al.) | NeurIPS 2023 D&B | Hiệu năng EdgeBank tỉ lệ nghịch với surprise index |
| TGX (Shirzadkhani et al.) | WSDM 2024 (demo) | Công cụ tính novelty/reoccurrence/surprise, vẽ TEA/TET |
| Cornell et al., *On the Power of Heuristics in Temporal Graphs* | ICBINB @ ICLR 2025 (PMLR 296) | Heuristic recency/popularity ngang hoặc vượt SOTA trên TGB và BenchTemp |
| **TGB-Seq** (Yi et al.) | ICLR 2025 | Dataset hiện có lặp cạnh quá nhiều, nên mô hình học "nhớ" thay vì học động học tuần tự. Đưa ra 8 dataset ít lặp |
| CRAFT (Yi et al.) | arXiv 2505.19408 (NeurIPS 2025 theo aitopics) | Bỏ memory/aggregation, chỉ cần node ID + cross-attention. Biến thể CRAFT-R thêm repeat-time encoding cho dataset nhiều lặp |
| NAVIS (Revisiting node affinity prediction) | 2025 | Heuristic (persistent forecast, moving average) thắng TGNN. Đề xuất mô hình tổng quát hoá heuristic |

**Nhận xét.** Toàn bộ dòng phê bình này nằm ở **giao thức discriminative**: chấm điểm cặp (u, v), có negative sampling, đo MRR/AP. Giao thức *sinh tập* của SimpleDyG khác về bản chất: không có negative sampling, phải chọn kích thước tập và có thể sinh lặp. Do đó kết luận của các công trình trên **không tự động chuyển sang** giao thức sinh tập. Đây là khoảng trống hợp lệ, không phải "làm lại việc đã có".

### 2.3 Repeat/explore trong hệ gợi ý

| Công trình | Nơi công bố | Ý chính |
|---|---|---|
| **RepeatNet** (Ren et al.) | AAAI 2019 | Cơ chế repeat–explore: cổng chuyển giữa chế độ chọn item trong lịch sử và chế độ chọn item mới |
| ReCANet (Ariannezhad et al.) | SIGIR 2022 | Trung bình hơn 54% recall của NBR đến từ item lặp lại, trong khi item lặp chỉ chiếm khoảng 1% kho item |
| **NBR Reality Check** (Li et al.) | ACM TOIS 2023 | Đề xuất chỉ số đo riêng repeat và explore. Phần lớn "tiến bộ" của các mô hình NBR đến từ thiên lệch về item lặp |
| TREx (Li et al.) | 2024 | Tách hẳn hai mô hình repeat và explore rồi ghép lại |
| ReCODE (Dai et al.) | SIGIR 2024 | Mô hình hoá ý định tiêu dùng lặp bằng neural ODE |

**Nhận xét.** Dự đoán tập láng giềng của ego ở slot kế tiếp có cấu trúc **gần như trùng** với next-basket recommendation: tập ở mỗi bước là "giỏ hàng". Bài học của NBR Reality Check mới chỉ được áp dụng cho NBR. Lý do là cộng đồng dynamic graph và cộng đồng recsys dùng khung đánh giá khác nhau. **Mang bài học này sang dòng SimpleDyG chính là đóng góp cầu nối.**

### 2.4 Độ lệch phổ biến và hiện tượng collapse trong Transformer gợi ý

| Công trình | Ý chính |
|---|---|
| Lin et al., *How Do Recommendation Models Amplify Popularity Bias? A Spectral Perspective* (2024) | Độ phổ biến được ghi vào vector suy biến chính. Dimension collapse khuếch đại thiên lệch. Đề xuất phạt giá trị suy biến lớn nhất |
| Yang et al., SPRINT (arXiv 2606.21911, 06/2026) | Tăng kích thước Transformer làm *khuếch đại* popularity bias do spectral collapse. Ràng buộc column-sum của attention và chuẩn phổ của FFN |
| TopDyG, Mi-Learning (WWW 2025) | Dùng PMI với prior theo bậc để giảm dự đoán node hub trong dynamic graph |

**Nhận xét.** Hiện tượng chúng ta thấy trên ML-10M (sụp về một tập hằng) là dạng cực đoan của popularity bias. Có thể đo nó bằng các công cụ đã có (spectral, Gini, coverage). Đây là cơ sở để thiết kế đầu explore có hiệu chỉnh phổ biến dựa trên logit adjustment hoặc PMI, thay vì tự chế cơ chế mới không có nền tảng.

### 2.5 Vai trò của mã hoá thời gian
- GraphMixer (ICLR 2023) cho thấy mã hoá thời gian *cố định* tốt hơn mã hoá học được.
- Ablation của CRAFT: elapsed-time encoding đóng góp trên mọi dataset, còn repeat-time encoding chỉ quan trọng trên dataset nhiều cạnh lặp (wikipedia, uci).
- DyGMamba và RepeatMixer: bỏ đặc trưng thời gian làm giảm hiệu năng.

**Nhận xét.** Tài liệu thường chỉ ablation bằng cách *bỏ* thông tin thời gian. Rất hiếm khi có đối chứng *hoán vị* (giữ phân phối token nhưng phá liên kết thời gian–nội dung) và kiểm định ghép cặp đa seed. Đối chứng per_ego_permute của chúng ta là công cụ phân biệt "mô hình dùng *thứ tự*" với "mô hình chỉ cần *dấu phân cách*".

### 2.6 Bản đồ khoảng trống

| Khía cạnh | Discriminative TGNN | Recsys NBR | **Generative DyG (SimpleDyG / RAG4DyG / TopDyG)** |
|---|---|---|---|
| Có so heuristic mạnh | Có (EdgeBank, Cornell) | Có (Reality Check) | **Chưa** |
| Tách repeat/explore | Có một phần (TGB-Seq, CRAFT-R) | Có | **Chưa** |
| Đo collapse / popularity | Ít | Có (spectral) | **Chỉ có PMI của TopDyG, không đo** |
| Kiểm chứng vai trò thời gian bằng phản thực tế | Ít | – | **Chưa** |
| Giao thức không oracle, thống kê đa seed | Có (TGB) | Một phần | **Chưa** |

---

## 3. Khoảng trống nghiên cứu (phát biểu chính thức)

- **G1. Đánh giá.** Giao thức sinh tập hiện tại không phân biệt được ba trường hợp: mô hình học động học thật, mô hình "nhớ lại" slot gần nhất, và mô hình phát một tập hằng phổ biến. Vì vậy các mức cải thiện được báo cáo, ví dụ +43% của TopDyG trên UCI, chưa thể diễn giải.
- **G2. Mô hình.** Các mô hình sinh hiện có dùng *một* phân phối softmax trên toàn bộ từ vựng node cho cả hai chế độ. Chúng không có cơ chế tường minh để (a) sao chép từ lịch sử khi cần lặp, và (b) tránh mode phổ biến khi cần khám phá.
- **G3. Diễn giải.** Lý do temporal alignment giúp (hoặc không giúp) chưa được kiểm chứng bằng đối chứng phản thực tế và thống kê đúng.

---

## 4. Hướng đề xuất và đóng góp

### C1. Giao thức chẩn đoán "RE-Eval"
Với mỗi truy vấn *u*:
- $N_u = \bigcup_{t<T} S_u^t$ là các node đã từng xuất hiện trong lịch sử của *u*.
- $Y_u^{rep} = Y_u \cap N_u$ và $Y_u^{exp} = Y_u \setminus N_u$.
- Gọi $\hat{Y}_u$ là tập dự đoán (đã khử trùng lặp, giữ thứ tự sinh).

Báo cáo đồng thời các nhóm chỉ số sau.
1. **Tổng thể.** NDCG@5 đã khử trùng lặp (chuẩn); Jaccard; Recall@k.
2. **Repeat.** NDCG/Recall chỉ tính trên $Y^{rep}$, giống Rep-Recall của NBR Reality Check.
3. **Explore.** Recall@k trên $Y^{exp}$ với dự đoán chỉ lấy từ $\hat{Y} \setminus N_u$. Báo cáo kèm tỉ lệ truy vấn có $Y^{exp} \neq \emptyset$.
4. **Hành vi.** Tỉ lệ dự đoán là repeat (PRR = $|\hat{Y} \cap N_u| / |\hat{Y}|$), so với tỉ lệ repeat thật của mục tiêu.
5. **Collapse.**
   - Mode share: tỉ lệ truy vấn nhận tập dự đoán phổ biến nhất. Ngưỡng collapse là ≥ 0.7, giữ nguyên như báo cáo.
   - Item coverage@5.
   - Gini của tần suất node được dự đoán.
   - Entropy của phân phối dự đoán.
6. **Kích thước tập.** Sai số $\big||\hat{Y}| - |Y|\big|$ và tỉ lệ sinh rỗng.
7. **Đặc trưng dataset.** Novelty/surprise index (theo TGB/TGX), tính cả ở mức slot-ego, cùng tỉ lệ repeat của mục tiêu test.

**Bộ heuristic (không oracle, *k* hoặc kích thước tập chọn trên validation):**

| Tên | Định nghĩa |
|---|---|
| `last-slot` | Lặp lại $S_u^{t^*}$ với $t^*$ là slot gần nhất có hoạt động. Đây là heuristic thắng trên UCI |
| `recency-frequency` | Xếp hạng node trong $N_u$ theo (slot gần nhất, rồi tần suất), lấy top-k |
| `ego-pop` | Node xuất hiện nhiều nhất trong lịch sử *u* |
| `global-pop` | Node phổ biến nhất toàn cục trong cửa sổ train, hoặc trong slot gần nhất |
| `ego-pop ∪ global-pop` | Lấy repeat trước, rồi lấp phần còn lại bằng node phổ biến (tương tự TREx-heuristic) |
| `EdgeBank-set` | Biến thể tập của EdgeBank: mọi cạnh đã thấy (cửa sổ ∞ hoặc cửa sổ cố định) |
| `co-occur` | Node hay đồng xuất hiện với các node trong $S_u^{t^*}$, tức láng giềng bậc 2 theo thời gian. Dùng làm heuristic *explore* |

### C2. Kiểm toán quy mô lớn
- **Mô hình:** SimpleDyG (giao thức corrected), RAG4DyG, TopDyG (nếu có code; xem rủi ro R3) và các baseline DyGLib mà paper gốc dùng: GraphMixer, DyGFormer, TGN, DySAT.
- **Đầu ra:** bảng RE-Eval cho mọi mô hình × dataset. Câu hỏi then chốt: phần "thắng" của mỗi mô hình nằm ở repeat hay explore?

### C3. Phân tích phản thực tế về thời gian
Các biến thể:
- `full`
- `same_time`: mọi token thời gian → `<|time0|>`
- `no_time`: bỏ token thời gian
- `per_ego_permute`: hoán vị nhãn thời gian trong từng ego
- `global_shuffle`: xáo trộn thứ tự slot
- `shift`: dịch nhãn thời gian ±1

Thêm một *probe*: dự đoán chỉ số slot từ hidden state để kiểm tra mô hình có biểu diễn thời gian hay không.

Mọi so sánh đều ghép cặp theo seed, với cùng split và cùng khởi tạo khi có thể.

### C4. Phương pháp RE-DyG (Repeat–Explore decoder)
Mục tiêu thiết kế: **tối giản, có cơ sở, cắm vào được mọi mô hình sinh**. Không thêm module nặng.

Tại mỗi bước giải mã *j*, với hidden state $h_j$ của backbone (GPT-2 của SimpleDyG):

$$p(v \mid \cdot) = g_j \cdot p^{rep}(v) + (1-g_j) \cdot p^{exp}(v)$$

- **Cổng** $g_j = \sigma(w_g^\top [h_j; \phi_u])$. Ở đây $\phi_u$ là thống kê rẻ của ego: tỉ lệ repeat lịch sử, độ dài lịch sử, số slot từ lần hoạt động gần nhất.
- **Đầu repeat** $p^{rep}$: attention hoặc pointer chỉ trên các vị trí của node thuộc $N_u$ trong chuỗi đầu vào (copy mechanism kiểu pointer-generator / RepeatNet). Logit cộng thêm hai đặc trưng **có thể giải thích**: khoảng cách slot đến lần xuất hiện gần nhất và tần suất trong lịch sử. Như vậy `recency-frequency` là một *trường hợp đặc biệt* của đầu này. Đây là lập luận quan trọng: RE-DyG không bao giờ kém heuristic một cách cấu trúc.
- **Đầu explore** $p^{exp}$: softmax trên $V \setminus N_u$ (che các node đã có), với **logit adjustment**: $\text{logit}(v) - \tau \log \pi(v)$, trong đó $\pi$ là độ phổ biến train. Cơ sở lý thuyết là logit adjustment cho long-tail (Menon et al., ICLR 2021). Nó tương đương PMI khi τ = 1, nên nối được với Mi-Learning của TopDyG nhưng chỉ áp cho phần explore.
- **Huấn luyện:** NLL trên chuỗi mục tiêu với padding được che (như giao thức corrected). Thêm tuỳ chọn giám sát phụ cho cổng bằng nhãn $\mathbb{1}[v \in N_u]$, với trọng số λ chọn trên validation.
- **Giải mã tập:** không sinh lặp (che node đã sinh). Dừng ở `<|endofpre|>` hoặc khi đạt kích thước dự đoán $\hat{n}_u$ từ một đầu hồi quy nhỏ, chọn trên validation. Cách này giải quyết lỗi "sinh rỗng / sinh lặp" của giao thức gốc.
- **Phiên bản training-free (RE-Fuse):** $p = \lambda \, p_{model} + (1-\lambda) \, p_{heur}$ với $p_{heur}$ từ `recency-frequency`, λ chọn trên validation. Đây vừa là baseline cho C4, vừa là *thước đo*: nếu RE-DyG chỉ ngang RE-Fuse thì đóng góp phương pháp yếu (xem H4).

**Vì sao không chọn phương pháp lớn hơn?** Có ba lý do. (1) Ngân sách 2×T4. (2) Luận điểm của bài là *đơn giản, đúng chỗ*. (3) Reviewer WWW đánh giá cao các phương pháp nhỏ, có insight rõ và giải thích được, nếu đi kèm phân tích chặt. Một kiến trúc mới phức tạp sẽ làm loãng thông điệp "đánh giá lại".

---

## 5. Câu hỏi nghiên cứu và giả thuyết (có tiêu chí bác bỏ)

| RQ | Giả thuyết | Bị bác bỏ nếu |
|---|---|---|
| **RQ1.** Heuristic đứng ở đâu so với mô hình sinh, dưới giao thức không oracle? | **H1:** Trên các dataset có tỉ lệ repeat của mục tiêu ≥ 50%, ít nhất một heuristic ngang hoặc vượt SimpleDyG và RAG4DyG về NDCG@5 | Trên mọi dataset như vậy, mô hình tốt nhất vượt heuristic tốt nhất, với CI 95% ghép cặp không chứa 0 |
| **RQ2.** Điểm số của mô hình đến từ đâu? | **H2:** Hơn 70% NDCG@5 của mô hình sinh đến từ $Y^{rep}$. Explore-Recall@5 của mô hình sinh không vượt `global-pop` một cách có ý nghĩa | Explore-Recall của mô hình vượt `global-pop` có ý nghĩa thống kê trên ≥ một nửa số dataset |
| **RQ3.** Collapse phổ biến tới mức nào và liên quan gì đến dữ liệu? | **H3:** Mode share tương quan dương với độ lệch phân phối bậc (Gini bậc đích) và tương quan âm với độ dài lịch sử ego. Logit adjustment giảm mode share xuống dưới 0.7 | Không có tương quan (Spearman \|ρ\| < 0.3 qua các dataset × seed), hoặc logit adjustment không làm giảm collapse |
| **RQ4.** RE-DyG có cải thiện thật không? | **H4:** RE-DyG ≥ max(heuristic tốt nhất, SimpleDyG) về NDCG@5 tổng, *và* vượt SimpleDyG về Explore-Recall@5, trên ≥ 5/7 dataset; RE-DyG > RE-Fuse | RE-DyG ≤ RE-Fuse trên đa số dataset. Khi đó đóng góp phương pháp chỉ là "trộn heuristic" → chuyển sang phương án B (§11) |
| **RQ5.** Token thời gian đóng vai trò gì? | **H5:** Sau khi có cơ chế repeat tường minh, chênh lệch giữa `full` và `per_ego_permute` chỉ còn ý nghĩa trên dataset ít lặp | Chênh lệch có ý nghĩa trên cả dataset nhiều lặp, hoặc không có ý nghĩa ở đâu cả. Cả hai kết quả đều *báo cáo được*, vì đây là RQ phân tích |

> Ghi chú phương pháp luận: giả thuyết và ngưỡng phải được **cố định trước Phase 3**. Ghi chúng vào `reports/preregistration.md` có commit hash, để tránh HARKing (đặt giả thuyết sau khi thấy kết quả).

---

## 6. Thiết kế thực nghiệm

### 6.1 Dataset

| Nhóm | Dataset | Nguồn | Lý do chọn | Ghi chú tiền xử lý |
|---|---|---|---|---|
| Gốc (bắt buộc) | UCI, ML-10M, Hepth, MMConv | Preprocess của SimpleDyG | So trực tiếp với dòng SimpleDyG, RAG4DyG, TopDyG | Dùng nguyên 13 slot. Hepth là inductive |
| Nhiều lặp | Wikipedia, Reddit (hoặc LastFM) | DyGLib / TGB | Repeat ratio cao, dễ thấy hiệu ứng `last-slot` | Rời rạc hoá thành 13 slot đều theo thời gian, giống SimpleDyG |
| Ít lặp | 1–2 dataset TGB-Seq, ví dụ GoogleLocal hoặc Yelp (lấy mẫu con) | TGB-Seq (`pip install tgb-seq`) | Kiểm tra phần explore khi heuristic không có lợi thế | Lấy mẫu con theo ego để vừa ngân sách. Ghi rõ quy tắc lấy mẫu |

Tiêu chí: phủ được dải novelty index từ thấp đến cao. **Tính novelty/surprise cho mọi dataset ở Phase 1, trước khi chạy mô hình**, rồi đặt các dataset lên một trục. Nhờ vậy kết quả có thể được diễn giải như một đường xu hướng, thay vì một bảng rời rạc.

### 6.2 Phương pháp so sánh
1. Heuristic (§4, C1), 7 phương pháp.
2. SimpleDyG, theo giao thức corrected; báo thêm author_compat để đối chiếu.
3. RAG4DyG (code công khai: github.com/YuxiaWu/RAG4DyG).
4. TopDyG, nếu có code; nếu không thì cài lại riêng Mi-Learning trên SimpleDyG (xem R3).
5. DyGLib baseline: GraphMixer, DyGFormer, TGN, DySAT. **Dùng lại kết quả vòng 1 cho UCI và ML-10M**, tính lại chỉ số mới từ file dự đoán đã lưu. Trên dataset mới, chỉ chạy DyGFormer và GraphMixer với số epoch giới hạn.
6. Đối chứng phía recsys: RepeatNet hoặc TREx chuyển sang bài toán tập ego, để reviewer recsys không nói "đã có". Chỉ chạy trên 4 dataset gốc.
7. RE-Fuse, RE-DyG và các ablation.

### 6.3 Ablation cho RE-DyG
- Bỏ cổng (g cố định = tỉ lệ repeat validation).
- Bỏ đặc trưng recency/frequency trong đầu repeat.
- τ ∈ {0, 0.5, 1, 1.5} cho đầu explore.
- Bỏ che $N_u$ ở đầu explore.
- Bỏ đầu kích thước tập (dùng `<|endofpre|>`).
- Bỏ giám sát phụ cho cổng.
- Backbone: GPT-2 của SimpleDyG; tuỳ chọn thêm RAG4DyG để chứng minh tính "cắm được".

### 6.4 Giao thức và thống kê
- **Split:** giữ nguyên split của SimpleDyG cho 4 dataset gốc. Dataset mới dùng 11/1/1 slot cho train/val/test.
- **Chọn siêu tham số:** chỉ trên validation, bằng grid nhỏ cố định và công bố trước. Không chạm test trước khi khoá cấu hình.
- **Seed:** 5 seed cho mọi cấu hình; 10 seed cho UCI và các so sánh then chốt (vì test UCI chỉ có 110 truy vấn, phương sai cao).
- **Kiểm định:**
  - Hiệu số ghép cặp theo seed, CI 95% theo phân phối t.
  - Kiểm tra bổ sung bằng bootstrap theo truy vấn (10.000 lần lặp) trên dự đoán gộp.
  - Hiệu chỉnh Holm cho các so sánh nhiều phương pháp trên cùng dataset.
  - Báo cáo effect size, không chỉ p-value.
- **Tổng hợp nhiều dataset:** xếp hạng trung bình kèm kiểm định Friedman/Nemenyi theo kiểu Demšar (2006), nếu có ≥ 6 dataset.
- **Ngưỡng collapse:** giữ 0.7 như báo cáo, kèm phân tích độ nhạy với 0.5 và 0.9.

### 6.5 Ngân sách tính toán trên 2×T4 (Kaggle)
Căn cứ đã đo: SimpleDyG cho UCI và ML-10M tổng khoảng 66 GPU-giờ trên nhiều lượt chạy. GraphMixer ML-10M là khoản đắt nhất, nên **không chạy lại**. **Đo lại chi phí trên một seed ở Phase 0** rồi điền bảng dưới; các con số là trần ước lượng để lập kế hoạch.

| Hạng mục | Cấu hình | Trần ước lượng (GPU-giờ) |
|---|---|---|
| Heuristic + RE-Eval trên dự đoán cũ | CPU | 0 |
| SimpleDyG corrected, 3 dataset mới (Hepth, MMConv, + 1) | 5 seed | khoảng 40–60 |
| RAG4DyG trên 4 dataset gốc | 5 seed | khoảng 40–80 (có bước huấn luyện retriever) |
| TopDyG / Mi-Learning trên 4 dataset gốc | 5 seed | khoảng 30–50 |
| RE-DyG chính, 7 dataset | 5 seed (UCI 10) | khoảng 60–90 |
| Ablation RE-DyG, 3 dataset đại diện | 6 biến thể × 5 seed | khoảng 50–70 |
| Counterfactual thời gian, 4 dataset | 6 biến thể × 5 seed, có tái dùng | khoảng 40–60 |
| DyGFormer + GraphMixer trên dataset mới (epoch giới hạn) | 3 seed | khoảng 40–80 |
| **Tổng** | | **khoảng 300–490 GPU-giờ**, tức khoảng 150–245 giờ chạy song song trên 2×T4 |

Quota GPU miễn phí của Kaggle có giới hạn theo tuần (khoảng 30 giờ/tuần, cần kiểm tra lại). Vì vậy **ngân sách thực tế cần nhiều tài khoản thành viên nhóm chạy song song**, hoặc thêm nguồn GPU khác. Thứ tự ưu tiên khi thiếu ngân sách: (1) 4 dataset gốc; (2) 1 dataset ít lặp; (3) 1 dataset nhiều lặp; (4) ablation. Đối chứng recsys và baseline DyGLib trên dataset mới là phần có thể cắt.

Tận dụng runtime đã có: `tools/kaggle_pipeline_dual.py`, checkpoint/resume và quy ước `SESSION_HOURS`.

---

## 7. Quy trình nghiên cứu từng bước

Tổng thời gian dự kiến: **khoảng 20–24 tuần** với nhóm 2–3 người. Mỗi phase có **sản phẩm** và **cổng quyết định (go/no-go)**.

### Phase 0. Chuẩn bị và khoá giao thức (tuần 1–2)

> **Trạng thái (05/11/2026):**
> - Bước 1, 3, 5 và cổng G0 đã xong.
> - Bước 2 xong cho vòng 1; dự đoán của vòng 2 và 3 cần tải lại từ Output Kaggle.
> - Bước 4 có notebook sẵn để chạy.
>
> Chi tiết ở `reports/PHASE0_BAO_CAO.md`.
1. Tách mã đánh giá thành module độc lập `re_eval/`, gồm metrics.py, heuristics.py và collapse.py. Viết unit test với ví dụ tay: tập rỗng, tập trùng lặp, $Y^{exp} = \emptyset$.
2. Chuẩn hoá định dạng dự đoán: `{dataset, method, seed, ego, ranked_list, set}` dạng JSONL. Viết converter cho file dự đoán vòng 1–3 đã có trong `results/`.
3. Tính lại toàn bộ số heuristic theo quy tắc **không oracle**, *k* chọn trên validation. So với số cũ và ghi chênh lệch vào báo cáo.
4. Đo chi phí 1 seed cho SimpleDyG trên Hepth và MMConv để hiệu chỉnh bảng §6.5.
5. Viết `reports/preregistration.md` (H1–H5, ngưỡng, kiểm định, grid siêu tham số) và commit.

**Sản phẩm:** module `re_eval` có test, bản preregistration, bảng chi phí thực đo.
**Cổng G0:** RE-Eval chạy được trên dự đoán vòng 1 và tái tạo đúng các số đã báo (UCI .29 cho last-slot, mode share ML-10M).

### Phase 1. Đặc trưng hoá dataset (tuần 2–4)
1. Tải và rời rạc hoá các dataset mới về 13 slot. Ghi script và hash dữ liệu.
2. Tính cho từng dataset:
   - novelty/surprise index ở mức cạnh và mức ego-slot;
   - tỉ lệ repeat của mục tiêu test;
   - phân phối $|Y_u|$;
   - Gini bậc;
   - độ dài lịch sử.
3. Vẽ hình "bản đồ dataset": trục x là tỉ lệ repeat, trục y là Gini bậc.

**Sản phẩm:** Bảng 1 và Hình 1 của bài.
**Cổng G1:** có ít nhất 1 dataset với tỉ lệ repeat của mục tiêu < 30%. Nếu TGB-Seq sau khi rời rạc hoá vẫn nhiều lặp, đổi dataset trước khi đi tiếp.

### Phase 2. Kiểm toán: heuristic và mô hình hiện có (tuần 4–9)
1. Chạy 7 heuristic trên 7–8 dataset (CPU).
2. Chạy SimpleDyG corrected trên các dataset còn thiếu.
3. Cài và chạy RAG4DyG. Trước hết **tái lập số của paper RAG4DyG trên UCI** để chứng minh cài đúng.
4. TopDyG: tìm code; nếu không có, liên hệ tác giả; nếu vẫn không có, cài lại Mi-Learning (PMI với prior bậc) trên backbone SimpleDyG và ghi rõ là "tái cài đặt".
5. Tính RE-Eval đầy đủ và collapse cho mọi mô hình.
6. Chạy các counterfactual thời gian (C3) trên 4 dataset gốc, dùng chung backbone SimpleDyG.

**Sản phẩm:** Bảng 2 (tổng thể), Bảng 3 (repeat vs explore), Hình 2 (collapse), Hình 3 (counterfactual thời gian).
**Cổng G2, quyết định quan trọng nhất:**
- Nếu **H1 và H2 đúng**: có câu chuyện kiểm toán mạnh, đi tiếp Phase 3.
- Nếu mô hình sinh thắng heuristic rõ ở phần explore: vẫn đi tiếp, nhưng đổi thông điệp thành "mô hình sinh thật sự học explore; RE-DyG làm phần repeat tốt hơn".
- Nếu kết quả hỗn loạn và không có quy luật theo trục dataset: dừng phần phương pháp, viết bài reproducibility (phương án B).

### Phase 3. Phát triển RE-DyG (tuần 8–14)
1. Cài RE-Fuse (training-free) trước, vì nó cho mốc dưới ngay lập tức.
2. Cài RE-DyG trên backbone SimpleDyG, theo thứ tự đầu repeat → cổng → đầu explore có logit adjustment → đầu kích thước tập. Sau mỗi thành phần, chạy *chỉ trên validation* của UCI và ML-10M để kiểm tra không lỗi.
3. Kiểm tra đúng đắn:
   - khi g ≡ 1 và chỉ dùng đặc trưng recency/frequency, RE-DyG phải tái tạo `recency-frequency`;
   - khi g ≡ 0 và τ = 0, phải gần SimpleDyG (trừ phần che $N_u$).
4. Chọn siêu tham số trên validation theo grid đã đăng ký trước. **Khoá cấu hình** bằng commit hash trước khi chạy test.
5. Chạy test trên 7 dataset × 5 seed (UCI 10).

**Sản phẩm:** Bảng 4 (kết quả chính), file cấu hình đã khoá.
**Cổng G3:** đánh giá H4. Nếu RE-DyG không vượt RE-Fuse, *không tinh chỉnh thêm trên test*. Ghi nhận kết quả âm và chuyển sang phương án A' (§11).

### Phase 4. Ablation, phân tích, độ bền (tuần 13–17)
1. Chạy ablation §6.3 trên 3 dataset đại diện: một nhiều lặp, một trung bình, một ít lặp.
2. Phân tích cổng: phân phối $g$ theo tỉ lệ repeat thật của ego (calibration plot).
3. Phân tích collapse: mode share, coverage, Gini trước và sau logit adjustment. Thêm phân tích phổ (giá trị suy biến lớn nhất của ma trận điểm) để nối với Lin et al. 2024.
4. Độ nhạy:
   - với số slot (13 so với 7 và 26) trên 1–2 dataset;
   - với ngưỡng collapse;
   - với cách chọn *k*.
5. Phân tích theo nhóm ego: theo độ dài lịch sử, theo bậc, theo tỉ lệ repeat.
6. Hiệu quả: thời gian huấn luyện và suy luận, số tham số tăng thêm. Kỳ vọng dưới 1% tham số.
7. Nghiên cứu ca (case study): 3–5 ego minh hoạ ba chế độ repeat, explore và collapse.

**Sản phẩm:** Bảng 5–6, Hình 4–6.

### Phase 5. Viết bài và phát hành (tuần 16–22)
1. Viết theo dàn ý §10. Hình vẽ dùng lại pipeline `tools/paper_figures.py`.
2. Phát hành mã nguồn: `re_eval` (pip-installable), heuristic, RE-DyG, script tiền xử lý, toàn bộ file dự đoán (nén) và notebook tái lập trên Kaggle.
3. Nội bộ phản biện chéo: một người không tham gia phần thực nghiệm đóng vai reviewer, dùng §9.
4. Đối chiếu số trong bài với file kết quả bằng script tự động, không chép tay.

### Phase 6. Nộp bài và đáp phản biện (tuần 22+)
- Chuẩn bị sẵn phụ lục: số đầy đủ mọi seed, phân tích độ nhạy, chi tiết cài lại TopDyG.
- Lập sẵn bảng "câu hỏi tiên liệu → bằng chứng → vị trí trong phụ lục" từ §9.

---

## 8. Kiểm soát chất lượng và tái lập
- Mọi số trong bài sinh từ một lệnh duy nhất: `python -m re_eval.report --all`.
- Lưu hash dữ liệu, commit mã và seed vào từng file kết quả.
- Không dùng test để chọn bất cứ thứ gì. Log truy cập test được ghi tự động.
- Giữ cả author_compat lẫn corrected cho SimpleDyG, để người đọc thấy ảnh hưởng của sửa lỗi.
- Công bố các kết quả âm, ví dụ biến thể không giúp hoặc dataset mà heuristic thua.

---

## 9. Phản biện tiên liệu và cách đáp

| # | Phản biện có thể gặp | Đánh giá độ nguy hiểm | Cách phòng / đáp |
|---|---|---|---|
| 1 | "Repeat–explore đã có từ RepeatNet (2019); áp sang dynamic graph là tăng tiến (incremental)." | **Cao** | (a) Đóng góp chính là *giao thức và kiểm toán* làm lộ vấn đề trong dòng SimpleDyG / RAG4DyG / TopDyG. RE-DyG là hệ quả được dẫn dắt bởi phân tích, không phải điểm nhấn duy nhất. (b) Có so trực tiếp với RepeatNet/TREx chuyển sang bài toán tập ego. (c) Có các khác biệt cụ thể: token thời gian slot, giải mã tập có kích thước, logit adjustment cho collapse, cắm vào được backbone sinh. Viết rõ ở phần Related Work |
| 2 | "Heuristic thắng chỉ vì UCI/ML-10M là dataset dễ hoặc nhỏ." | Trung bình | Đó chính là luận điểm: các paper dùng chính 4 dataset này để khẳng định SOTA. Bổ sung dataset ít lặp (TGB-Seq) và trục novelty, để kết luận là *điều kiện theo đặc trưng dữ liệu* chứ không phải tuyệt đối |
| 3 | "Cài lại RAG4DyG/TopDyG sai nên thấp." | **Cao** | Tái lập số paper gốc trên ít nhất 1 dataset trước khi dùng. Nếu không tái lập được, báo cả hai số (paper và của mình) và phân tích. Dùng code chính thức khi có. Liên hệ tác giả. Công bố file dự đoán để người khác kiểm |
| 4 | "Collapse trên ML-10M là do chọn siêu tham số kém." | Trung bình | Đã thử patience 20, giao thức corrected và 5 seed, vẫn collapse 14/15. Ở dự án mới, chạy thêm một grid nhỏ (lr, dropout, độ dài chuỗi) và báo tỉ lệ collapse trên *toàn grid*, không chỉ cấu hình tốt nhất |
| 5 | "Logit adjustment / PMI đã có trong TopDyG." | Trung bình | TopDyG áp PMI cho *toàn bộ* phân phối. RE-DyG chỉ áp cho phần explore và giữ nguyên phần repeat. Có ablation áp toàn cục (≈ TopDyG) so với chỉ áp explore. Nếu áp toàn cục làm hại phần repeat, đó là bằng chứng cho thiết kế tách |
| 6 | "NDCG@5 khử trùng lặp khác paper gốc, nên so sánh không công bằng." | Thấp | Báo cả hai phiên bản. Chứng minh bằng ví dụ rằng phiên bản giữ trùng lặp có thể vượt 1 hoặc thưởng cho việc sinh lặp |
| 7 | "Bài toán snapshot 13 slot là nhân tạo; nên dùng TGB với MRR." | Trung bình | Phạm vi bài là *giao thức sinh tập* mà một dòng paper WWW đang dùng. Thêm phụ lục: chuyển điểm của RE-DyG sang chấm cặp và báo MRR trên 1 dataset TGB để chứng minh không mất hiệu năng discriminative. Phân tích độ nhạy với số slot |
| 8 | "Kiểm định thống kê yếu, test UCI chỉ 110 truy vấn." | Trung bình | Dùng 10 seed, bootstrap theo truy vấn, CI và effect size. Thừa nhận giới hạn và kết luận thận trọng trên UCI |
| 9 | "Cải thiện của RE-DyG chỉ đến từ heuristic nhúng sẵn." | **Cao** | Đây đúng là lý do có RE-Fuse và giả thuyết H4. RE-DyG phải vượt RE-Fuse; nếu không, bài báo cáo trung thực và đổi khung đóng góp (§11). Phân tích riêng phần explore, nơi heuristic repeat không giúp được |
| 10 | "Temporal alignment không giúp chỉ là do UCI quá nhỏ." | Trung bình | C3 làm trên 4 dataset, có per_ego_permute và global_shuffle. Có probe biểu diễn. Kết luận được phát biểu *theo dataset*, không tổng quát hoá quá mức. MMConv là dataset paper gốc báo no_time (.260) > full (.184), nên đáng kiểm tra |
| 11 | "Không có lý thuyết." | Thấp–trung bình | Thêm mệnh đề đơn giản: (a) với cổng và đặc trưng phù hợp, RE-DyG bao hàm `recency-frequency`, nên lớp giả thuyết của nó chứa heuristic; (b) logit adjustment tối ưu balanced error (dẫn Menon et al.). Không cần định lý mới |
| 12 | "Phạm vi quá hẹp cho WWW." | Trung bình | Nhấn mạnh tác động: một dòng paper WWW'24–'25 có thể đã đo nhầm tiến bộ. Có công cụ RE-Eval dùng lại được và nối ba cộng đồng (TGNN, recsys NBR, generative DyG). Nếu vẫn bị đánh giá hẹp, chuyển sang SIGIR/CIKM hoặc track reproducibility |
| 13 | "Tác giả gốc đã sửa trong code mới." | Thấp | Kiểm tra repo gốc ở Phase 0, ghi commit đã dùng (fa0dc82) và so với HEAD mới nhất |

**Nguyên tắc giọng văn:** phê bình *giao thức*, không phê bình *tác giả*. Cảm ơn tác giả vì đã công bố code. Mọi phát hiện về lỗi đều kèm bằng chứng tái lập được.

---

## 10. Dàn ý bài báo (khoảng 9 trang + phụ lục)

1. **Introduction:** dòng generative DyG; câu hỏi "tiến bộ đến từ đâu?"; Hình 0 (heuristic vs mô hình trên UCI và ML-10M, cùng tỉ lệ collapse); 4 đóng góp.
2. **Related work:** generative DyG; đánh giá và heuristic trong TGNN; repeat/explore trong recsys; popularity bias.
3. **Problem and RE-Eval protocol:** định nghĩa, chỉ số, heuristic, quy tắc không oracle.
4. **Auditing generative DyG models (RQ1–RQ3):** Bảng 2–3, Hình 2, bản đồ dataset.
5. **Is time used? Counterfactual analysis (RQ5).**
6. **RE-DyG:** phương pháp (≤ 1,5 trang) và các mệnh đề đơn giản.
7. **Experiments (RQ4):** kết quả chính, ablation, phân tích cổng, collapse và hiệu quả.
8. **Discussion and recommendations:** checklist cho người đánh giá mô hình sinh dynamic graph.
9. **Limitations and conclusion.**

**Phụ lục:** số đầy đủ theo seed; độ nhạy; chi tiết tiền xử lý; chi tiết cài lại TopDyG; author_compat so với corrected.

---

## 11. Rủi ro, phương án dự phòng và nơi nộp

| Mã | Rủi ro | Xác suất | Phương án |
|---|---|---|---|
| R1 | RE-DyG không vượt RE-Fuse (H4 sai) | Trung bình | **Phương án A':** bài kiểm toán + RE-Fuse làm "baseline mạnh bắt buộc" + giao thức. Vẫn phù hợp full paper ở CIKM/WSDM hoặc track reproducibility |
| R2 | Mô hình sinh thắng heuristic trên mọi dataset mới | Thấp–trung bình | Đổi thông điệp: "heuristic chỉ mạnh trên dataset gốc; benchmark gốc không phù hợp", nối với TGB-Seq. Vẫn là kết quả có giá trị |
| R3 | Không có code TopDyG | Trung bình | Cài lại Mi-Learning trên SimpleDyG, ghi rõ. Nếu không tái lập được số của TopDyG, báo trung thực và không khẳng định vượt TopDyG |
| R4 | Thiếu GPU | **Cao** | Ưu tiên theo §6.5. Tái dùng dự đoán cũ. Heuristic chạy trên CPU. Giảm seed xuống 3 cho dataset phụ, nhưng giữ 5–10 cho dataset gốc |
| R5 | Dataset TGB-Seq rời rạc hoá quá lớn | Trung bình | Lấy mẫu con theo ego, giữ toàn bộ lịch sử của các ego được chọn, cố định seed lấy mẫu |
| R6 | Bị đánh giá là "chỉ là reproducibility" | Trung bình | Khi đó nộp thẳng vào track reproducibility của SIGIR hoặc ECIR, nơi loại bài này được đánh giá đúng giá trị |
| R7 | *(phát hiện ở Phase 0)* Đặc trưng nội dung của Hepth (`node_features.npy`) không được công bố, trong khi mọi ego test của Hepth đều là node mới | **Cao** cho riêng Hepth | Xin file từ tác giả. Nếu không có, báo Hepth ở dạng không đặc trưng như điểm cuối của trục novelty, hoặc tự dựng lại từ abstract hep-th (KDD Cup 2003) nếu khớp được ID |

**Nơi nộp gợi ý.** Hạn nộp phải kiểm tra trên CFP chính thức; hạn WWW 2027 nhiều khả năng đã qua.
- **Phương án A (đủ C1–C4):** SIGIR 2027 full paper (hạn thường vào tháng 1), KDD 2027 (thường tháng 2), CIKM 2027 (thường tháng 5), WSDM 2028 (thường tháng 8), WWW 2028 (thường tháng 10).
- **Phương án A' / B:** CIKM, hoặc track reproducibility của SIGIR / ECIR; LoG (Learning on Graphs).
- **Workshop:** ICBINB (nơi Cornell et al. 2025 công bố), Temporal Graph Learning workshop tại NeurIPS/KDD.

Với timeline 20–24 tuần tính từ 11/2026, mục tiêu thực tế là **CIKM 2027 hoặc WSDM 2028**. SIGIR/KDD 2027 chỉ khả thi nếu rút gọn thành phương án A'.

---

## 12. Mối đe dọa đến tính hợp lệ (Threats to validity)

- **Nội tại.** Lỗi cài đặt heuristic hoặc chỉ số. Giảm thiểu bằng unit test, bằng việc tái tạo số cũ (G0) và bằng đối chiếu chéo với `results/`.
- **Cấu trúc (construct).** "Repeat" được định nghĩa theo $N_u$ toàn lịch sử. Thêm định nghĩa thay thế theo cửa sổ gần (w slot) để kiểm độ bền. Ngưỡng collapse 0.7 có tính quy ước, nên có phân tích độ nhạy.
- **Ngoại tại.** Kết luận phụ thuộc cách rời rạc hoá 13 slot và lựa chọn dataset. Giảm thiểu bằng trục novelty, độ nhạy số slot và ít nhất một dataset ít lặp.
- **Kết luận thống kê.** Test nhỏ và nhiều so sánh. Giảm thiểu bằng nhiều seed, bootstrap, Holm và effect size. Không đọc kết quả chỉ qua p-value.

---

## 13. Checklist trước khi nộp
- [ ] Preregistration đã commit trước Phase 3.
- [ ] Mọi phương pháp chọn *k* / kích thước tập trên validation; không có oracle.
- [ ] Tái lập được số gốc của SimpleDyG (UCI) và RAG4DyG (≥ 1 dataset).
- [ ] RE-Eval có unit test và đã được phát hành.
- [ ] Mọi bảng sinh tự động từ file kết quả.
- [ ] Báo cáo cả author_compat và corrected.
- [ ] Có RE-Fuse và RepeatNet/TREx làm đối chứng.
- [ ] Có phân tích collapse và phổ.
- [ ] Có counterfactual thời gian với per_ego_permute.
- [ ] Phần limitations nêu rõ phạm vi giao thức sinh tập và 13 slot.
- [ ] Phản biện nội bộ theo §9 đã thực hiện.

---

## Tài liệu tham khảo chính
- Wu, Fang, Liao. *On the Feasibility of Simple Transformer for Dynamic Graph Modeling* (SimpleDyG). WWW 2024. https://arxiv.org/abs/2401.14009
- Wu, Fang, Liao. *Retrieval Augmented Generation for Dynamic Graph Modeling* (RAG4DyG). https://arxiv.org/abs/2408.14523 · code: https://github.com/YuxiaWu/RAG4DyG
- Zhang et al. *Triangle Matters! TopDyG: Topology-aware Transformer for Link Prediction on Dynamic Graphs*. WWW 2025.
- Nguyen Minh Duc, Viet Cuong Ta. *Sequence Diffusion Model for Temporal Link Prediction in Continuous-Time Dynamic Graph* (SDG). https://arxiv.org/abs/2601.23233
- Wang et al. *Generative temporal link prediction via self-tokenized sequence modeling* (GLSM). World Wide Web 23, 2020.
- Poursafaei et al. *Towards Better Evaluation for Dynamic Link Prediction* (EdgeBank). NeurIPS 2022 D&B.
- Huang et al. *Temporal Graph Benchmark for Machine Learning on Temporal Graphs*. NeurIPS 2023 D&B. https://arxiv.org/abs/2307.01026
- Shirzadkhani et al. *Temporal Graph Analysis with TGX*. WSDM 2024. https://arxiv.org/abs/2402.03651
- Cornell et al. *On the Power of Heuristics in Temporal Graphs*. ICBINB @ ICLR 2025, PMLR 296. https://proceedings.mlr.press/v296/cornell25a.html
- Yi et al. *TGB-Seq Benchmark: Challenging Temporal GNNs with Complex Sequential Dynamics*. ICLR 2025. https://arxiv.org/abs/2502.02975
- Yi et al. *Future Link Prediction Without Memory or Aggregation* (CRAFT). https://arxiv.org/abs/2505.19408
- Ren et al. *RepeatNet*. AAAI 2019. https://arxiv.org/abs/1812.02646
- Ariannezhad et al. *ReCANet*. SIGIR 2022.
- Li, Jullien, Ariannezhad, de Rijke. *A Next Basket Recommendation Reality Check*. ACM TOIS 41(4), 2023. https://arxiv.org/abs/2109.14233
- Li et al. *Are We Really Achieving Better Beyond-Accuracy Performance in Next Basket Recommendation?* (TREx). https://arxiv.org/abs/2405.01143
- Dai et al. *ReCODE: Modeling Repeat Consumption with Neural ODE*. SIGIR 2024.
- Lin et al. *How Do Recommendation Models Amplify Popularity Bias? An Analysis from the Spectral Perspective*. 2024.
- Yang et al. *The Pitfall of Scaling Up: Uncovering and Mitigating Popularity Bias Amplification in Scaling Transformer-based Recommenders* (SPRINT). https://arxiv.org/abs/2606.21911
- Menon et al. *Long-tail Learning via Logit Adjustment*. ICLR 2021.
- Cong et al. *Do We Really Need Complicated Model Architectures for Temporal Networks?* (GraphMixer). ICLR 2023.
- Yu et al. *Towards Better Dynamic Graph Learning: New Architecture and Unified Library* (DyGFormer/DyGLib). NeurIPS 2023.
- Demšar. *Statistical Comparisons of Classifiers over Multiple Data Sets*. JMLR 2006.
