# Phase 0: Báo cáo kết quả

> Thuộc đề xuất `reports/DE_XUAT_HUONG_NGHIEN_CUU.md`. Ngày 05/11/2026.
> Số liệu sinh tự động bằng `python -m re_eval.report`. Bảng đầy đủ nằm ở `results/phase0/`.

## 1. Trạng thái các việc của Phase 0

| Việc (đề xuất §7, Phase 0) | Trạng thái | Sản phẩm |
|---|---|---|
| 1. Module đánh giá độc lập, có unit test | **Xong** | `re_eval/` (data, metrics, collapse, heuristics, predictions, stats, report) và `tests/test_re_eval.py` (22 test, đều pass) |
| 2. Chuẩn hoá định dạng dự đoán, converter cho dự đoán cũ | **Xong một phần** | `re_eval/predictions.py` đọc được dự đoán vòng 1 (100 run). Dự đoán từng run của vòng 2 và 3 **không có trong repo**, chỉ nằm ở Output Kaggle (xem §6) |
| 3. Tính lại heuristic không oracle | **Xong**, cho 4 dataset gốc | 8 heuristic, kích thước tập chọn trên validation |
| 4. Đo chi phí SimpleDyG trên Hepth/MMConv | **Đã sẵn sàng để chạy** | `notebooks/SimpleDyG_Phase0_2GPU.ipynb`, `notebooks/SimpleDyG_Phase0_Data.zip` |
| 5. Preregistration | **Xong** | `reports/preregistration.md` |
| **Cổng G0** | **Đạt** | 304/304 số đã báo trước đây được tái tạo, sai khác < 1e-9: NDCG@5, NDCG@5 kiểu tác giả và Jaccard của 100 run, cùng heuristic last-slot (.2928 trên UCI, .1193 trên ML-10M) |

**Một chỗ trong đề xuất cần đính chính.** Đề xuất §1.2 ghi rằng baseline "chọn *k* theo oracle". Kiểm tra `validation_search.json` cho thấy pipeline của chúng ta **đã chọn *k* trên validation**. Giá trị `jaccard_oracle_max_k` chỉ được lưu làm tham chiếu và không dùng để chọn. Như vậy chỉ code gốc của tác giả mới có vấn đề này, còn các số của chúng ta sạch.

## 2. Hồ sơ dataset: repeat và explore

Một mục tiêu được gọi là *repeat* nếu node đó đã xuất hiện trong lịch sử của ego.

| Dataset | Split | #truy vấn | \|Y\| TB | Tỉ lệ repeat của mục tiêu | Truy vấn có phần explore | Truy vấn chỉ có repeat | Recall của slot gần nhất |
|---|---|---|---|---|---|---|---|
| UCI | train / test | 1708 / 110 | 1.75 / 1.79 | **.33 → .52** | .76 / .56 | .24 / .44 | .24 / .34 |
| ML-10M | train / test | 13700 / 396 | 1.64 / 2.50 | **.11 → .36** | .93 / .81 | .07 / .19 | .06 / .15 |
| MMConv | train / test | 7464 / 992 | 2.18 / 1.93 | **.28 → .37** | .83 / .76 | .17 / .24 | .10 / .03 |
| Hepth | train / test | 3963 / 305 | 1.26 / 6.80 | **0 → 0** | 1 / 1 | 0 / 0 | 0 / 0 |

**Ba quan sát:**
1. **Dịch chuyển phân phối train → test.** Tỉ lệ repeat của mục tiêu tăng mạnh từ train sang test, vì ego ở test có lịch sử dài hơn. Mô hình sinh được huấn luyện trên một phân phối mà *explore chiếm ưu thế*, nhưng lại bị đánh giá ở nơi *repeat chiếm khoảng một nửa* (UCI). Từ trước đến nay chưa ai báo cáo điều này.
2. **Hepth là bài toán inductive thuần tuý.** Mọi ego ở test là node mới với lịch sử rỗng (0 slot hoạt động). Heuristic dựa trên lịch sử không thể đạt điểm. Mô hình chỉ có thể dựa vào đặc trưng nội dung (word2vec của abstract), nhưng file đặc trưng **không được công bố** (§5).
3. **MMConv xen kẽ lượt người dùng và lượt hệ thống.** Theo `csv2resources.py`: train ≤ T−4, val = T−2, test = T. Slot gần nhất trong lịch sử gần như không dự báo được slot cần đoán (recall .03), nhưng tập node "đã thấy" thì có (repeat .37).

## 3. Kết quả trên test

Các mô hình dưới đây là 100 run vòng 1, protocol `author_compat`, 10 seed. Heuristic có kích thước tập chọn trên validation. **ndcg5_set** là NDCG chỉ tính trên tập dự đoán, tức là phiên bản bảo thủ, không cho heuristic hưởng lợi từ phần ranking dài hơn tập.

### 3.1 UCI

| Phương pháp | NDCG@5 | NDCG@5 (set) | Jaccard | Tỉ trọng NDCG từ repeat | Explore-Recall@5 | Tỉ lệ dự đoán là repeat | Run collapse |
|---|---|---|---|---|---|---|---|
| heuristic recency_frequency (size = slot cuối) | **.338** | **.318** | **.253** | 1.00 | 0 | 1.00 | – |
| heuristic last_slot | .293 | .293 | .253 | 1.00 | 0 | 1.00 | – |
| heuristic ego_pop | .196 | .154 | .122 | 1.00 | 0 | 1.00 | – |
| SimpleDyG no_time | .109 | .109 | .093 | 1.00 | .001 | .93 | 0/10 |
| SimpleDyG full | .104 [.092, .117] | .104 | .087 | .95 | .011 | .80 | 0/10 |
| SimpleDyG same_time | .104 | .104 | .092 | .99 | .002 | .88 | 0/10 |
| GraphMixer | .070 | .043 | .022 | .72 | .060 | .17 | 9/10 |
| TGAT | .049 | .043 | .018 | .67 | .052 | .13 | 10/10 |
| global_pop (k = 3) | .012 | .004 | .004 | .50 | .027 | .27 | collapse |

SimpleDyG full so với heuristic tham chiếu (chọn trên validation), tính theo `ndcg5_set`: **Δ = −.214**, khoảng bootstrap 95% [−.284, −.147], p sau Holm < .001. Trên UCI, **gần như toàn bộ điểm của SimpleDyG đến từ repeat** (tỉ trọng .95–1.00), và nó dự đoán node mới đúng với tỉ lệ khoảng 1%.

### 3.2 ML-10M

| Phương pháp | NDCG@5 | NDCG@5 (set) | Jaccard | Tỉ trọng NDCG từ repeat | Explore-Recall@5 | Run collapse |
|---|---|---|---|---|---|---|
| heuristic repeat_then_pop (k = 1) | **.185** | .132 | .122 | .97 | .066 | – |
| heuristic recency_frequency (k = 1) | .179 | .132 | .122 | 1.00 | 0 | – |
| heuristic edgebank_set | .179 | **.179** | .021 | 1.00 | 0 | – |
| global_pop (k = 1) = tập hằng top-1 | .152 / .148 | .148 | **.140** | .67 | .076 | collapse |
| GraphMixer | .152 | .067 | .063 | .68 | **.098** | 10/10 |
| SimpleDyG no_time | .118 | .118 | .112 | .67 | .048 | 10/10 |
| SimpleDyG same_time | .118 | .118 | .111 | .68 | .047 | 10/10 |
| SimpleDyG full | .099 | .099 | .093 | .56 | .038 | 10/10 |

SimpleDyG so với heuristic tham chiếu, theo `ndcg5_set`:
- full: Δ = −.034, khoảng [−.064, −.005], p sau Holm = .067;
- no_time và same_time: Δ khoảng −.015, không có ý nghĩa.

Dưới giao thức gốc, mô hình **không thua có ý nghĩa** một heuristic chỉ đoán 1 node. Nhưng mọi run SimpleDyG ở đây đều đã collapse. Trên ML-10M, tỉ trọng repeat chỉ .56–.68, vì phần "explore" chính là node phổ biến: Explore-Recall của SimpleDyG (.04–.05) **thấp hơn** của `global_pop` (.076). Đây là lý do H2 được sửa (preregistration §9).

### 3.3 MMConv: chưa có run mô hình, so với số trong paper

| Phương pháp | NDCG@5 | NDCG@5 tác giả | Jaccard | Collapse |
|---|---|---|---|---|
| **Tập hằng top-5** (5 node phổ biến nhất, giống nhau cho mọi ego) | **.241** | .241 | .070 | 100% |
| Tập hằng top-2 | .223 | .222 | .133 | 100% |
| Tập hằng top-1 | .159 | .159 | .157 | 100% |
| heuristic ego_pop (k = 20) | .082 | | .041 | – |
| *Paper:* SimpleDyG full / same_time / no_time | .184 / **.240** / .260 | | .169 / .212 / .237 | ? |

Một tập hằng gồm 5 node phổ biến nhất đạt **đúng mức NDCG@5 mà paper báo cho same_time (.240 ± .031)**. Đây là cùng hiện tượng với ML-10M, nơi .147 của paper trùng với tập hằng top-1. **Tuy vậy, chưa thể kết luận MMConv bị collapse**, vì Jaccard của paper (.17–.24) cao hơn mọi tập hằng (≤ .157). Notebook Phase 0 (`EXPERIMENT="phase0_temporal"`) sẽ trả lời câu hỏi này bằng file dự đoán thật.

### 3.4 Hepth

Mọi heuristic dựa trên lịch sử đều bằng 0, và tập hằng phổ biến chỉ đạt .006, trong khi paper báo SimpleDyG .035 ± .014. Khác với ML-10M và MMConv, **điểm của paper trên Hepth không giải thích được bằng độ phổ biến**. Điểm này đến từ đặc trưng nội dung, vốn không được công bố.

## 4. Tác động lên đề xuất

| Điểm | Điều chỉnh |
|---|---|
| H1 (heuristic ≥ mô hình trên dataset nhiều repeat) | Dữ liệu thăm dò ủng hộ mạnh trên UCI. Trên ML-10M thì chỉ ủng hộ về `ndcg5`, còn về `ndcg5_set` chưa có ý nghĩa. Giữ nguyên H1, kiểm định xác nhận bằng run `corrected` mới |
| H2 | Sửa: bỏ ngưỡng 70%, chỉ giữ so sánh explore-recall với `global_pop` (preregistration §9) |
| Dịch chuyển repeat train → test | Đưa thành một phát hiện của C2, kèm thêm một ablation cho RE-DyG: cổng repeat có nên được hiệu chỉnh theo độ dài lịch sử hay không |
| Hepth | Thêm rủi ro **R7: đặc trưng nội dung không công bố**. Phương án: (a) liên hệ tác giả xin `node_features.npy` hoặc `hepth_ori.csv`; (b) báo Hepth ở dạng không đặc trưng như một điểm cuối của trục novelty; (c) tự dựng lại từ abstract hep-th của KDD Cup 2003 nếu khớp được ID |
| MMConv | Ứng viên mạnh nhất cho phát hiện "điểm số của paper bằng điểm của tập hằng". Ưu tiên chạy `phase0_temporal` |

## 5. Sai khác so với tác giả (đã ghi vào preregistration §7)

1. **Hepth thiếu `node_features.npy`.** Hàm `main.py` của tác giả gọi `np.load(args.node_feat_file)`, nhưng repo không có file này, và cũng không có `hepth_ori.csv` lẫn thư mục abstract cần để dựng lại.
2. **MMConv có split T−4 / T−2 / T.** Runtime cũ giả định T−2 / T−1 / T, nên đã được vá bằng `tools/phase0_runtime_patch.py`, với các assertion chặt khi áp dụng. UCI và ML-10M không đổi hành vi.
3. **Metric của tác giả giữ trùng lặp ở cả ground truth.** Ví dụ MMConv có mục tiêu "132 132 2256". `ndcg5_author` đã được sửa để khớp `utils/Evaluation.py`. Trên UCI và ML-10M không có mục tiêu trùng nên G0 không đổi.

## 6. Việc cần làm tiếp

1. **Chạy notebook Phase 0 trên Kaggle** (GPU T4 x2, Internet bật). Add Input hai file `SimpleDyG_Kaggle_2GPU_Inputs.zip` và `SimpleDyG_Phase0_Data.zip`.
   - Lần 1: `EXPERIMENT="smoke"`, vài phút, để kiểm tra đường chạy với bản vá.
   - Lần 2: `EXPERIMENT="phase0_cost"` (MMConv + Hepth, `corrected`, seed 0).
   - Song song ở notebook thứ hai: `EXPERIMENT="phase0_temporal"` (MMConv same_time + no_time).
   - Tải `simpledyg_phase0_re_eval.zip` về `results/phase0/kaggle/`.
2. **Lấy lại dự đoán vòng 2 và 3** từ Output Kaggle của notebook Completion (`simpledyg_uci_permute/runs/*/test_predictions.jsonl`, `simpledyg_ml_corrected/runs/*/test_predictions.jsonl`), rồi chạy `python -m re_eval.report --runs <thư mục runs>`. Bước này cho số **ML-10M `corrected`** theo RE-Eval, cũng là mốc so sánh chính của Phase 2.
3. **Gửi email cho tác giả** xin file đặc trưng Hepth (rủi ro R7).
4. Khi có chi phí thật, điền lại bảng ngân sách §6.5 của đề xuất.

## 7. Cách chạy lại

```bash
python -m unittest discover -s tests -v
# data-root chứa <dataset>/<chỉ số slot cuối>/*.link_prediction (resources/ của repo tác giả)
python -m re_eval.report --data-root <SimpleDyG>/resources \
    --datasets UCI_13 ML_10M_13 hepth dialog \
    --runs <previous_results>/runs \
    --reference-table <previous_results>/results_per_seed.csv \
    --out results/phase0
python tools/build_phase0_notebook.py <repo tác giả @ fa0dc82>   # dựng lại notebook + data zip
```
