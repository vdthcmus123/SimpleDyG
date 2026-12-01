# Pre-registration: Repeat, Explore, or Collapse? (Phase 0, version 1.0)

> Ngày khoá: 05/11/2026. Mọi thay đổi sau ngày này phải ghi vào §9 (nhật ký sửa đổi), kèm lý do và commit.
> Liên quan: `reports/DE_XUAT_HUONG_NGHIEN_CUU.md` (đề xuất) và `reports/PHASE0_BAO_CAO.md` (kết quả Phase 0).

## 1. Phạm vi dữ liệu đã nhìn thấy trước khi đăng ký (minh bạch)

Trước khi viết bản này, nhóm **đã xem** test của các nguồn sau:
- UCI và ML-10M: 100 run vòng 1 (protocol `author_compat`: SimpleDyG full/same_time/no_time, TGAT, GraphMixer; mỗi cấu hình 10 seed).
- Bảng tóm tắt vòng 2 (UCI `per_ego_permute`) và vòng 3 (ML-10M `corrected`).
- Mọi heuristic của RE-Eval trên test của UCI, ML-10M, Hepth và MMConv (`results/phase0/`).

→ Các kết quả trên được xếp loại **thăm dò (exploratory)**. Chúng *không* được dùng để kiểm định xác nhận H1–H5. Kiểm định xác nhận chỉ áp dụng cho các run **huấn luyện sau ngày khoá**, gồm SimpleDyG `corrected`, RAG4DyG, TopDyG/Mi-Learning, RE-Fuse, RE-DyG và các dataset mới.

## 2. Giao thức đánh giá (cố định)

- **Nguồn chỉ số:** mã `re_eval/` (v0.1.0) với 22 unit test. Kiểm tra G0 khớp 304/304 số đã báo trước đây, sai khác < 1e-9.
- **Mục tiêu:** bỏ ego khỏi tập mục tiêu và khử trùng lặp. Truy vấn có mục tiêu rỗng bị loại.
- **Chỉ số chính:** NDCG@5 tính trên ranking đã khử trùng lặp (`ndcg5`).
- **Chỉ số chính bảo thủ:** `ndcg5_set`, chỉ tính các node nằm trong tập dự đoán. Khi so mô hình sinh với heuristic hoặc baseline xếp hạng, **phải báo cả hai**; kết luận "A thắng B" chỉ được đưa ra nếu A thắng trên **cả hai**.
- **Chỉ số phụ:** Jaccard (trên tập dự đoán), `ndcg5_rep_share`, `rep_recall5`, `exp_recall5` (chỉ tính dự đoán node mới), `pred_repeat_ratio5`, `abs_size_error`, collapse (`mode_share`, coverage@5, Gini@5).
- **Chỉ số đối chiếu với paper:** `ndcg5_author`. Chỉ số này giữ trùng lặp ở cả dự đoán và ground truth, đúng như `utils/Evaluation.py` của tác giả. Nó không dùng để kết luận.
- **Collapse:** `mode_share ≥ 0.7`, giữ nguyên ngưỡng của các vòng trước. Có báo cáo thêm độ nhạy ở 0.5 và 0.9.
- **Chọn kích thước tập của heuristic:** chọn trên **validation Jaccard**, trong lưới {natural/last, 1, 2, 3, 5, 10, 20}.
- **Chọn heuristic tham chiếu cho mỗi dataset:** heuristic có **validation NDCG@5** cao nhất.
- **Chọn siêu tham số mô hình:** chỉ trên validation, dùng lưới cố định ở §5. Không được chọn bất cứ thứ gì dựa trên test.

## 3. Thống kê (cố định)

- **Seed:** 5 seed (0–4) cho mọi cấu hình, 10 seed (0–9) cho UCI.
- **So mô hình với heuristic:**
  1. Hiệu số theo seed so với hằng số heuristic, dùng CI 95% theo phân phối t.
  2. Bootstrap theo truy vấn (10.000 lần lặp) trên điểm trung bình qua seed của từng truy vấn.
  3. Hiệu chỉnh Holm trong từng cặp (dataset, chỉ số).
- **So hai mô hình:** ghép cặp theo seed (cùng seed, cùng split), dùng CI 95% theo t, sign test và Cohen's d_z.
- **Mức ý nghĩa:** α = 0.05 hai phía, sau hiệu chỉnh Holm. Mọi kết luận đều kèm effect size.
- **Tổng hợp nhiều dataset:** Friedman + Nemenyi, chỉ khi có ≥ 6 dataset.

## 4. Giả thuyết xác nhận

| # | Phát biểu | Kiểm định | Bác bỏ nếu |
|---|---|---|---|
| H1 | Trên dataset có `target_repeat_ratio_micro` của test ≥ 0.5, heuristic tham chiếu ≥ SimpleDyG (`corrected`) và RAG4DyG về `ndcg5` **và** `ndcg5_set` | bootstrap + Holm | mô hình > heuristic có ý nghĩa trên cả hai chỉ số |
| H2 (sửa ở bản 1.0, xem §9) | Explore-Recall@5 của SimpleDyG / RAG4DyG **không vượt** `global_pop` (kích thước chọn trên val) có ý nghĩa thống kê trên ≥ 1/2 số dataset có phần explore | bootstrap + Holm | mô hình > `global_pop` có ý nghĩa trên > 1/2 số dataset đó |
| H3 | Logit adjustment (τ = 1) ở đầu explore làm `mode_share` < 0.7 trên mọi run mà backbone bị collapse | đếm run, sign test ghép cặp | ≥ 1/2 run vẫn collapse |
| H4 | RE-DyG ≥ max(heuristic tham chiếu, SimpleDyG) về `ndcg5_set` trên ≥ 5/7 dataset, **và** RE-DyG > RE-Fuse có ý nghĩa trên ≥ 4/7 dataset | ghép cặp seed + bootstrap | không đạt một trong hai vế |
| H5 (phân tích) | Sau khi có đầu repeat, chênh lệch `full − per_ego_permute` chỉ có ý nghĩa trên dataset có `target_repeat_ratio_micro` < 0.3 | ghép cặp seed | báo cáo dù kết quả theo hướng nào |

## 5. Lưới siêu tham số (cố định trước Phase 3)

- **RE-DyG:**
  - τ ∈ {0, 0.5, 1, 1.5}
  - λ_gate ∈ {0, 0.1, 0.5}
  - đầu kích thước tập ∈ {tắt, bật}
  - backbone giữ cấu hình tác giả (`SPECS` trong `tools/phase0_runtime_patch.py`)
- **RE-Fuse:** λ ∈ {0, 0.1, …, 1.0}.
- **Ngân sách:** mỗi cấu hình tối đa 100 epoch, patience 10. Riêng ML-10M patience 20, giống vòng 3.

## 6. Quy tắc dừng / chuyển hướng (từ đề xuất §7)

- **G2:** nếu H1 và H2 đều không được ủng hộ trên dataset mới, đổi thông điệp bài (phương án R2).
- **G3:** nếu vế hai của H4 sai, **không** tinh chỉnh thêm trên test; chuyển sang phương án A'.

## 7. Sai khác đã biết so với tác giả (sẽ báo trong bài)

1. **Hepth:** `node_features.npy` (word2vec của abstract) không có trong repo công khai, nên Hepth chạy ở dạng không đặc trưng.
2. **ML-10M:** dùng protocol `corrected` (che padding trong loss, attention mask, dừng ở `<|endofpre|>`).
3. **MMConv:** split theo `csv2resources.py` (train ≤ T−4, val = T−2, test = T). Runtime được vá cho đúng.

## 8. Dữ liệu và mã

- **Repo tác giả:** commit `fa0dc82`. Dữ liệu Hepth/MMConv nằm trong `notebooks/SimpleDyG_Phase0_Data.zip` (có SHA-256).
- **Runtime Phase 0:** SHA `69d2873d…`, tức runtime gốc `e6e61428…` cộng bản vá `tools/phase0_runtime_patch.py`.

## 9. Nhật ký sửa đổi

| Ngày | Mục | Thay đổi | Lý do |
|---|---|---|---|
| 05/11/2026 | H2 | Bỏ vế "> 70% NDCG đến từ repeat" của bản đề xuất; chỉ giữ vế explore-recall so với `global_pop` | Dữ liệu thăm dò (ML-10M, `author_compat`) cho `ndcg5_rep_share` = .56–.68: khi mô hình sụp về node phổ biến, một phần điểm đến từ node *mới nhưng phổ biến*. Ngưỡng 70% vì vậy không đo đúng điều giả thuyết muốn nói. `ndcg5_rep_share` vẫn được báo cáo như chỉ số mô tả |
