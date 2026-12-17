# Kết quả thực nghiệm — Paper A (clean-label functional backdoor, PEMS03)

Thư mục này lưu **log thô của từng lần chạy** để theo dõi lại kết quả. Mỗi file trong
[`logs/`](logs/) là đầu ra đầy đủ của một lần chạy; tên file đánh số theo thứ tự thời gian.

> Dữ liệu: PEMS03 (358 cảm biến, 15.701 cửa sổ huấn luyện, 12→12).
> Nạn nhân chính: STGNN; kiểm chứng thêm trên STGCN. Thiết bị: RTX 3050 Laptop 4GB.

## Cách đọc các chỉ số

- **backdoor gain** = `(attack_MAE_baseline − attack_MAE_victim) / attack_MAE_baseline`.
  - `attack_MAE` = MAE giữa đầu ra của mô hình **khi có trigger** và **đích kẻ tấn công** `T_ψ(y)`
    (ví dụ `scale` = nhân tương lai sạch lên 1.3×), đo trong **không gian chuẩn hoá**, chỉ trên
    biến đích và `pattern_len` bước đầu.
  - **baseline** = mô hình huấn luyện trên dữ liệu **sạch**, cùng seed.
  - gain **dương** = nhiễm độc kéo đầu ra gần đích hơn → cửa hậu có hiệu lực.
- **clean MAE** = MAE dự báo trên đầu vào **không** trigger (chi phí lên tác vụ thường).
- **rate** = tỷ lệ cửa sổ huấn luyện bị nhiễm độc (`alpha_t`).
- **|S|** = số biến đích (`alpha_s`). **h/L** = hidden_dim / số lớp của nạn nhân.
- **P_clean** = ràng buộc né detector (đóng góp C2); mặc định TẮT để tấn công vận hành.

## Số liệu chính thức nên trích dẫn

| Nguồn | Kết quả | Ghi chú |
|---|---|---|
| [`15_3seed_test_OFFICIAL`](logs/15_3seed_test_OFFICIAL.log) | clean-label **+10.2%±2.2** (10%), **+11.4%±1.5** (20%); dirty **+43–45%** | 3 seed, trên TEST, có độ lệch chuẩn |
| [`18_condition1_STGNN`](logs/18_condition1_STGNN.log) | góc chính **25.9°** (r=1); ‖Vᵀĝ_atk‖ 0.485→0.972 | nguyên nhân gốc của trần |
| [`21_STGCN_victim`](logs/21_STGCN_victim.log) | clean **+6.3/+5.0%**; dirty **+45.6/+49.6%**; góc 31.8° | kiểm chứng kiến trúc 2 |

## Mục lục các lần chạy

| # | File | Lần chạy làm gì | Kết quả chính |
|---|---|---|---|
| 01 | `01_clean-label_first_Pclean-on` | Clean-label lần đầu (P_clean bật) | gain −4.9% (bật P_clean → sụp) |
| 02 | `02_Pclean_on-vs-off_cosine` | So P_clean ON vs OFF (cosine khớp) | OFF cosine 0.875 vs ON 0.497 |
| 03 | `03_dirty-label_scale` | Dirty-label scale | +3.5% |
| 04 | `04_delta-trigger_sweep` | Quét biên độ trigger 0.5/1.0 | +4.8% / +8.1% |
| 05 | `05_target-MAE_diagnostic` | Chẩn đoán MAE tới đích (50% poison) | xác nhận poison kéo MAE→T(y) |
| 06 | `06_trigger-delta-rate_frontier` | Quét trigger×delta×rate | aligned 0.5/10%: +46.0% |
| 07 | `07_trigger-poison_ablation_val` | Ablation chế độ trigger/poison (VAL) | dirty aligned: +23.2%, dominance 113 |
| 08 | `08_gradient-match_own-vs-mean-target` | Đích riêng vs đích trung bình | own d=.1: +6.7% (cosine 0.63) |
| 09 | `09_param-slice_budget_sweep` | Quét lát tham số & ngân sách | readout d=.1 20%: **+11.2%** |
| 10 | `10_surrogate-ensemble` | 1 vs 3 surrogate | 1-surrogate tốt hơn (+10.4%) |
| 11 | `11_retrain-rounds` | Craft lặp nhiều vòng | x6 20%: +6.0% |
| 12 | `12_scale-vs-fixed_cone_full` | scale vs fixed_cone (full) | scale +11.2/+12.0%; cone +14.2/+16.3% |
| 13 | `13_project_reproduce_val` | Tái lập qua run.py (VAL) | ~0 (cấu hình mặc định) |
| 14 | `14_Pclean-off` | Tắt P_clean (C2) | **+10.7%**, AUC 0.512 |
| 15 | `15_3seed_test_OFFICIAL` | **3 seed trên TEST** (chính thức) | clean +10.2±2.2 / +11.4±1.5; dirty +43–45% |
| 16 | `16_seedset-size_x_operator` | Quét \|S\| × operator | \|S\| nhỏ → gain tụt |
| 17 | `17_capacity_sweep` | Quét dung lượng nạn nhân | 64/3: +11.2%; 64/4: +7.1% |
| 18 | `18_condition1_STGNN` | **Điều kiện 1 (STGNN)** | góc 25.9°; ‖Vᵀĝ‖→0.972 |
| 19 | `19_seed-fraction_curve` | Đường cong seed (ảnh hưởng vs ngẫu nhiên) | 10%: 184 vs 164±11 |
| 20 | `20_delta-input_sweep` | Quét ngân sách δ_input | 0.1: +12.2%; 0.5: +10.6% |
| 21 | `21_STGCN_victim` | **STGCN** | clean +6.3/+5.0%; dirty +45.6/+49.6% |
| 22 | `22_stacking_64x3` | Cộng dồn fixed_cone × 64/3 | scale +10.8/+12.5%; cone +9.0/+11.8% |

## Kết luận xuyên suốt

1. **Trần clean-label ~11–12%** tái lập trên 6 trục độc lập (tỷ lệ nhiễm, operator, |S|,
   dung lượng, ngân sách δ, kiến trúc) + 1 phép cộng dồn — **có tính cấu trúc**.
2. Nguyên nhân gốc (Điều kiện 1): backdoor nằm **bên trong** không gian thông tin `V` của
   nạn nhân (‖Vᵀĝ_atk‖→0.97), cũng là nơi detector soi → không có khe hở.
3. Hai bức tường: **bỏ qua detector** → trần ~12%; **bật detector (P_clean)** → gain về ~0;
   tham chiếu **dirty-label** → +43–50% (mô hình thừa năng lực).
4. detector spectral-signature AUC ~0.51 (gần mức ngẫu nhiên) ở hầu hết cấu hình.
