# skipcorr-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **token bị bỏ qua trong sparse attention không phải
mẫu ngẫu nhiên — vậy một token hiệu chỉnh dựng chỉ từ ngưỡng cắt sửa
được bao nhiêu, và khi nào nó làm hại hơn không sửa?**

Lấy cảm hứng từ abstract của *Skipped Tokens Are Not a Random Sample:
A One-Token Correction for Sparse Attention* (Vahid Jebraeeli,
arXiv:2612.38347, nộp 23/12/2026). Lab này chỉ đọc abstract, **không
tái lập** thí nghiệm sách dài/4 mô hình tới 8B của tác giả (khẳng định
của tác giả: 256 token + token hiệu chỉnh gần dense hơn 1.024 token
không có nó; accuracy gán nhãn 67% → 74% ngang dense; nhanh 1,1–1,7× ở
context 32k–64k, đổi lại tốn bộ nhớ chỉ mục). Mọi số dưới đây là của
mô hình tự hình thức hoá trong repo này.

## Mô hình

- `n` token, trọng số hữu tỉ `w_i > 0` (hiểu là `exp(score)`), giá trị
  `v_i ∈ [0,1]`. Đầu ra dense `O = Σ w_i v_i / Σ w_i`. Decoder đọc
  top-`k` theo trọng số; `m = n − k` token còn lại bị bỏ qua. Decoder
  biết token đã đọc, số `m`, và ngưỡng cắt `τ` = trọng số yếu nhất đã
  đọc, nên mọi trọng số bị bỏ qua đều `≤ τ`: phần đuôi bị **cắt cụt
  theo score**, không phải mẫu ngẫu nhiên.
- Token hiệu chỉnh là cặp `(Ŵ, v̂)` gắn thêm vào tập đã đọc:
  đầu ra `(S_K + Ŵ·v̂)/(W_K + Ŵ)`. Các ước lượng so sánh: `none`
  (chuẩn hoá lại trên top-k), `half_prior` (`Ŵ = mτ/2`, `v̂ = 1/2` —
  đuôi đều dưới ngưỡng, giá trị prior), `full_prior` (`Ŵ = mτ`),
  `quarter_prior`, `meanw_prior` (`Ŵ = m·mean(w_K)` — giả định đuôi
  giống phần đã đọc, tức bỏ qua selection bias), `unw_kept`
  (`v̂` = trung bình không trọng số của giá trị đã đọc), `weakest`
  (`v̂` = giá trị token yếu nhất đã đọc), `keptmean`
  (`v̂` = đầu ra top-k), token đuôi ngẫu nhiên (kỳ vọng exact, có/không
  nhân `m`), và các oracle từng phần (`w_oracle_prior`,
  `half_v_oracle`, `oracle`) chỉ để tách lỗi trọng số khỏi lỗi giá trị.
- Census exact: mọi gán trọng số (qua đa tập + hệ số đa thức, hợp lệ
  vì giá trị gán độc lập với thứ hạng; đã đối chiếu brute-force) × mọi
  gán giá trị nhị phân. Thêm: chế độ tương quan score–giá trị, hình
  dạng phân phối trọng số, hiệu chuẩn hệ số `c` trong `Ŵ = c·mτ`, chất
  lượng chọn token (exact/near-miss/page/ngẫu nhiên), minimax từ thông
  tin decoder thấy được, hoà tại ngưỡng, ngưỡng cũ (stale), giá trị
  one-hot nhiều chủ đề.

## Phát hiện chính (exact)

- **Giá trị ước lượng bằng đầu ra top-k thì token hiệu chỉnh vô tác
  dụng, với mọi Ŵ** (định lý, kiểm chứng vét cạn): gắn thêm một token
  có giá trị đúng bằng trung bình hiện tại không đổi trung bình. Hệ
  quả: hiệu chỉnh chỉ có tác dụng qua độ lệch của `v̂` khỏi đầu ra
  top-k — ước lượng giá trị "an toàn kiểu giống phần đã đọc" tự triệt
  tiêu chính nó.
- **Lỗi giá trị áp đảo lỗi trọng số**: census n=8, k=2, trọng số
  {1,2,4} (1.679.616 ca): `none` sai 0,2035; `half_prior` 0,1096;
  biết đúng trọng số đuôi mà giá trị vẫn prior chỉ xuống 0,1076; biết
  đúng giá trị đuôi mà trọng số vẫn `mτ/2` xuống 0,0188. Ước lượng
  trọng số dưới ngưỡng đã gần như đủ tốt; phần khó là giá trị đuôi.
- **Mẫu ngẫu nhiên của đuôi tệ hơn không sửa**: lấy một token bị bỏ
  qua ngẫu nhiên nhân trọng số lên `m` lần sai 0,2364 > `none` 0,2035,
  tệ hơn `none` ở 1.058.414/1.679.616 ca; không nhân thì 0,1570.
  `weakest` còn tệ hơn (0,2927). Bỏ qua selection bias kiểu
  `meanw_prior` (0,1184) thua `half_prior` (0,1096) nhưng vẫn hơn
  `none` — selection bias ở trọng số là lỗi hạng hai, ở giá trị mới là
  hạng nhất.
- **Hiệu chỉnh vẫn làm hại ở một thiểu số thấy rõ**: `half_prior` tệ
  hơn `none` ở 155.390/1.679.616 ca (9,25%) và bắn quá đích (overshoot
  qua đầu ra dense) ở 421.794 ca (25,11%), dù trung bình giảm gần một
  nửa. Nó thắng `none` ở 804.194 ca (47,88%) — phần còn lại hoà hoặc
  thua; lợi ích trung bình đến từ độ lớn, không phải tần suất thắng.
- **Đọc thêm token vs hiệu chỉnh có điểm giao theo tỉ lệ k/n**:
  census n=12, `half(k)` thắng `none(k+1)` về trung bình ở mọi k thử
  (k=1: 0,1178 so 0,2304; k=6: 0,0525 so 0,0555) nhưng tỉ lệ thắng
  từng ca tụt dưới 1/2 ở k=6 (47,54%). So `none(2k)`: hiệu chỉnh thắng
  trung bình ở k=1, 2 (0,1029 so 0,1208) và thua từ k=3
  (0,0882 so 0,0715; k=4: 0,0746 so 0,0428), dù vẫn thắng từng ca
  40,30%/27,32%. "256 + 1 thắng 1.024" chỉ đúng ở vùng k/n đủ nhỏ
  trong mô hình này.
- **Tương quan score–giá trị đổi dấu tối ưu**: giá trị giảm theo hạng
  (rank_linear) `half_prior` 0,0291 so `none` 0,2517, nhưng
  `unw_kept` 0,2501 gần như không sửa được gì (giá trị đã đọc là phần
  cực đoan nhất); giá trị tăng theo hạng (rank_rev) thì `full_prior`
  0,0266 thắng `half_prior` 0,0676 — chiều tương quan lật hệ số `c`
  tối ưu. Giá trị hằng số: `none` exact, `half_prior` tự gây sai
  0,2921, chỉ `unw_kept` khôi phục exact. Không ước lượng giá trị nào
  thắng mọi chế độ.
- **Hình dạng phân phối phá hiệu chuẩn cố định**: n=16, k=4, đuôi
  cliff (khối lượng đuôi ≈ 0 nhưng τ cao, tỉ số `W_T/(mτ)` = 0,0156):
  `half_prior` sai 0,2214 so `none` 0,0224 — thảm hoạ gấp mười; hình
  học r=1/2 cũng làm hại (0,1131 so 0,0167). Ngược lại uniform/spike
  (tỉ số = 1) hệ số tối ưu trên lưới c là 2 và 11/8 — **c > 1 bù cho
  lệch giá trị prior**, nên c tối ưu không đọc được như "tỉ lệ khối
  lượng đuôi" thuần tuý. Hiệu chuẩn c trên census ba họ trọng số
  {1,2,3}/{1,2,4}/{1,3,9} cho c tối ưu 9/16, 1/2, 3/8 và chuyển giao
  chéo chỉ mất mát nhỏ (tệ nhất 0,1173 so 0,1130 khi mang c=3/8 sang
  họ {1,2,3}).
- **Chọn token kém + hiệu chỉnh thắng chọn exact không hiệu chỉnh**
  (census vị trí n=6, k=2): exact 0,1781, near-miss swap 0,2060, page
  (block 2) 0,2134, ngẫu nhiên 0,2560; gắn hiệu chỉnh: exact 0,1102,
  swap 0,1336, page 0,1390 — page + hiệu chỉnh vẫn thắng exact trần.
  Nhưng đọc gấp đôi exact (0,0653) thắng exact + hiệu chỉnh ở tỉ lệ
  k/n này, khớp điểm giao ở bảng ngân sách.
- **Thông tin decoder thấy được, một mình nó, bảo đảm rất yếu**:
  khoảng đầu ra khả thi từ (đã đọc, m, τ) rộng trung bình 0,7367
  (max 0,75). `full_prior` đúng là trung điểm khoảng (định lý) nên
  minimax: worst-case trung bình 0,3684, max 0,3750; `half_prior`
  đánh đổi worst-case (0,4087/0,45) lấy trung bình tốt hơn
  (0,1096 so 0,1171). Mọi bảo đảm mạnh hơn phải đến từ giả định phân
  phối (kiểu Gaussian dưới ngưỡng của bài báo), không từ ngưỡng cắt
  đơn thuần.
- **Hoà tại ngưỡng dịch tối ưu về phía full**: điều kiện theo số token
  đuôi hoà đúng τ, `half` thắng `full` khi 0 hoà (0,0936 so 0,1108)
  và thua từ 3 hoà trở lên (6 hoà: 0,1179 so 0,1000) — hoà nghĩa là
  khối lượng đuôi thật gần trần `mτ`. Ngưỡng stale: ước lượng τ lệch
  hệ số 1/4 → sai 0,1437, lệch 4× → 0,1317; ước lượng thừa làm hại ở
  nhiều ca hơn (287.386 so 72.786 ca tệ hơn `none`) dù trung bình nhẹ
  hơn — bất đối xứng theo chiều lệch.
- **Giá trị nhiều chủ đề**: one-hot 3 chủ đề, n=6, k=2, lỗi L1:
  `none` 0,4957, `half_prior` (prior đều) 0,3138, `half_unw` (tần suất
  chủ đề đã đọc) 0,4902 — tần suất đã đọc gần như vô ích vì nó là mẫu
  bị cắt theo score, đúng cảnh báo của bài báo ở dạng mạnh nhất.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 tests
python3 -m benchmarks.run_benchmarks    # 10 bảng exact, ~29 giây
```

Thư viện chuẩn thuần, Python 3.10+.

## English summary

Exact (Fraction, no Monte Carlo) toy model of one-token correction for
sparse top-k attention, inspired by the abstract of arXiv:2612.38347
(not a reproduction of its long-book experiments). Findings: a
correction token whose value equals the top-k output is a no-op for any
weight; value error dominates weight error (oracle tail weight barely
helps, 0.1096 → 0.1076, oracle tail value drops error to 0.0188); a
random skipped token scaled up is worse than no correction; correction
still hurts on 9.25% of census instances and overshoots on 25.11%;
correction vs reading twice as many tokens crosses over with k/n;
score–value correlation flips the optimal calibration constant, and
c > 1 can compensate prior-value bias; a cliff-shaped tail makes the
fixed correction catastrophic; page selection + correction beats exact
selection without it in the toy census; from decoder-visible info
alone the feasible-output interval is 0.7367 wide on average, with
full_prior as its minimax midpoint.
