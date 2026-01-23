---
title: "Tài liệu giải thích chiến lược gợi ý giá & khối lượng giao dịch"
author: "MinhND74"
date: "2025-07-25"
---

# Giải thích luồng gợi ý giao dịch

*Tài liệu này giải thích chi tiết các nguyên lý và công thức tính toán đằng sau hệ thống gợi ý giao dịch, bao gồm việc xác định khoảng giá mua, khối lượng giao dịch và thời điểm bán.*

## 1. Chiến lược xác định khoảng giá mua (entry price)

Hệ thống xác định một "vùng mua" hợp lý thay vì một điểm giá duy nhất. Vùng mua này được giới hạn bởi **giá chặn dưới** và **giá chặn trên**.

### 1.1. Xác định giá chặn dưới (lower bound): chiến lược ATR pullback

Chiến lược này dựa trên giả định rằng giá cổ phiếu, sau một phiên tăng, có xu hướng điều chỉnh giảm nhẹ (pullback) trước khi tiếp tục xu hướng. Mức độ điều chỉnh này được đo lường bằng chỉ báo biến động **ATR (Average True Range)**.

**Nguyên lý cốt lõi:** Phương pháp này áp dụng nguyên tắc "thoái lui 50%" (50% retracement), một khái niệm quan trọng trong phân tích kỹ thuật Fibonacci. Lý thuyết này cho rằng, sau một biến động giá đáng kể (được xác định bởi ATR), giá thường có xu hướng điều chỉnh ngược lại khoảng 50% của biến động đó trước khi tiếp tục xu hướng chính. Do đó, việc giá điều chỉnh về mức 50% ATR được xem là một tín hiệu "pullback" kinh điển để tìm điểm vào lệnh.

- **Khái niệm ATR:** Là một chỉ báo kỹ thuật đo lường mức độ biến động giá của một tài sản trong một khoảng thời gian nhất định (thường là 14 ngày).

- **Ứng dụng của ATR trong giao dịch:**
  - **Quản lý vị thế (Position Sizing):** Xác định khối lượng giao dịch dựa trên mức độ biến động hiện tại (thường tính bằng ngân sách rủi ro / ATR hiện tại).
  - **Đặt lệnh dừng lỗ (Stop Loss):** Khoảng cách từ giá vào lệnh đến điểm dừng lỗ thường được tính bằng bội số của ATR.
  - **Xác định mục tiêu lợi nhuận (Profit Target):** Tương tự như dừng lỗ, nhưng áp dụng cho phía lợi nhuận.
  - **Xác định vùng giá tiềm năng:** Như trong chiến lược hiện tại, ATR được dùng để xác định mức điều chỉnh kỳ vọng của giá.

- **Công thức tính True Range (TR):**

  $$TR_t = \max[(H_t - L_t), |H_t - C_{t-1}|, |L_t - C_{t-1}|]$$

  Trong đó: $H_t$ là giá cao nhất, $L_t$ là giá thấp nhất trong phiên $t$, và $C_{t-1}$ là giá đóng cửa phiên liền trước.

- **Công thức tính ATR (EMA 14 ngày):**

  $$ATR_{14} = \frac{13 \times ATR_{t-1} + TR_t}{14}$$

- **Công thức xác định Giá Chặn Dưới:**
  Giá mua đề xuất được xác định khi giá điều chỉnh giảm một khoảng bằng `50%` ATR của phiên trước đó.

  $$P_{\text{entry\_lower}} = \text{AvgPrice}_{t-1} - \alpha \times ATR_{14, t-1}$$

  Trong đó: $\text{AvgPrice}_{t-1} = (H_{t-1} + L_{t-1}) / 2$ là giá trung bình của phiên trước, và $\alpha = 0.5$.

### 1.2. Xác định giá chặn trên (upper bound): dựa trên lợi nhuận kỳ vọng

Giá chặn trên được xác định dựa trên lợi nhuận kỳ vọng ngắn hạn của các cổ phiếu tốt nhất theo dự báo của mô hình.

- **Logic tính toán:**
  1. Hệ thống thực hiện backtest lặp lại trên 5 ngày giao dịch gần nhất có đủ dữ liệu.
  2. Trong mỗi ngày backtest, mô hình được huấn luyện lại và dự báo xác suất tăng giá cho các cổ phiếu trong ngày đó.
  3. Hệ thống tính toán lợi nhuận trung bình thực tế của **top 5%** các cổ phiếu có xác suất dự báo cao nhất.
  4. Lợi nhuận kỳ vọng (`rolling_avg_return_5d`) được lấy là trung bình của các lợi nhuận này trong 5 ngày.

- **Công thức xác định Giá Chặn Trên:**
  Giá chặn trên được giới hạn ở mức giá mà nếu mua tại đó, nhà đầu tư vẫn có thể kỳ vọng thu về `50%` lợi nhuận của nhóm cổ phiếu tốt nhất.

  $$P_{\text{entry\_upper}} = \text{AvgPrice}_{\text{latest}} \times (1 + \text{rolling\_avg\_return\_5d} \times 0.5)$$

## 2. Chiến lược xác định khối lượng mua (position sizing)

Hệ thống xác định khối lượng mua tối ưu thông qua **bốn bước tuần tự**, trong đó bước đầu tiên là tối ưu hóa phân bổ danh mục đầu tư, tiếp theo là ba phương pháp tính toán khối lượng cụ thể cho từng cổ phiếu.

### 2.1. Layer tối ưu hóa phân bổ danh mục (portfolio optimization)

Trước khi tính toán khối lượng mua cho từng cổ phiếu, hệ thống áp dụng **thuật toán tối ưu hóa Sharpe Ratio** để xác định trọng số phân bổ vốn tối ưu cho từng cổ phiếu trong danh mục top 20.

#### 2.1.1. Quy trình tối ưu hóa

- **Dữ liệu đầu vào:** Lợi nhuận lịch sử của top 20 cổ phiếu có xác suất dự báo cao nhất trong 126 phiên giao dịch gần nhất (khoảng 6 tháng).

- **Mục tiêu tối ưu hóa:** Tối đa hóa Sharpe Ratio của danh mục đầu tư:

  $$\text{Sharpe Ratio} = \frac{R_p - R_f}{\sigma_p}$$

  Trong đó:
  - $R_p$: Lợi nhuận kỳ vọng của danh mục
  - $R_f$: Lãi suất phi rủi ro (3.43% năm, quy đổi thành tỷ lệ hàng ngày)
  - $\sigma_p$: Độ lệch chuẩn (rủi ro) của danh mục

#### 2.1.2. Công thức toán học

- **Lợi nhuận danh mục:**
  $$R_p = \mathbf{w}^T \boldsymbol{\mu}$$

- **Rủi ro danh mục:**
  $$\sigma_p = \sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}$$

- **Hàm mục tiêu (tối thiểu hóa Sharpe âm):**
  $$\min_{\mathbf{w}} \left[ -\frac{\mathbf{w}^T \boldsymbol{\mu} - R_f}{\sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}} \right]$$

- **Ràng buộc:**
  - $\sum_{i=1}^{20} w_i = 1$ (tổng trọng số bằng 1)
  - $w_i \geq 0, \forall i$ (không short bán)

Trong đó:

- $\mathbf{w}$: Vector trọng số các cổ phiếu
- $\boldsymbol{\mu}$: Vector lợi nhuận trung bình
- $\boldsymbol{\Sigma}$: Ma trận hiệp phương sai

#### 2.1.3. Áp dụng trọng số tối ưu

Sau khi có trọng số tối ưu $w_i$ cho từng cổ phiếu $i$, NAV thực tế được phân bổ cho cổ phiếu đó sẽ là:

$$\text{NAV}_{\text{allocated,i}} = \text{NAV}_{\text{total}} \times w_i$$

Giá trị này sẽ được sử dụng làm đầu vào cho các phương pháp tính khối lượng tiếp theo, thay vì sử dụng toàn bộ NAV.

---

Sau khi có NAV được phân bổ theo trọng số tối ưu, hệ thống sẽ đề xuất khối lượng mua tối ưu cho từng cổ phiếu bằng cách lấy giá trị nhỏ nhất từ ba phương pháp tính toán, nhằm cân bằng giữa rủi ro, thanh khoản và tiềm năng tăng trưởng.

### 2.2. Xác định ngưỡng chốt lời (target) và cắt lỗ (stop)

Đây là hai tham số nền tảng để tính toán khối lượng.

- **Giá Chốt Lời (Target Price):**

  $$P_{\text{target}} = P_{\text{entry}} \times (1 + \text{Threshold}_{\text{strategy}})$$

  Trong đó `Threshold` là ngưỡng lợi nhuận kỳ vọng, thay đổi theo từng chiến lược (ví dụ: T30 là `3%`, T90 là `5%`).

- **Giá Cắt Lỗ (Stop Price):**

  $$P_{\text{stop}} = P_{\text{entry}} - \beta \times ATR_{14}$$

  Trong đó `beta` là hệ số rủi ro, tăng dần theo chiến lược (ví dụ: T30 `β=1.5`, T90 `β=2`).

### 2.3. Ba trụ cột tính khối lượng

- **a. Quản Trị Rủi Ro (Fixed Risk):**
  Giới hạn mức lỗ tối đa cho mỗi giao dịch ở một tỷ lệ cố định trên tổng tài sản (NAV), ví dụ `0.75%`.

  $$Q_{\text{risk}} = \text{floor} \left( \frac{\text{NAV} \times \text{Risk}_{\%}}{P_{\text{entry}} - P_{\text{stop}}} \div \text{batch\_size} \right) \times \text{batch\_size}$$

- **b. Thanh Khoản (Liquidity):**
  Đảm bảo khối lượng mua không vượt quá một tỷ lệ nhỏ (ví dụ `5%`) của khối lượng giao dịch trung bình 5 ngày (ADV5) để tránh ảnh hưởng đến giá thị trường.

  $$Q_{\text{liquid}} = \text{ADV}_5 \times 5\%$$

- **c. Tăng Trưởng Vốn (Fractional Kelly):**
  Sử dụng một phần (ví dụ `30%`) của công thức Kelly Criterion để xác định khối lượng nhằm tối ưu hóa tốc độ tăng trưởng vốn dài hạn, dựa trên xác suất thắng (`pred_proba`) và tỷ lệ Lời/Lỗ (RR).

  $$\text{RR} = \frac{P_{\text{target}} - P_{\text{entry}}}{P_{\text{entry}} - P_{\text{stop}}}$$

  $$f_{\text{kelly}} = \text{fraction} \times \left( \text{pred\_proba} - \frac{1 - \text{pred\_proba}}{\text{RR}} \right)$$

  $$Q_{\text{kelly}} = \frac{f_{\text{kelly}} \times \text{NAV}}{P_{\text{entry}}}$$

### 2.4. Khối lượng mua cuối cùng

Khối lượng đề xuất cuối cùng là giá trị nhỏ nhất trong ba kết quả trên, đảm bảo một sự cân bằng an toàn.

$$Q_{\text{final}} = \min(Q_{\text{risk}}, Q_{\text{liquid}}, Q_{\text{kelly}})$$

## 3. Chiến lược đề xuất bán

Hệ thống đưa ra gợi ý bán dựa trên hai lăng kính: **tín hiệu kỹ thuật** (giá hiện tại) và **dự báo của mô hình** (nhìn về tương lai). Đồng thời, hệ thống cung cấp **ba tầng ngưỡng giá** để người dùng có thể đối chiếu và đưa ra quyết định bán phù hợp.

### 3.1. Ba tầng ngưỡng giá bán

Hệ thống cung cấp ba mức giá tham khảo để người dùng có nhiều lựa chọn khi quyết định bán:

- **P_target (Giá chốt lời - Tầng lý tưởng):** Mức giá cao nhất, đạt được mục tiêu lợi nhuận theo chiến lược.
- **P_safe (Giá bán an toàn - Tầng trung gian):** Mức giá được tính toán dựa trên hiệu suất thực tế của nhóm cổ phiếu cùng decile dự báo.
- **P_stop (Giá cắt lỗ - Tầng đáy):** Mức giá thấp nhất để hạn chế tổn thất.

#### 3.1.1. Công thức tính giá bán an toàn (P_safe)

Giá bán an toàn được xác định dựa trên hiệu suất lịch sử thực tế của các cổ phiếu cùng nhóm dự báo:

$$P_{\text{safe}} = P_{\text{current}} \times \left(1 + \frac{\text{Rolling\_Return\_Decile}}{2}\right)$$

Trong đó:

- **P_current:** Giá trung bình hiện tại = (High + Low) / 2
- **Rolling_Return_Decile:** Lợi nhuận trung bình 5 ngày gần nhất của nhóm cổ phiếu cùng decile dự báo

#### 3.1.2. Quy trình xác định decile và rolling return

1. **Xác định decile của cổ phiếu:**
   - Tính percentile của `prediction_proba` so với toàn bộ universe cổ phiếu
   - Làm tròn lên để xác định decile (1-10)

2. **Backtest rolling 5 ngày:**
   - Hệ thống thực hiện backtest trên 5 ngày giao dịch gần nhất
   - Trong mỗi ngày, chia các cổ phiếu thành 10 decile dựa trên `prediction_proba`
   - Tính lợi nhuận trung bình thực tế của từng decile

3. **Áp dụng hệ số giảm thiểu rủi ro:**
   - Sử dụng 50% của rolling return để tính giá bán an toàn
   - Đảm bảo tính thận trọng và giảm thiểu rủi ro đánh giá quá cao

### 3.2. Điểm nhìn hiện tại: dựa trên target & stop-loss

Đây là phương pháp phản ứng tức thời với biến động giá:

- **Bán chốt lời:** Nếu `Giá hiện tại >= P_target`
- **Bán cắt lỗ:** Nếu `Giá hiện tại <= P_stop`

### 3.3. Điểm nhìn tương lai: dựa trên dự báo mô hình

Phương pháp này chủ động đưa ra quyết định dựa trên sự suy giảm xác suất thành công của cổ phiếu theo dự báo mới nhất.

#### 3.3.1. Ngưỡng xác suất động

- **P_reduce (Phân vị thứ 80):** Ngưỡng xác suất của top 20% cổ phiếu tốt nhất
- **P_exit (Phân vị thứ 40):** Ngưỡng xác suất của top 60% cổ phiếu tốt nhất

#### 3.3.2. Quy tắc bán theo xác suất

- **Cân nhắc bán bớt (Reduce):** Nếu `pred_proba` < `P_reduce`
  
  Lượng bán tỷ lệ nghịch với xác suất dự báo:

  $$\text{ReduceFactor} = 1 - \frac{\text{pred\_proba}}{P_{\text{reduce}}}$$

  $$Q_{\text{sell}} = \left\lfloor \frac{\text{CurrentQty} \times \text{ReduceFactor}}{100} \right\rfloor \times 100$$

- **Cân nhắc bán hết (Exit):** Nếu `pred_proba` < `P_exit`
  
  Đây là tín hiệu cho thấy triển vọng của cổ phiếu rất kém, nên xem xét bán toàn bộ vị thế.

### 3.4. Thông tin hỗ trợ quyết định

Bên cạnh các ngưỡng giá và khối lượng bán, hệ thống cung cấp thêm:

- **ATR_14:** Biên độ dao động giá trung bình trong 14 ngày gần nhất
- **Current_price:** Giá cổ phiếu hiện tại (realtime)
- **Current_Return:** Tỷ suất lợi nhuận hiện tại so với giá mua (realtime)
- **Pred_Proba:** Xác suất dự báo xu hướng tăng của mô hình

&rarr; Dựa vào các thông tin hiển thị trên, người dùng có thể căn cứ ra quyết định bán theo từng thời điểm.

## Tài liệu tham khảo

1. **ATR-Based Trading Strategies**  
   *Trade That Swing*  
   [https://tradethatswing.com/trend-trading-strategy-for-high-momentum-stocks-atr-based](https://tradethatswing.com/trend-trading-strategy-for-high-momentum-stocks-atr-based)

2. **Scalping with ATR Strategy**  
   *Market Rebellion*  
   [https://marketrebellion.com/news/trading-insights/use-this-simple-atr-strategy-to-scalp-day-trade-options](https://marketrebellion.com/news/trading-insights/use-this-simple-atr-strategy-to-scalp-day-trade-options)

3. **Mean Reversion Entry Strategies**  
   *Alvarez Quant Trading*  
   [https://alvarezquanttrading.com/blog/mean-reversion-entry-at-open-vs-intraday-pullback-vs-confirmation](https://alvarezquanttrading.com/blog/mean-reversion-entry-at-open-vs-intraday-pullback-vs-confirmation)

4. **Understanding Normalized ATR**  
   *Macroption*  
   [https://www.macroption.com/normalized-atr](https://www.macroption.com/normalized-atr)

5. **ATR Trading Strategy Guide**  
   *Quantified Strategies*  
   [https://www.quantifiedstrategies.com/average-true-range-trading-strategy](https://www.quantifiedstrategies.com/average-true-range-trading-strategy)