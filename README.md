# 🎧 Lọc Nhiễu Âm Thanh
### Adaptive Blind Audio Denoising – Ứng dụng web lọc nhiễu âm thanh (xử lý số tín hiệu âm thanh)

[![Mở ứng dụng trên Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://locnhieu-3ocuedmt225jqfhyrmt9y7.streamlit.app/)

👉 **Dùng thử ngay:** <https://locnhieu-3ocuedmt225jqfhyrmt9y7.streamlit.app/>

Ứng dụng nhận một đoạn âm thanh thu ngoài thực tế (tải file hoặc ghi âm trực tiếp trên trình duyệt) rồi **tự động
loại bỏ nhiễu** mà **không cần biết trước nhiễu là gì**. Ứng dụng cũng không cần đoạn im lặng ở đầu file để "học"
nhiễu. Kết quả được đánh giá bằng chỉ số định lượng và minh họa bằng dạng sóng, phổ công suất và spectrogram.

---

## 1. Bài toán

Tín hiệu thu được tại micro được mô hình hóa theo **mô hình nhiễu cộng**:

$$y(n) = x(n) + d(n)$$

Trong đó $x(n)$ là giọng nói sạch, $d(n)$ là nhiễu và $y(n)$ là tín hiệu quan sát được. Biến đổi Fourier thời
gian ngắn (STFT) với khung $l$ và bin tần số $k$ cho:

$$Y(k,l) = X(k,l) + D(k,l)$$

Mục tiêu là tìm hàm khuếch đại $G(k,l) \in [0,1]$ sao cho $\hat X(k,l) = G(k,l)\,Y(k,l)$ gần với $X(k,l)$ nhất,
sau đó biến đổi ngược ISTFT (ghép khung Overlap-Add) để thu lại $\hat x(n)$.

Khó khăn của bài toán **"blind" (mù)** là $d(n)$ không biết trước, không dừng (mức ồn thay đổi theo thời gian) và
có thể xuất hiện ngay từ đầu file cùng lúc với giọng nói.

Ứng dụng xử lý 5 nhóm nhiễu điển hình:

| Loại nhiễu | Ví dụ | Đặc điểm phổ | Phương pháp xử lý |
|---|---|---|---|
| Nhiễu băng rộng, thay đổi chậm | Xe cộ, quạt, máy lạnh, ồn nền | Trải rộng trên nhiều tần số | Trừ phổ thích nghi + Wiener |
| Nhiễu băng hẹp (tonal) | Ù điện 50/60 Hz, tiếng vo vo của quạt | Các vạch phổ nhọn cố định | Lọc đa khe (notch) tự dò |
| Nhiễu ngoài dải thoại | Tiếng ầm tần số thấp, tiếng xì tần số cao | Nằm ngoài 300–3400 Hz | Lọc thông dải |
| Sự kiện tông ngắn | Còi xe, chuông, tiếng bíp | Vạch phổ đứng yên, chỉ kéo dài vài trăm ms | Dò & triệt sự kiện tông |
| Giọng người khác | Người bên cạnh nói chen vào | Cũng là tiếng nói, nhưng cao độ khác | Lọc lược theo cao độ |

---

## 2. Ước lượng nhiễu động – MCRA kết hợp Minimum Statistics

Đây là phần cốt lõi, giúp ứng dụng hoạt động được với nhiễu ngẫu nhiên không biết trước. Thay vì lấy vài trăm
mili-giây đầu file làm "mẫu nhiễu", phổ nhiễu $\hat\lambda_d(k,l)$ được **cập nhật liên tục trên từng bin tần số**.
Phương pháp dựa trên một nhận xét: giọng nói luôn có những quãng ngắt, nên trong một cửa sổ khoảng 1 giây, giá
trị nhỏ nhất của phổ tại mỗi tần số chủ yếu là năng lượng nhiễu.

**Bước 1 – Làm mượt phổ** theo tần số (cửa sổ 3 bin, ký hiệu $\mathcal{S}_f$) và theo thời gian:

$$S(k,l) = \alpha_s\,S(k,l-1) + (1-\alpha_s)\,\mathcal{S}_f\{|Y(k,l)|^2\}, \qquad \alpha_s = 0{,}8$$

**Bước 2 – Theo dõi cực tiểu** (Minimum Statistics, Martin 2001) trong cửa sổ trượt khoảng 0,8 s:

$$S_{min}(k,l) = \min_{l' \in [l-L/2,\ l+L/2]} S(k,l')$$

**Bước 3 – Xác suất có tiếng nói** (Cohen 2002). Tại bin $(k,l)$ coi là có tiếng nói khi phổ vượt xa mức cực tiểu:

$$I(k,l) = \begin{cases}1 & S/S_{min} > \delta\\ 0 & \text{ngược lại}\end{cases}, \qquad p(k,l) = \alpha_p\,p(k,l-1) + (1-\alpha_p)\,I(k,l)$$

**Bước 4 – Cập nhật phổ nhiễu đệ quy** với hệ số thay đổi theo xác suất có tiếng nói:

$$\tilde\alpha_d = \alpha_d + (1-\alpha_d)\,p(k,l), \qquad \hat\lambda_d(k,l) = \tilde\alpha_d\,\hat\lambda_d(k,l-1) + (1-\tilde\alpha_d)\,|Y(k,l)|^2$$

Khi đang có tiếng nói ($p \to 1$), phổ nhiễu gần như "đóng băng" và không bị giọng nói làm sai lệch. Khi chỉ có nhiễu
($p \to 0$), phổ nhiễu được cập nhật nhanh theo môi trường.

**Bước 5 – Bù độ lệch:** kẹp $1{,}2\,S_{min} \le \hat\lambda_d \le 1{,}6\,S_{min}$.
- Chặn dưới giúp bám theo khi nhiễu tăng dần trong lúc người nói nói liên tục.
- Chặn trên tránh trường hợp giọng nói nhỏ bị "nuốt" vào phổ nhiễu.

**Bước 6 – Tinh chỉnh offline 2 lượt.** Ứng dụng xử lý cả file một lúc (không cần thời gian thực), nên có thể
dùng cả các khung **tương lai**. Mỗi lượt đánh dấu ô có tiếng nói khi SNR hậu nghiệm
$\gamma = |Y|^2/\hat\lambda_d > 4$, rồi ước lượng lại phổ nhiễu chỉ từ các ô **không** có tiếng nói:

$$\hat\lambda_d'(k,l) = \frac{\sum_{l'} w(k,l')\,|Y(k,l')|^2\,g(l-l')}{\sum_{l'} w(k,l')\,g(l-l')}, \qquad w = (1-\text{speech})^2,\quad g:\ \text{Gauss}, \ \sigma = 0{,}5\ \text{s}$$

Ở vùng có quá ít ô không tiếng nói thì giữ lại ước lượng MCRA. Cách làm này bám nhiễu thay đổi nhanh (xe chạy
qua, gió) tốt hơn hẳn: trên bộ thử với giọng tiếng Việt, mức cải thiện SI-SDR trung bình tăng từ +3,6 dB lên
+4,75 dB, riêng nhiễu có mức ồn dao động tăng từ +1,7 dB lên +6 dB.

---

## 3. Trừ phổ Berouti + hậu lọc Wiener

**Trừ phổ công suất có hệ số trừ dư và sàn phổ** (Berouti, 1979):

$$\hat S_{ss}(k,l) = \max\!\left(|Y(k,l)|^2 - \alpha(l)\,\hat\lambda_d(k,l),\ \ \beta\,\hat\lambda_d(k,l)\right)$$

Hệ số trừ $\alpha$ thay đổi theo SNR của từng khung: khung ồn nhiều thì trừ mạnh, khung có giọng to thì trừ nhẹ.

$$\alpha(l) = \max\!\left(1,\ \alpha_0 - \tfrac{3}{20}\,\mathrm{SNR}_{seg}(l)\right), \qquad \mathrm{SNR}_{seg} \in [-5, 20]\ \text{dB}$$

Sàn phổ $\beta$ giữ lại một lượng nhiễu nền rất nhỏ, tránh tạo các "lỗ" trên phổ.

**Hậu lọc Wiener với ước lượng SNR tiên nghiệm kiểu decision-directed** (Ephraim–Malah):

$$\xi(k,l) = a\,\frac{|\hat X(k,l-1)|^2}{\hat\lambda_d(k,l)} + (1-a)\,\frac{\hat S_{ss}(k,l)}{\hat\lambda_d(k,l)}, \qquad G(k,l) = \max\!\left(\frac{\xi}{1+\xi},\ G_{min}\right)$$

Việc làm mượt $\xi$ theo thời gian (hệ số $a$) triệt tiêu **musical noise**: tiếng "lục bục, rít" do các đỉnh phổ
dư ngẫu nhiên, là nhược điểm kinh điển của phép trừ phổ thuần túy. $G_{min}$ giới hạn độ suy giảm tối đa để giọng
nói không bị méo.

---

## 4. Lọc thông dải thoại 300–3400 Hz

Năng lượng và độ rõ của tiếng nói tập trung trong dải 300–3400 Hz (dải thoại điện thoại chuẩn). Bộ lọc
**Butterworth bậc 4** được thiết kế dạng các khâu bậc 2 (SOS) để ổn định số học, và được áp dụng **hai chiều**
(`sosfiltfilt`):

$$|H_{tổng}(e^{j\omega})| = |H(e^{j\omega})|^2, \qquad \angle H_{tổng}(e^{j\omega}) = 0$$

Lọc hai chiều cho **pha bằng 0**, nên không gây trễ nhóm hay méo dạng sóng. Bậc lọc hiệu dụng tăng gấp đôi, làm
dốc hơn dải chuyển tiếp.

---

## 5. Lọc đa khe tự dò đỉnh ù (Adaptive Notch)

Nhiễu ù điện là tổng các sin tại tần số cơ bản $f_0 = 50$ Hz (Việt Nam, châu Âu) hoặc $60$ Hz (Mỹ) và các hài $k f_0$:

$$d_{hum}(n) = \sum_{k=1}^{K} A_k \sin\!\left(2\pi k f_0 n / f_s + \varphi_k\right)$$

**Thuật toán dò tự động:**
1. Tính **phổ trung vị theo thời gian** với độ phân giải 1–2 Hz. Giọng nói thay đổi liên tục nên bị phép trung vị
   loại bỏ, còn các tông cố định vẫn nổi rõ.
2. Với mỗi họ $f_0 \in \{50, 60\}$ Hz, đo **độ nổi** của từng hài so với nền phổ xung quanh (±4–20 Hz). Họ nào có
   nhiều hài vượt ngưỡng (mặc định 10 dB) hơn thì được chọn.
3. Tìm thêm các **tông cố định khác**, ví dụ tần số cánh quạt.
4. Kiểm tra **tính bền vững**: đỉnh phải xuất hiện trong phần lớn các khung thời gian. Nhờ vậy không cắt nhầm hài
   của giọng nói, vốn thay đổi theo cao độ.
5. Nội suy parabol quanh đỉnh để xác định tần số chính xác hơn độ phân giải của một bin.

Mỗi đỉnh được cắt bằng một bộ lọc khe IIR bậc 2:

$$H(z) = \frac{1 - 2\cos\omega_0\,z^{-1} + z^{-2}}{1 - 2r\cos\omega_0\,z^{-1} + r^2 z^{-2}}, \qquad \omega_0 = \frac{2\pi f_c}{f_s}$$

Bộ lọc dùng hệ số phẩm chất $Q = f_c / \Delta f$ với băng thông khe $\Delta f \approx 4$ Hz, nên chỉ loại bỏ đúng
vạch nhiễu và hầu như không ảnh hưởng tới tiếng nói xung quanh.

---

## 6. Triệt tiếng còi xe / chuông / bíp (sự kiện tông ngắn)

Còi xe đến rồi đi trong vài trăm mili-giây, nhanh hơn cửa sổ ~0,8 s của bộ ước lượng nhiễu nền, nên khâu trừ phổ
"không kịp học" và tiếng còi lọt qua. Ứng dụng có một khâu riêng làm việc trên STFT độ phân giải cao (khung 64 ms,
$\Delta f \approx 15{,}6$ Hz). Một ô thời gian–tần số $(k,l)$ bị coi là tiếng còi khi thỏa đồng thời:

1. Là **đỉnh phổ hẹp**: $P_{dB}(k,l) - \mathrm{median}_{|k'-k|\le 4} P_{dB}(k',l) > 6$ dB, trong dải 250–4000 Hz.
2. **Đứng yên về tần số** (±1 bin) liên tục $\ge 0{,}2$ s.
3. **Biên độ gần như không đổi**: độ lệch chuẩn của $P_{dB}$ trong 0,25 s nhỏ hơn 2 dB.
4. Có **≥ 2 vạch xuất hiện đồng thời** (còi xe là một chồng hài, thường gồm 2 nốt) và tồn tại **< 3 s**
   (vạch kéo dài cả file như ù điện để bộ notch xử lý).

Hài của giọng nói luôn trượt theo ngữ điệu và to nhỏ theo từng âm tiết nên không thỏa điều kiện 2–3, nhờ vậy
không bị cắt nhầm. Các ô được chọn (nới thêm ±1 bin và ~70 ms đầu/cuối) bị giảm 40 dB.

---

## 7. Tách giọng chính – lọc lược theo cao độ (pitch-based comb filtering)

Khi có người khác nói chen vào, nhiễu cũng là tiếng nói nên các bộ lọc ở trên không phân biệt được. Ứng dụng tận
dụng một khác biệt vật lý: **mỗi người có cao độ (tần số cơ bản $f_0$) riêng**. Giọng hữu thanh là tổng các hài
$h f_0$, nên có thể giữ lại đúng "hàng rào" hài của người cần nghe.

**Bước 1 – Ước lượng cao độ từng khung** bằng tổng hài có trừ nửa hài (chống lỗi quãng tám):

$$\mathrm{score}(f_0, l) = \frac{1}{H}\sum_{h=1}^{H} A(h f_0, l) - \frac{1}{H}\sum_{h=1}^{H} A\big((h-\tfrac12) f_0, l\big), \qquad A = \sqrt{|Y|}$$

**Bước 2 – Xác định giọng chính** là giọng chiếm ưu thế: lấy mode của $f_0$ trên toàn file, trọng số
$\sqrt{E(l)}\cdot \mathrm{score}^2$. Sau đó mỗi khung chỉ tìm $f_0$ trong khoảng $[0{,}75;\ 1{,}33] \times f_0^{chính}$.

**Bước 3 – Mặt nạ lược** cho các khung có giọng chính:

$$G(k,l) = \max\!\left(\exp\!\Big(-\frac{d^2}{2\sigma^2}\Big),\ G_{min}\right), \quad d = \Big|\tfrac{f_k}{f_0} - \mathrm{round}\tfrac{f_k}{f_0}\Big| f_0, \quad \sigma = 0{,}15 f_0$$

Các khung không có giọng chính bị giảm xuống $G_{min} = -6$ dB (giảm nhẹ để không làm méo giọng chính). Phần trên 2 kHz được giữ nguyên để không mất các
phụ âm xát (s, x, ch).

Phương pháp hiệu quả nhất khi hai giọng có cao độ khác xa nhau (nam – nữ). Giọng xen ngang được **giảm rõ chứ không
biến mất**: những hài của nó trùng với hài của giọng chính vẫn lọt qua.

---

## 8. Chế độ toàn diện (Auto-Clean Pipeline)

```
 y(n) ─► Notch tự động ─► Thông dải 300–3400 Hz ─► Triệt còi/chuông ─► MCRA ước lượng nhiễu ─► Trừ phổ Berouti
                                                                                                    │
 x̂(n) ◄─ [Tách giọng chính – tùy chọn] ◄─ ISTFT (Overlap-Add) ◄─ Hậu lọc Wiener (decision-directed) ◄┘
```

Thứ tự này có chủ ý:
- Các vạch ù và năng lượng ngoài dải được loại trước bằng bộ lọc tuyến tính.
- Nhờ vậy khâu ước lượng nhiễu chỉ còn phải xử lý phần nhiễu băng rộng trong dải thoại, nên ước lượng chính xác hơn.

---

## 9. Chỉ số đánh giá

Ký hiệu: $s(n)$ là giọng sạch gốc, $\hat s(n)$ là tín hiệu cần đánh giá, $P_Y(k,l) = |Y(k,l)|^2$, và
$\hat\lambda_d(k,l)$ là phổ nhiễu ước lượng bằng MCRA. Mức cải thiện của mỗi chỉ số:
$\Delta = \text{chỉ số}(\text{đã lọc}) - \text{chỉ số}(\text{bản gốc})$.

**a) Không cần tín hiệu gốc** – dùng được cho mọi file, nhưng chỉ là ước lượng:

| Chỉ số | Định nghĩa | Ý nghĩa |
|---|---|---|
| **NR** – mức giảm nhiễu nền | $10\log_{10}\dfrac{\sum_{k,l}\hat\lambda_d^{\,vào}(k,l)}{\sum_{k,l}\hat\lambda_d^{\,ra}(k,l)}$ | Tổng công suất nhiễu nền giảm được bao nhiêu dB |
| **SNR ước lượng** (300–3400 Hz) | $10\log_{10}\dfrac{\sum_{\mathcal B} P_Y - \sum_{\mathcal B}\hat\lambda_d}{\sum_{\mathcal B}\hat\lambda_d}$, $\mathcal B$: bin trong dải thoại | Tỉ số tiếng nói/nhiễu trong vùng quyết định độ dễ nghe |

**b) Có tín hiệu gốc** – chỉ có ở demo. $s$ và $\hat s$ cùng được lọc thông dải 300–3400 Hz trước khi tính:

| Chỉ số | Định nghĩa | Ý nghĩa |
|---|---|---|
| **SNR** | $10\log_{10}\dfrac{\sum_n s^2(n)}{\sum_n (s(n)-\hat s(n))^2}$ | Tỉ số tín hiệu/sai số trên toàn đoạn |
| **SegSNR** | $\dfrac{1}{M}\sum_{m}\mathrm{clip}_{[-10,35]}\Big(10\log_{10}\dfrac{\sum_{n\in m}s^2}{\sum_{n\in m}(s-\hat s)^2}\Big)$, khung 32 ms, chồng 50 % | SNR trung bình theo từng khung, sát với cảm nhận nghe hơn SNR toàn cục |
| **SI-SDR** | $10\log_{10}\dfrac{\lVert \alpha s\rVert^2}{\lVert \alpha s - \hat s\rVert^2}$, $\alpha = \dfrac{\hat s^{\mathsf T} s}{\lVert s\rVert^2}$ | Độ giống giọng sạch, không phụ thuộc âm lượng |

Nguồn định nghĩa: Loizou (2013) cho SNR và SegSNR; Le Roux et al., ICASSP 2019 cho SI-SDR.

**Ba biểu đồ minh họa:**
- **Dạng sóng miền thời gian** chồng trước/sau.
- **Mật độ phổ công suất (PSD)** theo phương pháp Welch: thấy rõ các vạch ù bị cắt và nền nhiễu hạ xuống.
- **Spectrogram** trước và sau: phân bố năng lượng theo thời gian–tần số.

---

## 10. Ba kịch bản demo thực tế

Ứng dụng trộn nhiễu mô phỏng vào một câu nói sạch (16 kHz) để người nghe so sánh trước – sau. Giọng nói bắt đầu
**ngay từ giây 0**, tức không có khoảng lặng, để kiểm chứng khả năng ước lượng nhiễu "mù".

Nguồn giọng nói, theo thứ tự ưu tiên:
1. **Giọng của chính người dùng**: ghi một câu (ví dụ "Xin chào mọi người…") ngay trên trang web.
2. **Giọng đọc mẫu** đặt trong thư mục `samples/`.
3. **Giọng tổng hợp** theo mô hình nguồn – bộ lọc (chuỗi xung thanh môn + 3 formant nguyên âm). Giọng này nghe
   giống tiếng nói nhưng không thành lời.

| Kịch bản | Nhiễu được mô phỏng | Bộ lọc phát huy tác dụng |
|---|---|---|
| **1. Ngoài đường** | Tiếng ầm nền (nhiễu nâu), mức ồn dao động ±6 dB, xe chạy ngang qua (có hiệu ứng Doppler), còi xe 2 nốt 415/520 Hz | Trừ phổ động + Wiener + triệt còi |
| **2. Phòng kín** | Tiếng gió quạt, tông cánh quạt 117 Hz, ù điện 50 Hz cùng các hài 100–350 Hz | Notch tự động + Wiener |
| **3. Có người xen ngang** | Giọng người thứ hai (cao độ khác) + nhiễu nền nhẹ | Tách giọng chính theo cao độ |

---

## 11. Giới hạn của phương pháp

- **Giọng người xen ngang** chỉ được giảm nhẹ (đo được khoảng 1 dB SI-SDR), không biến mất. Lọc lược theo cao
  độ cần hai giọng có cao độ tách biệt, nhưng tiếng Việt có 6 thanh điệu nên cao độ mỗi người dao động rộng và
  chồng lấn lên nhau; các hài trùng nhau cũng vẫn lọt qua. Nhóm đã thử thêm hai hướng khác: theo dõi đồng thời cao
  độ hai người, và chặn theo độ to (người chen vào thường nhỏ hơn). Cả hai đều không tốt hơn. Muốn tách hẳn hai
  giọng cần phương pháp tách nguồn bằng học sâu (ConvTasNet, SepFormer) hoặc dùng nhiều micro.
- **Tiếng còi chồng đúng lúc đang nói** chỉ được giảm một phần (khoảng 5–8 dB): khâu dò phải đủ chặt để không cắt
  nhầm hài của giọng nói. Các tiếng đột ngột không có tông rõ (tiếng đóng cửa, va đập) chưa được xử lý riêng.
- Có sự đánh đổi giữa **mức khử nhiễu** và **độ tự nhiên của giọng nói**: trừ càng mạnh ($\alpha_0$ lớn, $G_{min}$
  nhỏ) thì càng sạch nhưng giọng dễ bị méo. Người dùng có thể tự điều chỉnh các tham số này trên giao diện.
- Lọc thông dải làm giọng nói có chất lượng **giống điện thoại**: rõ lời nhưng mất bớt độ trầm ấm.

---

## Tài liệu tham khảo

1. S. Boll, "Suppression of acoustic noise in speech using spectral subtraction," *IEEE Trans. ASSP*, 1979.
2. M. Berouti, R. Schwartz, J. Makhoul, "Enhancement of speech corrupted by acoustic noise," *Proc. IEEE ICASSP*, 1979.
3. Y. Ephraim, D. Malah, "Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator," *IEEE Trans. ASSP*, 1984.
4. R. Martin, "Noise power spectral density estimation based on optimal smoothing and minimum statistics," *IEEE Trans. Speech Audio Process.*, 2001.
5. I. Cohen, B. Berdugo, "Noise estimation by minima controlled recursive averaging for robust speech enhancement," *IEEE Signal Process. Letters*, 2002.
6. P. C. Loizou, *Speech Enhancement: Theory and Practice*, CRC Press, 2013.
