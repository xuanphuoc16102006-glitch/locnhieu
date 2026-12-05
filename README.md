# 🎧 Lọc nhiễu âm thanh ngẫu nhiên thực tế (Adaptive Blind Audio Denoising)

Ứng dụng web Streamlit lọc nhiễu cho file thu âm bất kỳ, kể cả khi **không có khoảng lặng ở đầu file** hoặc
mức ồn thay đổi dọc theo file.

| Bộ lọc | Nguyên lý |
|---|---|
| Tự động khử nhiễu ngẫu nhiên | Ước lượng nhiễu động **MCRA + Minimum Statistics** → trừ phổ **Berouti (α, β)** → hậu lọc **Wiener** decision-directed |
| Lọc thông dải thoại | Butterworth bậc 4, 300–3400 Hz, `sosfiltfilt` (không méo pha) |
| Lọc đa khe tự dò đỉnh ù | Tự dò họ 50/60 Hz + hài bậc cao và tông cố định (quạt), cắt bằng `iirnotch` + `filtfilt` |
| Chế độ toàn diện | Notch tự động → Thông dải thoại → Trừ phổ động + Wiener |

Nguồn vào: tải file `.wav/.mp3/.ogg/.flac`, **ghi âm trực tiếp trên trình duyệt**, hoặc nút
**“Tạo 3 kịch bản demo thực tế”** (ngoài đường, phòng kín có quạt + rè điện 50 Hz, có người xen ngang).
Kết quả: nghe A/B, tải `.wav` đã lọc, chỉ số giảm nhiễu nền / SNBR dải thoại, dạng sóng, PSD Welch, spectrogram.

## Chạy trên máy

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Đưa lên GitHub

```bash
cd locnhieu
git init
git add app.py requirements.txt README.md
git commit -m "Ung dung loc nhieu am thanh thich nghi"
git branch -M main
git remote add origin https://github.com/<tai-khoan>/<ten-repo>.git
git push -u origin main
```

(Tạo repo trống trên github.com trước, rồi thay `<tai-khoan>/<ten-repo>` cho đúng.)

## Deploy lên Streamlit Community Cloud

1. Vào <https://share.streamlit.io> → đăng nhập bằng GitHub.
2. **Create app** → chọn repo vừa push, nhánh `main`, file chính `app.py` → **Deploy**.
3. Mỗi lần sửa code chỉ cần `git add . && git commit -m "..." && git push` – app tự cập nhật.

Không cần `packages.txt`: `soundfile` ≥ 0.12 đã kèm sẵn libsndfile (đọc được cả MP3), nên không thiếu thư viện hệ thống.
