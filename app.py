"""
Ứng dụng web lọc nhiễu âm thanh ngẫu nhiên thực tế (Adaptive Blind Audio Denoising).

- Ước lượng nhiễu động MCRA (Minima Controlled Recursive Averaging, Cohen 2002) trên từng dải tần STFT
  -> không cần khoảng lặng ở đầu file, theo kịp mức ồn thay đổi dọc theo file.
- Trừ phổ Berouti (alpha, beta) + hậu lọc Wiener (decision-directed) để giảm musical noise.
- Lọc thông dải thoại Butterworth 300–3400 Hz chạy 2 chiều (sosfiltfilt, không méo pha).
- Lọc đa khe tự dò đỉnh ù 50/60 Hz + hài bậc cao + tông cố định (quạt, máy móc).
- Chế độ toàn diện: Notch tự động -> Thông dải thoại -> Trừ phổ động + Wiener.

Chạy cục bộ:  streamlit run app.py
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy import signal
from scipy.ndimage import (binary_dilation, convolve1d, gaussian_filter1d, label, maximum_filter1d,
                           median_filter, minimum_filter1d, uniform_filter1d)

EPS = 1e-12
MAX_SECONDS = 120          # cắt bớt file quá dài để chạy mượt trên Streamlit Cloud
MIN_FS, MAX_FS = 8000, 48000
TARGET_PEAK = 0.9

MODE_SS = "Tự động khử nhiễu ngẫu nhiên (Trừ phổ động + Wiener)"
MODE_BP = "Lọc thông dải thoại (Bandpass 300–3400 Hz)"
MODE_NOTCH = "Lọc đa khe tự dò đỉnh ù (Adaptive Notch 50/60 Hz)"
MODE_AUTO = "Chế độ toàn diện (Auto-Clean Pipeline)"
MODES = [MODE_SS, MODE_BP, MODE_NOTCH, MODE_AUTO]

DEMO_FS, DEMO_DUR = 16000, 4.0
SAMPLE_DIR = Path(__file__).parent / "samples"     # giọng đọc mẫu sạch: giong_1.wav, giong_2.wav, giong_3.wav, giong_xen.wav
DEMO_NAMES = [
    "1. Ngoài đường – tiếng xe cộ ngẫu nhiên",
    "2. Phòng kín – tiếng quạt & rè điện 50 Hz",
    "3. Đang nói chuyện – người khác xen ngang",
]


# =============================================================================
# 1. ĐỌC / GHI ÂM THANH
# =============================================================================
def resample(x, fs, fs_new):
    if fs == fs_new:
        return x
    g = np.gcd(int(fs), int(fs_new))
    return signal.resample_poly(x, int(fs_new) // g, int(fs) // g)


@st.cache_data(show_spinner=False, max_entries=16)
def load_audio(data: bytes):
    """Đọc wav/mp3/ogg/flac -> mono 1D float64, fs trong [8 kHz, 48 kHz], chuẩn hóa biên độ."""
    x, fs = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1).astype(np.float64)          # stereo -> mono
    fs = int(fs)
    if fs < MIN_FS:                                 # giữ fs >= 8000 Hz
        x, fs = resample(x, fs, MIN_FS), MIN_FS
    elif fs > MAX_FS:                               # 96/192 kHz -> 48 kHz cho nhẹ
        x, fs = resample(x, fs, MAX_FS), MAX_FS
    trimmed = len(x) > MAX_SECONDS * fs
    if trimmed:
        x = x[: MAX_SECONDS * fs]
    x = x - np.mean(x)                              # bỏ thành phần DC
    peak = np.max(np.abs(x)) if len(x) else 0.0
    if peak > 0:
        x = x / peak * TARGET_PEAK
    return x, fs, trimmed


def to_wav_bytes(x, fs):
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1.0, 1.0).astype(np.float32), int(fs), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def safe_level(x):
    """Chống clip khi phát/tải về mà không đổi âm lượng tương đối."""
    peak = np.max(np.abs(x)) if len(x) else 0.0
    return x / peak * 0.99 if peak > 0.99 else x


# =============================================================================
# 2. STFT + ƯỚC LƯỢNG NHIỄU ĐỘNG MCRA
# =============================================================================
def stft_params(fs):
    nfft = int(2 ** np.ceil(np.log2(0.032 * fs)))   # khung ~32 ms (512 mẫu @16 kHz)
    hop = nfft // 4                                  # chồng lấp 75 %
    return nfft, hop


def stft(x, fs):
    nfft, hop = stft_params(fs)
    f, t, Y = signal.stft(x, fs, window="hann", nperseg=nfft, noverlap=nfft - hop)
    return f, t, Y, nfft, hop


def istft(Y, fs, nfft, hop, n_out):
    _, x = signal.istft(Y, fs, window="hann", nperseg=nfft, noverlap=nfft - hop)
    if len(x) >= n_out:
        return x[:n_out]
    return np.pad(x, (0, n_out - len(x)))


def mcra_noise(P, hop_s, alpha_s=0.8, alpha_p=0.2, alpha_d=0.95, delta=5.0, win_s=0.8, b_min=1.2, b_max=1.6):
    """
    Minima Controlled Recursive Averaging (Cohen & Berdugo 2002) trên từng bin tần số.

    P      : |Y(k,l)|^2, kích thước (F, T)
    Trả về : lam (F, T) phổ công suất nhiễu ước lượng, p (F, T) xác suất có tiếng nói.

    - S    : phổ làm mượt theo tần số (cửa sổ 3 bin) và theo thời gian (alpha_s).
    - Smin : cực tiểu trượt của S trong cửa sổ ~1 s (xử lý offline nên dùng cửa sổ đối xứng)
             -> bám được nhiễu nền ngay cả khi file KHÔNG có khoảng lặng ở đầu.
    - I    : chỉ thị có tiếng nói khi S/Smin > delta;  p: làm mượt của I.
    - lam  : trung bình đệ quy với hệ số alpha_d~ = alpha_d + (1 - alpha_d) p
             (có tiếng nói -> gần như đóng băng, chỉ có nhiễu -> cập nhật nhanh).
    - Kẹp b_min*Smin <= lam <= b_max*Smin (bù độ lệch của cực tiểu kiểu Minimum Statistics – Martin):
      chặn dưới giúp theo kịp nhiễu tăng khi người nói nói liên tục, chặn trên tránh "nuốt" giọng nói
      yếu vào phổ nhiễu (gây méo tiếng).
    """
    F, T = P.shape
    Sf = convolve1d(P, np.array([0.25, 0.5, 0.25]), axis=0, mode="nearest")
    S = signal.lfilter([1 - alpha_s], [1, -alpha_s], Sf, axis=1, zi=alpha_s * Sf[:, :1])[0]
    L = max(5, int(round(win_s / hop_s)))
    Smin = minimum_filter1d(S, size=L, axis=1, mode="nearest")
    Smin = uniform_filter1d(Smin, size=max(3, L // 2), axis=1, mode="nearest")   # làm trơn bậc thang
    I = (S > delta * Smin).astype(np.float64)
    p = signal.lfilter([1 - alpha_p], [1, -alpha_p], I, axis=1, zi=alpha_p * I[:, :1])[0]
    a_d = alpha_d + (1 - alpha_d) * p

    lam = np.empty_like(P)
    lo, hi = b_min * Smin, b_max * Smin
    cur = lo[:, 0].copy()
    for l in range(T):
        cur = a_d[:, l] * cur + (1 - a_d[:, l]) * P[:, l]
        cur = np.clip(cur, lo[:, l], hi[:, l])
        lam[:, l] = cur
    return lam, p


def refine_noise_offline(P, lam, hop_s, sig_s=0.5, thr=4.0, iters=2, conf=0.3):
    """
    Tinh chỉnh phổ nhiễu 2 lượt (xử lý offline nên được dùng cả khung quá khứ lẫn tương lai).

    Lượt k: đánh dấu ô có tiếng nói khi SNR hậu nghiệm |Y|^2 / lam > thr; phổ nhiễu mới là trung bình có trọng số
    (Gauss theo thời gian, sigma = sig_s) của |Y|^2 chỉ trên các ô KHÔNG có tiếng nói:
        lam'(k,l) = sum_l' w(k,l') |Y(k,l')|^2 g(l-l') / sum_l' w(k,l') g(l-l'),   w = (1 - speech)^2
    Ở vùng quá ít ô không tiếng nói thì giữ lại ước lượng MCRA. Cách này bám nhiễu thay đổi nhanh (xe chạy qua,
    gió) tốt hơn hẳn so với chỉ theo dõi cực tiểu.
    """
    s = sig_s / hop_s
    for _ in range(iters):
        gam = convolve1d(P, np.array([0.25, 0.5, 0.25]), axis=0, mode="nearest") / (lam + EPS)
        speech = uniform_filter1d((gam > thr).astype(np.float64), 3, axis=1, mode="nearest")
        w = (1.0 - speech) ** 2
        num = gaussian_filter1d(w * P, s, axis=1, mode="nearest")
        den = gaussian_filter1d(w, s, axis=1, mode="nearest")
        a = np.clip(den / conf, 0.0, 1.0)
        lam = a * num / (den + EPS) + (1.0 - a) * lam
    return lam


# =============================================================================
# 3. CÁC BỘ LỌC
# =============================================================================
def suppress_tonal_events(x, fs, min_dur=0.2, prom_db=6.0, sd_db=2.0, fmin=250.0, fmax=4000.0, min_lines=2,
                          max_dur=3.0, atten_db=-40.0):
    """
    Triệt "sự kiện tông" ngắn: còi xe, chuông, tiếng bíp…

    Loại nhiễu này đến rồi đi trong vài trăm ms nên bộ ước lượng nhiễu nền (cửa sổ ~0,8 s) không kịp học.
    Đặc trưng nhận dạng trên STFT độ phân giải cao (khung 64 ms):
      - là đỉnh phổ hẹp, nhô > prom_db so với trung vị 9 bin lân cận, trong dải 250–4000 Hz;
      - đứng YÊN tại cùng một tần số (±1 bin) liên tục >= min_dur và biên độ gần như KHÔNG ĐỔI (độ lệch chuẩn
        < sd_db trong 0,25 s) – hài của giọng nói luôn trượt theo ngữ điệu và to nhỏ theo âm tiết nên không thỏa;
      - có >= min_lines vạch xuất hiện đồng thời (còi xe là một chồng hài);
      - kéo dài < max_dur (vạch tồn tại cả file như ù điện/quạt để bộ lọc notch xử lý).
    Các ô thời gian–tần số thỏa mãn được giảm atten_db.
    """
    nfft = int(2 ** np.ceil(np.log2(0.064 * fs)))
    hop = nfft // 4
    if len(x) < 4 * nfft:
        return x.copy(), 0
    f, _, Y = signal.stft(x, fs, window="hann", nperseg=nfft, noverlap=nfft - hop)
    PdB = 10 * np.log10(np.abs(Y) ** 2 + EPS)
    is_max = (PdB >= np.roll(PdB, 1, 0)) & (PdB >= np.roll(PdB, -1, 0))
    pk = is_max & (PdB - median_filter(PdB, size=(9, 1), mode="nearest") > prom_db)
    pk[(f < fmin) | (f > fmax)] = False
    pkf = maximum_filter1d(pk.astype(np.uint8), size=3, axis=0)
    R_ = max(3, int(round(min_dur * fs / hop)))
    run = minimum_filter1d(pkf, size=R_, axis=1, mode="constant", cval=0)
    core = maximum_filter1d(run, size=R_, axis=1).astype(bool) & pk
    W = max(3, int(round(0.25 * fs / hop)))
    Pm = maximum_filter1d(PdB, size=3, axis=0)
    m1 = uniform_filter1d(Pm, W, axis=1, mode="nearest")
    m2 = uniform_filter1d(Pm ** 2, W, axis=1, mode="nearest")
    stable = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0)) < sd_db
    core &= maximum_filter1d(stable.astype(np.uint8), size=W, axis=1) > 0
    lab, n = label(binary_dilation(core, structure=np.ones((3, 3))))
    keep = np.zeros_like(core)
    for i in range(1, n + 1):
        m = lab == i
        cols = np.where(m.any(0))[0]
        if cols[-1] - cols[0] <= max_dur * fs / hop:
            keep |= m & core
    ok = maximum_filter1d((keep.sum(0) >= min_lines).astype(np.uint8), size=R_, axis=0) > 0
    keep &= ok[None, :]
    if not keep.any():
        return x.copy(), 0
    mask = binary_dilation(keep, structure=np.ones((5, 1)))                      # ±2 bin = búp chính cửa sổ Hann
    mask = maximum_filter1d(mask.astype(np.uint8), size=9, axis=1).astype(bool)   # phủ cả lúc bật/tắt còi
    G = np.where(mask, 10 ** (atten_db / 20), 1.0)
    return istft(G * Y, fs, nfft, hop, len(x)), int(mask.sum())


def adaptive_ss_wiener(x, fs, alpha0=2.0, beta=0.02, a_dd=0.95, floor_db=-20.0):
    """
    Trừ phổ Berouti với nhiễu ước lượng động MCRA + hậu lọc Wiener decision-directed.

    alpha(l) = max(1, alpha0 - 3/20 * SNR_seg(l))  (SNR_seg kẹp trong [-5, 20] dB)
    S_ss     = max(|Y|^2 - alpha * lam, beta * lam)
    xi       = a_dd * |S_hat(l-1)|^2 / lam + (1 - a_dd) * S_ss / lam
    G        = max(xi / (1 + xi), G_min)  -> hệ số làm mượt a_dd triệt tiếng méo musical noise.
    """
    if len(x) < 64:
        return x.copy()
    f, t, Y, nfft, hop = stft(x, fs)
    P = np.abs(Y) ** 2
    lam, _ = mcra_noise(P, hop / fs)
    lam = refine_noise_offline(P, lam, hop / fs)
    F, T = P.shape
    g_min = 10 ** (floor_db / 20)
    G = np.empty((F, T))
    prev_s2 = np.zeros(F)
    for l in range(T):
        Pl = P[:, l]
        ll = lam[:, l] + EPS
        post = np.sum(Pl) / np.sum(ll) - 1.0
        snr_seg = np.clip(10 * np.log10(max(post, 1e-3)), -5.0, 20.0)
        alpha = max(1.0, alpha0 - 3.0 / 20.0 * snr_seg)
        s_ss = np.maximum(Pl - alpha * ll, beta * ll)
        xi = a_dd * prev_s2 / ll + (1 - a_dd) * s_ss / ll
        g = np.maximum(xi / (1.0 + xi), g_min)
        G[:, l] = g
        prev_s2 = (g ** 2) * Pl
    return istft(G * Y, fs, nfft, hop, len(x))


def focus_main_speaker(x, fs, floor_db=-6.0, fmin=70.0, fmax=400.0, comb_fmax=2000.0, sig_k=0.15, vthr=0.25):
    """
    Tách giọng chính bằng lọc lược theo cao độ (pitch-based harmonic comb filtering).

    1. Ước lượng cao độ từng khung bằng tổng hài có trừ nửa hài (harmonic summation):
         score(f0) = mean_h A(h f0) - mean_h A((h - 1/2) f0)
    2. Giọng chính = giọng chiếm ưu thế: lấy mode của f0 trên toàn file (trọng số năng lượng × độ rõ hài).
    3. Mỗi khung chỉ tìm f0 quanh cao độ giọng chính (0,75–1,33 lần) -> bám đúng người cần nghe.
    4. Mặt nạ lược: giữ các vùng hẹp quanh h·f0 (Gauss, sigma = 0,15 f0), giảm phần còn lại xuống floor_db;
       khung không có giọng chính cũng bị giảm. Trên comb_fmax giữ nguyên để không mất phụ âm s, x, ch.
    Chỉ hiệu quả khi 2 giọng có cao độ khác nhau (ví dụ nam – nữ); không thể xóa hẳn giọng xen ngang.
    """
    nfft = int(2 ** np.ceil(np.log2(0.064 * fs)))
    hop = nfft // 4
    if len(x) < 2 * nfft:
        return x.copy(), {}
    f, _, Y = signal.stft(x, fs, window="hann", nperseg=nfft, noverlap=nfft - hop)
    mag = np.abs(Y)
    F, T = mag.shape
    df = f[1] - f[0]
    A = np.sqrt(mag)
    A = A / (A.max(axis=0, keepdims=True) + EPS)
    cands = np.arange(fmin, fmax + 1, 2.0)
    score = np.zeros((len(cands), T))
    for i, f0 in enumerate(cands):
        h = np.arange(1, int(min(15, 3000 // f0)) + 1)
        on = np.clip(np.round(h * f0 / df).astype(int), 0, F - 1)
        off = np.clip(np.round((h - 0.5) * f0 / df).astype(int), 0, F - 1)
        score[i] = A[on].mean(0) - A[off].mean(0)
    E = (mag ** 2).sum(0)
    best, sbest = score.argmax(0), score.max(0)
    w = np.sqrt(E) * np.maximum(sbest, 0) ** 2
    hist, edges = np.histogram(cands[best], bins=np.arange(fmin, fmax + 10, 10), weights=w)
    ft = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
    sel = np.abs(cands[best] - ft) < 0.2 * ft
    if sel.sum() > 3:
        ft = float(np.average(cands[best][sel], weights=w[sel] + EPS))
    rng_ = (cands >= 0.75 * ft) & (cands <= 1.33 * ft)
    sub = score[rng_]
    f0_t, s_t = cands[rng_][sub.argmax(0)], sub.max(0)
    loud = E > 0.01 * np.percentile(E, 95)
    thr = vthr * np.percentile(s_t[loud], 90) if loud.any() else np.inf
    voiced = (s_t > thr) & loud
    r = f[:, None] / f0_t[None, :]
    d = np.abs(r - np.round(r)) * f0_t[None, :]
    comb = np.exp(-0.5 * (d / np.maximum(sig_k * f0_t, 1.5 * df)[None, :]) ** 2)
    comb[r < 0.5] = 0.0
    g_floor = 10 ** (floor_db / 20)
    G = np.full((F, T), g_floor)
    G[:, voiced] = np.maximum(comb[:, voiced], g_floor)
    G[f > comb_fmax, :] = 1.0
    G = uniform_filter1d(G, size=3, axis=1, mode="nearest")
    return istft(G * Y, fs, nfft, hop, len(x)), {"f0_main": ft, "voiced": float(voiced.mean())}


def bandpass_voice(x, fs, lo=300.0, hi=3400.0, order=4):
    """Butterworth bậc 4, chạy 2 chiều sosfiltfilt -> không méo pha."""
    hi = min(hi, 0.45 * fs)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    if len(x) <= 3 * (2 * sos.shape[0] + 1):
        return x.copy()
    return signal.sosfiltfilt(sos, x)


def detect_tonal_peaks(x, fs, sens_db=10.0, max_tones=16):
    """
    Tự dò các đỉnh tần số cố định:
      (a) Họ ù điện 50 Hz hoặc 60 Hz + hài bậc cao (tự chọn họ có nhiều hài nổi rõ hơn).
      (b) Tông cố định khác (quạt, máy móc) trên phổ trung vị theo thời gian.
    Mỗi đỉnh phải "bền vững" (xuất hiện trong phần lớn các khung) để không cắt nhầm hài của giọng nói.
    """
    if len(x) < fs // 2:
        return []

    # Phổ trung vị theo thời gian, độ phân giải 1–2 Hz: giọng nói thay đổi liên tục nên bị trung vị loại bỏ,
    # còn các tông cố định (ù điện, quạt) vẫn nổi rõ.
    nper = int(2 ** np.ceil(np.log2(fs)))
    nper = min(nper, int(2 ** np.floor(np.log2(len(x) / 4))))
    fw, _, Zh = signal.stft(x, fs, nperseg=nper, noverlap=nper * 3 // 4)
    PdB = np.median(20 * np.log10(np.abs(Zh) + EPS), axis=1)
    df = fw[1] - fw[0]

    def prominence(fc, search):
        idx = np.where(np.abs(fw - fc) <= max(search, df))[0]
        if len(idx) == 0:
            return -np.inf, fc
        i = idx[np.argmax(PdB[idx])]
        ring = np.where((np.abs(fw - fw[i]) >= 4) & (np.abs(fw - fw[i]) <= 20))[0]
        if len(ring) == 0:
            return -np.inf, fw[i]
        f_pk = fw[i]
        if 0 < i < len(PdB) - 1:                       # nội suy parabol -> tần số chính xác hơn 1 bin
            a_, b_, c_ = PdB[i - 1], PdB[i], PdB[i + 1]
            den = a_ - 2 * b_ + c_
            if den < 0:
                f_pk = fw[i] + 0.5 * (a_ - c_) / den * df
        return PdB[i] - np.median(PdB[ring]), f_pk

    # STFT ~4 Hz để kiểm tra độ bền vững theo thời gian
    n2 = int(2 ** np.ceil(np.log2(fs / 4)))
    n2 = min(n2, int(2 ** np.floor(np.log2(len(x) // 2))))
    f2, _, Z = signal.stft(x, fs, nperseg=n2, noverlap=n2 // 2)
    ZdB = 20 * np.log10(np.abs(Z) + EPS)

    def persistence(fc):
        i = int(np.argmin(np.abs(f2 - fc)))
        ring = [j for j in range(i - 8, i + 9) if 3 <= abs(j - i) and 0 <= j < len(f2)]
        if not ring:
            return 0.0
        peak = ZdB[max(i - 1, 0): i + 2].max(axis=0)
        return float(np.mean(peak - np.median(ZdB[ring], axis=0) > 6.0))

    fmax = min(0.45 * fs, 6000.0)
    tones = {}

    # (a) họ ù điện 50/60 Hz
    best = None
    for f0 in (50.0, 60.0):
        kmax = int(min(20, (min(fmax, 4000.0) - 10) // f0))
        res = [prominence(k * f0, 1.5 + 0.004 * k * f0) for k in range(1, kmax + 1)]
        score = sum(pr > sens_db for pr, _ in res[:6])
        if best is None or score > best[0]:
            best = (score, f0, res)
    if best and (best[0] >= 2 or (best[2] and best[2][0][0] > sens_db)):
        for k, (pr, fk) in enumerate(best[2], start=1):
            if pr > 0.8 * sens_db and persistence(fk) > 0.5:
                tones[round(fk, 1)] = {"freq": round(fk, 1), "prom": round(pr, 1),
                                       "kind": f"Ù điện {int(best[1])} Hz – hài bậc {k}"}

    # (b) tông cố định khác
    med = np.median(ZdB, axis=1)
    base = median_filter(med, size=15, mode="nearest")
    peaks, _ = signal.find_peaks(med - base, height=sens_db, distance=3)
    for i in peaks:
        fc = f2[i]
        if fc < 40 or fc > fmax or any(abs(fc - k) < 8 for k in tones):
            continue
        if persistence(fc) <= 0.7:
            continue
        pr, fr = prominence(fc, 4.0)
        if pr > sens_db and not any(abs(fr - k) < 4 for k in tones):
            tones[round(fr, 1)] = {"freq": round(fr, 1), "prom": round(pr, 1), "kind": "Tông cố định (quạt/máy)"}

    out = sorted(tones.values(), key=lambda d: -d["prom"])[:max_tones]
    return sorted(out, key=lambda d: d["freq"])


def apply_notches(x, fs, freqs):
    y = x.copy()
    for fc in freqs:
        if not (0 < fc < 0.98 * fs / 2):
            continue
        q = float(np.clip(fc / 4.0, 8.0, 60.0))     # băng thông khe ~4 Hz
        b, a = signal.iirnotch(fc, q, fs)
        y = signal.filtfilt(b, a, y)
    return y


@st.cache_data(show_spinner=False, max_entries=12)
def process(x, fs, mode, alpha0, beta, a_dd, floor_db, notch_sens, events=True, focus=False):
    info = {"tones": [], "steps": []}
    y = x.copy()
    if mode in (MODE_NOTCH, MODE_AUTO):
        tones = detect_tonal_peaks(y, fs, notch_sens)
        y = apply_notches(y, fs, [t["freq"] for t in tones])
        info["tones"] = tones
        info["steps"].append(f"Notch tự động: cắt {len(tones)} đỉnh tần số cố định")
    if mode in (MODE_BP, MODE_AUTO):
        y = bandpass_voice(y, fs)
        info["steps"].append(f"Thông dải thoại Butterworth bậc 4: 300–{min(3400, int(0.45 * fs))} Hz (sosfiltfilt)")
    if events and mode in (MODE_SS, MODE_AUTO):
        y, n_ev = suppress_tonal_events(y, fs)
        info["steps"].append("Triệt tiếng còi / chuông / bíp: " + ("đã phát hiện và triệt" if n_ev else "không phát hiện"))
    if mode in (MODE_SS, MODE_AUTO):
        y = adaptive_ss_wiener(y, fs, alpha0, beta, a_dd, floor_db)
        info["steps"].append(f"Trừ phổ Berouti (α₀ = {alpha0:g}, β = {beta:g}) + nhiễu động MCRA + hậu lọc Wiener")
    if focus:
        y, fi = focus_main_speaker(y, fs)
        if fi:
            info["steps"].append(f"Tách giọng chính bằng lọc lược theo cao độ: cao độ giọng chính ≈ {fi['f0_main']:.0f} Hz")
    return y, info


# =============================================================================
# 4. CHỈ SỐ ĐÁNH GIÁ
# =============================================================================
#  (a) Chỉ số KHÔNG cần tín hiệu gốc (dùng được cho mọi file) – dựa trên phổ nhiễu ước lượng MCRA:
#      NR    = 10 log10( sum_{k,l} lam_in(k,l) / sum_{k,l} lam_out(k,l) )                 [dB]
#      SNR^  = 10 log10( (sum P_Y - sum lam) / sum lam ),  lấy tổng trong dải 300–3400 Hz  [dB]
#  (b) Chỉ số CÓ tín hiệu gốc s(n) (chỉ có ở demo), theo định nghĩa chuẩn:
#      SNR    = 10 log10( sum s^2 / sum (s - s_hat)^2 )
#      SegSNR = (1/M) sum_m clip( 10 log10( sum_{n in m} s^2 / sum_{n in m} (s - s_hat)^2 ), -10, 35 )   (Loizou)
#      SI-SDR = 10 log10( ||a s||^2 / ||a s - s_hat||^2 ),  a = <s_hat, s> / ||s||^2                (Le Roux 2019)
def spectral_stats(x, fs):
    f, _, Y, _, hop = stft(x, fs)
    P = np.abs(Y) ** 2
    lam, _ = mcra_noise(P, hop / fs)
    return f, P, lam


def noise_reduction_db(x, y, fs):
    """NR – mức giảm tổng công suất nhiễu nền ước lượng giữa đầu vào và đầu ra."""
    _, _, Nx = spectral_stats(x, fs)
    _, _, Ny = spectral_stats(y, fs)
    return 10 * np.log10((Nx.sum() + EPS) / (Ny.sum() + EPS))


def snr_estimate_db(x, fs, lo=300.0, hi=3400.0):
    """SNR ước lượng (không cần tín hiệu gốc) trong dải thoại: (P_Y - P_D) / P_D với P_D từ MCRA."""
    f, P, lam = spectral_stats(x, fs)
    band = (f >= lo) & (f <= min(hi, fs / 2))
    py, pd = P[band].sum(), lam[band].sum() + EPS
    return 10 * np.log10(max(py - pd, EPS) / pd)


def evaluate(x, y, fs):
    return noise_reduction_db(x, y, fs), snr_estimate_db(x, fs), snr_estimate_db(y, fs)


def snr_db(ref, est):
    return 10 * np.log10((np.sum(ref ** 2) + EPS) / (np.sum((ref - est) ** 2) + EPS))


def seg_snr_db(ref, est, fs, frame_s=0.032, lo=-10.0, hi=35.0):
    """SNR phân đoạn: trung bình SNR từng khung 32 ms (chồng lấp 50 %), mỗi khung kẹp trong [-10, 35] dB."""
    n = int(frame_s * fs)
    hop = n // 2
    vals = []
    for i in range(0, len(ref) - n + 1, hop):
        r, e = ref[i:i + n], ref[i:i + n] - est[i:i + n]
        vals.append(np.clip(10 * np.log10((np.sum(r ** 2) + EPS) / (np.sum(e ** 2) + EPS)), lo, hi))
    return float(np.mean(vals)) if vals else float("nan")


def si_sdr(ref, est):
    """Scale-Invariant SDR (Le Roux et al., 2019); hai tín hiệu được đưa về trung bình 0."""
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + EPS)
    target = a * ref
    return 10 * np.log10((np.sum(target ** 2) + EPS) / (np.sum((est - target) ** 2) + EPS))


def reference_metrics(clean, x, y, fs):
    """Các chỉ số có tham chiếu, tính trong dải thoại 300–3400 Hz (lọc cùng một bộ lọc cho s, y, s_hat)."""
    s, xb, yb = bandpass_voice(clean, fs), bandpass_voice(x, fs), bandpass_voice(y, fs)
    return {name: (fn(s, xb), fn(s, yb)) for name, fn in
            (("SNR", snr_db), ("SegSNR", lambda r, e: seg_snr_db(r, e, fs)), ("SI-SDR", si_sdr))}


# =============================================================================
# 5. SINH 3 KỊCH BẢN DEMO THỰC TẾ (16 kHz, 4 s)
# =============================================================================
VOWELS = {"a": (730, 1090, 2440), "e": (530, 1840, 2480), "i": (270, 2290, 3010),
          "o": (570, 840, 2410), "u": (300, 870, 2240)}


def _resonator(x, fc, bw, fs):
    r = np.exp(-np.pi * bw / fs)
    th = 2 * np.pi * fc / fs
    return signal.lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def _band(x, lo, hi, fs, order=4):
    sos = signal.butter(order, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


def _colored(n, rng, power):
    X = np.fft.rfft(rng.standard_normal(n))
    k = np.arange(len(X), dtype=float)
    k[0] = 1.0
    x = np.fft.irfft(X / k ** (power / 2), n)
    return x / (np.std(x) + EPS)


def synth_speech(fs, dur, rng, f0=120.0, shift=1.0, start=0.0, end=None):
    """Giọng nói tổng hợp (nguồn xung thanh môn + 3 formant nguyên âm + phụ âm xát)."""
    n = int(dur * fs)
    end = dur if end is None else end
    out = np.zeros(n)
    t = start
    while t < end - 0.1:
        L = rng.uniform(0.12, 0.30)
        i0, i1 = int(t * fs), min(n, int((t + L) * fs))
        m = i1 - i0
        if m < 200:
            break
        tt = np.arange(m) / fs
        f0c = f0 * rng.uniform(0.9, 1.1) * (1 + 0.12 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * tt
                                                              + rng.uniform(0, 2 * np.pi)))
        f0c *= np.linspace(1.05, 0.95, m)
        phase = 2 * np.pi * np.cumsum(f0c) / fs
        src = sum(np.sin(k * phase) / k ** 1.1 for k in range(1, int(min(40, 0.45 * fs / f0c.max())) + 1))
        src = src + 0.05 * rng.standard_normal(m)
        fm = VOWELS[rng.choice(list(VOWELS))]
        syl = sum(g * _resonator(src, fk * shift, bw, fs)
                  for fk, bw, g in zip(fm, (80, 100, 140), (1.0, 0.6, 0.3)) if fk * shift < 0.45 * fs)
        syl = syl * signal.windows.tukey(m, 0.4)
        syl = syl / (np.std(syl) + EPS) * rng.uniform(0.6, 1.0)
        out[i0:i1] += syl
        if rng.random() < 0.5:                                  # phụ âm xát trước nguyên âm
            c = int(rng.uniform(0.04, 0.07) * fs)
            c0 = max(0, i0 - c // 2)
            burst = _band(rng.standard_normal(c), 2500, 6000, fs) * signal.windows.hann(c)
            out[c0:c0 + c] += 0.35 * burst[: len(out[c0:c0 + c])] / (np.std(burst) + EPS)
        t += L + (rng.uniform(0.08, 0.30) if rng.random() < 0.35 else rng.uniform(0.0, 0.04))
    return out / (np.max(np.abs(out)) + EPS)


def _mix(clean, noise, snr_db):
    g = np.sqrt(np.mean(clean ** 2) / (np.mean(noise ** 2) + EPS) / 10 ** (snr_db / 10))
    x = clean + g * noise
    s = TARGET_PEAK / (np.max(np.abs(x)) + EPS)
    return x * s, clean * s


def _fit(v, n):
    return v[:n] if len(v) >= n else np.pad(v, (0, n - len(v)))


def demo_street(speech, rng, fs=DEMO_FS):
    n = len(speech)
    dur = n / fs
    t = np.arange(n) / fs
    rumble = signal.sosfilt(signal.butter(4, 400, fs=fs, output="sos"), _colored(n, rng, 2.0))
    traffic = _band(_colored(n, rng, 1.0), 60, 4000, fs)
    lfo = 10 ** (6 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6.28)) / 20)  # ồn thay đổi ±6 dB
    noise = (rumble / np.std(rumble) + 0.6 * traffic / np.std(traffic)) * lfo
    for _ in range(rng.integers(2, 4)):                                   # xe chạy ngang qua
        c, w = rng.uniform(0.4, dur - 0.4), rng.uniform(0.4, 0.9)
        env = np.exp(-0.5 * ((t - c) / (w / 2.5)) ** 2)
        whoosh = _band(rng.standard_normal(n), 80, 2500, fs)
        fe = rng.uniform(70, 130) * (1 + 0.06 * np.tanh((c - t) / 0.3))   # hiệu ứng Doppler
        ph = 2 * np.pi * np.cumsum(fe) / fs
        engine = sum(np.sin(k * ph) / k for k in range(1, 5))
        noise += env * (2.5 * whoosh / np.std(whoosh) + 1.2 * engine)
    h0, hd = rng.uniform(0.8, max(0.9, dur - 0.6)), rng.uniform(0.3, 0.45)   # còi xe
    env = np.clip(np.minimum(t - h0, h0 + hd - t) / 0.02, 0, 1)
    horn = sum(np.sin(2 * np.pi * k * f * t) / k for f in (415, 520) for k in (1, 2, 3))
    noise += 3.0 * horn * env                                           # còi to hơn giọng nói
    return _mix(speech, noise, snr_db=3.0)


def demo_room(speech, rng, fs=DEMO_FS):
    n = len(speech)
    t = np.arange(n) / fs
    fan = signal.sosfilt(signal.butter(4, 1500, fs=fs, output="sos"), _colored(n, rng, 0.5))
    fan /= np.std(fan)
    blade = 0.9 * np.sin(2 * np.pi * 117 * t) + 0.45 * np.sin(2 * np.pi * 234 * t)  # tiếng cánh quạt
    hum = sum(a * np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6.28))
              for k, a in zip(range(1, 8), (1.0, 0.6, 0.7, 0.4, 0.5, 0.3, 0.35)))  # rè điện 50 Hz + hài
    noise = fan + blade + 1.0 * hum
    return _mix(speech, noise, snr_db=5.0)


def demo_babble(speech, other, rng, fs=DEMO_FS):
    n = len(speech)
    other = _fit(np.roll(_fit(other, n), int(rng.uniform(0.2, 0.8) * fs)), n)
    bg = _band(_colored(n, rng, 1.0), 50, 6000, fs)
    noise = other / (np.std(other) + EPS) + 0.3 * bg / (np.std(bg) + EPS)
    return _mix(speech, noise, snr_db=6.0)


def _prep_voice(v, fs):
    """Đưa giọng mẫu về 16 kHz, cắt khoảng lặng hai đầu, chuẩn hóa."""
    v = resample(np.asarray(v, dtype=np.float64), fs, DEMO_FS)
    env = uniform_filter1d(np.abs(v), size=int(0.02 * DEMO_FS))
    idx = np.where(env > 0.05 * env.max())[0] if len(v) else []
    if len(idx):
        v = v[max(0, idx[0] - int(0.05 * DEMO_FS)): idx[-1] + int(0.1 * DEMO_FS)]
    v = v[: int(8 * DEMO_FS)]
    return v / (np.max(np.abs(v)) + EPS)


@st.cache_data(show_spinner=False)
def load_sample_voices():
    """Đọc giọng mẫu trong thư mục samples/ (nếu có)."""
    out = {}
    for name in ("giong_1", "giong_2", "giong_3", "giong_xen"):
        for ext in (".wav", ".mp3", ".flac", ".ogg"):
            fp = SAMPLE_DIR / f"{name}{ext}"
            if fp.exists():
                v, fs = sf.read(fp, dtype="float32", always_2d=True)
                out[name] = _prep_voice(v.mean(axis=1), fs)
                break
    return out


def make_demos(my_voice=None):
    """Sinh 3 kịch bản. Thứ tự ưu tiên giọng: giọng bạn tự ghi > giọng mẫu trong samples/ > giọng tổng hợp."""
    rng = np.random.default_rng()
    smp = load_sample_voices()
    synth = lambda f0, shift=1.0: synth_speech(DEMO_FS, DEMO_DUR, rng, f0=f0, shift=shift)  # noqa: E731
    if my_voice is not None:
        mains = [my_voice] * 3
        src = "giọng bạn vừa ghi"
    elif all(k in smp for k in ("giong_1", "giong_2", "giong_3")):
        mains = [smp["giong_1"], smp["giong_2"], smp["giong_3"]]
        src = "giọng đọc mẫu"
    else:
        mains = [synth(rng.uniform(105, 135)), synth(rng.uniform(110, 140)), synth(rng.uniform(105, 125))]
        src = "giọng tổng hợp (chưa có giọng mẫu)"
    other = smp.get("giong_xen")
    if other is None:
        other = synth(rng.uniform(190, 230), 1.18)
    demos = {DEMO_NAMES[0]: demo_street(mains[0], rng), DEMO_NAMES[1]: demo_room(mains[1], rng),
             DEMO_NAMES[2]: demo_babble(mains[2], other, rng)}
    return demos, src


# =============================================================================
# 6. BIỂU ĐỒ
# =============================================================================
C_IN, C_OUT = "#9aa5b1", "#1565c0"


def fig_waveform(x, y, fs):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    step = max(1, len(x) // 20000)
    t = np.arange(len(x))[::step] / fs
    ax.plot(t, x[::step], color=C_IN, lw=0.6, label="Bản gốc")
    ax.plot(t, y[::step], color=C_OUT, lw=0.6, alpha=0.85, label="Đã lọc")
    ax.set(xlabel="Thời gian (s)", ylabel="Biên độ", title="Dạng sóng miền thời gian (chồng trước / sau)")
    ax.set_xlim(0, len(x) / fs)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_psd(x, y, fs):
    nper = min(2048, len(x))
    f, Px = signal.welch(x, fs, nperseg=nper)
    _, Py = signal.welch(y, fs, nperseg=nper)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(f, 10 * np.log10(Px + EPS), color=C_IN, lw=1.0, label="Bản gốc")
    ax.plot(f, 10 * np.log10(Py + EPS), color=C_OUT, lw=1.0, label="Đã lọc")
    ax.axvspan(300, min(3400, fs / 2), color="#ffd54f", alpha=0.15, label="Dải thoại 300–3400 Hz")
    ax.set(xlabel="Tần số (Hz)", ylabel="PSD (dB/Hz)", title="Mật độ phổ công suất (Welch)")
    ax.set_xlim(0, min(fs / 2, 8000))
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_spectrogram(x, y, fs):
    nper = int(2 ** np.ceil(np.log2(0.032 * fs)))
    out = []
    for s in (x, y):
        f, t, S = signal.spectrogram(s, fs, nperseg=nper, noverlap=nper * 3 // 4)
        out.append((f, t, 10 * np.log10(S + EPS)))
    vmax = max(o[2].max() for o in out)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, (f, t, SdB), title in zip(axes, out, ("Trước khi lọc", "Sau khi lọc")):
        im = ax.pcolormesh(t, f, SdB, shading="auto", cmap="magma", vmin=vmax - 80, vmax=vmax)
        ax.set(title=f"Spectrogram – {title}", xlabel="Thời gian (s)")
        ax.set_ylim(0, min(fs / 2, 8000))
    axes[0].set_ylabel("Tần số (Hz)")
    fig.colorbar(im, ax=axes, label="dB", pad=0.01)
    return fig


def show_fig(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# =============================================================================
# 7. GIAO DIỆN STREAMLIT
# =============================================================================
def main():
    st.set_page_config(page_title="Lọc Nhiễu Âm Thanh", page_icon="🎧", layout="wide")
    st.title("🎧 Lọc Nhiễu Âm Thanh")
    st.caption("Adaptive Blind Audio Denoising – ước lượng nhiễu động MCRA, trừ phổ Berouti + Wiener, "
               "lọc thông dải thoại và lọc đa khe tự dò đỉnh ù. Không cần khoảng lặng ở đầu file.")

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚙️ Cấu hình")
        source = st.radio("Nguồn âm thanh", ["📁 Tải file lên", "🎙️ Ghi âm trực tiếp", "🧪 Demo thực tế"])
        mode = st.selectbox("Bộ lọc", MODES, index=0)
        events = st.checkbox("🚨 Triệt tiếng còi xe / chuông / bíp", value=True,
                             help="Dò các tông ngắn, biên độ không đổi (còi, chuông) mà bộ ước lượng nhiễu nền "
                                  "không kịp học. Áp dụng cùng bộ lọc trừ phổ.")
        with st.expander("Tham số nâng cao", expanded=False):
            alpha0 = st.slider("α₀ – hệ số trừ phổ Berouti", 1.0, 6.0, 2.0, 0.5,
                               help="Lớn hơn = trừ nhiễu mạnh hơn nhưng dễ méo giọng.")
            beta = st.slider("β – sàn phổ", 0.001, 0.10, 0.02, 0.001, format="%.3f",
                             help="Giữ lại một phần nhiễu nền để tránh musical noise.")
            a_dd = st.slider("Hệ số làm mượt Wiener (decision-directed)", 0.85, 0.995, 0.95, 0.005,
                             help="Lớn hơn = ít musical noise hơn nhưng phản ứng chậm ở đầu âm tiết.")
            floor_db = st.slider("Mức suy giảm tối đa (dB)", -40, -5, -20, 1,
                                 help="Giới hạn độ khoét sâu của bộ lọc – càng âm càng sạch nhưng kém tự nhiên.")
            notch_sens = st.slider("Ngưỡng dò đỉnh ù (dB)", 6.0, 20.0, 10.0, 0.5,
                                   help="Đỉnh phải nhô cao hơn nền xung quanh bao nhiêu dB mới bị cắt.")
        st.markdown("---")
        st.caption("Hỗ trợ .wav · .mp3 · .ogg · .flac – tự đưa về mono, fs ≥ 8 kHz, chuẩn hóa biên độ. "
                   f"File dài hơn {MAX_SECONDS} s sẽ được cắt bớt.")

    # ---------------- Nguồn dữ liệu ----------------
    x, fs, clean, label, demo_pick = None, None, None, "", None
    if source.startswith("📁"):
        up = st.file_uploader("Chọn file âm thanh", type=["wav", "mp3", "ogg", "flac"])
        if up is not None:
            try:
                x, fs, trimmed = load_audio(up.getvalue())
                label = up.name
                if trimmed:
                    st.warning(f"File dài hơn {MAX_SECONDS} s – chỉ xử lý {MAX_SECONDS} s đầu.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Không đọc được file này ({e}). Hãy thử định dạng .wav hoặc .flac.")
    elif source.startswith("🎙️"):
        if hasattr(st, "audio_input"):
            rec = st.audio_input("Bấm micro để ghi âm (lớp học, ngoài đường…), bấm lần nữa để dừng")
        else:
            rec = None
            st.error("Phiên bản Streamlit này chưa hỗ trợ st.audio_input – cần streamlit ≥ 1.40.")
        if rec is not None:
            try:
                x, fs, _ = load_audio(rec.getvalue())
                label = "ghi_am"
            except Exception as e:  # noqa: BLE001
                st.error(f"Không đọc được bản ghi âm ({e}).")
    else:
        with st.expander("🎙️ Dùng giọng của chính bạn cho demo (tùy chọn)"):
            st.caption("Ghi một câu ở nơi yên tĩnh, ví dụ: “Xin chào mọi người, hôm nay nhóm em thuyết trình về "
                       "lọc nhiễu âm thanh”. Ứng dụng sẽ trộn nhiễu vào chính giọng này để bạn nghe trước – sau.")
            if hasattr(st, "audio_input"):
                mv = st.audio_input("Ghi giọng mẫu", key="my_voice_rec")
                if mv is not None:
                    try:
                        v, vfs, _ = load_audio(mv.getvalue())
                        st.session_state["my_voice"] = _prep_voice(v, vfs)
                        st.success("Đã lưu giọng mẫu – bấm nút “Tạo 3 kịch bản demo” để dùng.")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Không đọc được bản ghi ({e}).")
        c1, c2 = st.columns([1, 3])
        with c1:
            if st.button("🎲 Tạo 3 kịch bản demo thực tế", type="primary"):
                st.session_state["demos"] = make_demos(st.session_state.get("my_voice"))
        demos = st.session_state.get("demos")
        if demos:
            demos, src = demos
            with c2:
                pick = st.radio("Chọn kịch bản", DEMO_NAMES, horizontal=True)
                st.caption(f"Giọng nói trong demo: {src}")
            x, clean = demos[pick]
            fs, label = DEMO_FS, pick.split(" – ")[0].replace(". ", "_")
            demo_pick = pick
        else:
            st.info("Bấm nút để sinh 3 mẫu 16 kHz: ngoài đường (xe cộ + còi), phòng kín có quạt + rè điện 50 Hz, "
                    "và có người khác xen ngang. Mỗi lần bấm sẽ sinh nhiễu ngẫu nhiên mới.")

    if x is None:
        st.stop()
    if len(x) < int(0.3 * fs):
        st.warning("Âm thanh quá ngắn (< 0,3 s) – hãy dùng đoạn dài hơn.")
        st.stop()

    focus = st.toggle("🗣️ Tách giọng chính – giảm giọng người khác xen ngang", value=(demo_pick == DEMO_NAMES[2]),
                      key=f"focus_{label}",
                      help="Lọc lược theo cao độ: giữ các hài của giọng nói chính (giọng to nhất), giảm phần còn "
                           "lại. Hiệu quả khi hai giọng có cao độ khác nhau (nam – nữ); không xóa hẳn được giọng "
                           "xen ngang.")

    # ---------------- Xử lý ----------------
    with st.spinner("Đang lọc nhiễu…"):
        y, info = process(x, fs, mode, alpha0, beta, a_dd, float(floor_db), notch_sens, events, focus)
        nr_db, snbr_in, snbr_out = evaluate(x, y, fs)
    y_out = safe_level(y)

    st.subheader("▶️ Nghe so sánh A/B")
    a, b = st.columns(2)
    with a:
        st.markdown("**Bản gốc**")
        st.audio(to_wav_bytes(x, fs), format="audio/wav")
    with b:
        st.markdown("**Bản đã lọc**")
        wav_out = to_wav_bytes(y_out, fs)
        st.audio(wav_out, format="audio/wav")
        st.download_button("⬇️ Tải file .wav đã lọc", wav_out,
                           file_name=f"{label.rsplit('.', 1)[0]}_da_loc.wav", mime="audio/wav")

    st.subheader("📊 Chỉ số đánh giá")
    st.caption("Không cần tín hiệu gốc – ước lượng từ phổ nhiễu MCRA (dùng được cho mọi file)")
    cols = st.columns(3)
    cols[0].metric("Mức giảm nhiễu nền – NR", f"{nr_db:.1f} dB",
                   help="NR = 10·log₁₀(Σλ̂_vào / Σλ̂_ra): tổng công suất nhiễu nền ước lượng giảm bao nhiêu dB.")
    cols[1].metric("SNR ước lượng (300–3400 Hz)", f"{snbr_out:.1f} dB", delta=f"{snbr_out - snbr_in:+.1f} dB",
                   help=f"SNR̂ = 10·log₁₀((ΣP_Y − Σλ̂)/Σλ̂) trong dải thoại. Trước lọc: {snbr_in:.1f} dB.")
    cols[2].metric("Tín hiệu", f"{len(x) / fs:.1f} s", delta=f"fs = {fs} Hz", delta_color="off")
    if clean is not None:
        st.caption("So với giọng sạch gốc – chỉ có ở demo, tính trong dải thoại 300–3400 Hz "
                   "(số nhỏ = mức cải thiện so với bản chưa lọc)")
        rm = reference_metrics(clean, x, y, fs)
        helps = {"SNR": "SNR = 10·log₁₀(Σs² / Σ(s − ŝ)²)",
                 "SegSNR": "SNR phân đoạn: trung bình SNR từng khung 32 ms, mỗi khung kẹp trong [−10; 35] dB",
                 "SI-SDR": "SI-SDR = 10·log₁₀(‖αs‖² / ‖αs − ŝ‖²), α = ⟨ŝ, s⟩ / ‖s‖² – không phụ thuộc âm lượng"}
        c2 = st.columns(3)
        for col, (name, (v_in, v_out)) in zip(c2, rm.items()):
            col.metric(name, f"{v_out:.1f} dB", delta=f"{v_out - v_in:+.1f} dB",
                       help=f"{helps[name]}. Trước lọc: {v_in:.1f} dB.")

    with st.expander("📐 Công thức các chỉ số đánh giá"):
        st.markdown(
            r"""
Ký hiệu: $s(n)$ – giọng sạch gốc, $\hat s(n)$ – tín hiệu cần đánh giá (bản gốc có nhiễu hoặc bản đã lọc),
$P_Y(k,l)=|Y(k,l)|^2$ – phổ công suất STFT, $\hat\lambda_d(k,l)$ – phổ nhiễu ước lượng bằng MCRA.
Mức cải thiện của mỗi chỉ số: $\Delta = \text{chỉ số}(\text{đã lọc}) - \text{chỉ số}(\text{bản gốc})$.

**Chỉ số không cần tín hiệu gốc**

$$\mathrm{NR} = 10\log_{10}\frac{\sum_{k,l}\hat\lambda_d^{\,\text{vào}}(k,l)}{\sum_{k,l}\hat\lambda_d^{\,\text{ra}}(k,l)}\ \ [\mathrm{dB}]$$

$$\widehat{\mathrm{SNR}} = 10\log_{10}\frac{\sum_{k\in\mathcal{B},\,l} P_Y(k,l) - \sum_{k\in\mathcal{B},\,l}\hat\lambda_d(k,l)}{\sum_{k\in\mathcal{B},\,l}\hat\lambda_d(k,l)}\ \ [\mathrm{dB}]$$

với $\mathcal{B}$ là các bin tần số trong dải thoại 300–3400 Hz. Đây là ước lượng nên chỉ có tính tham khảo.

**Chỉ số có tín hiệu gốc** (demo; $s$, $\hat s$ cùng được lọc thông dải 300–3400 Hz trước khi tính)

$$\mathrm{SNR} = 10\log_{10}\frac{\sum_n s^2(n)}{\sum_n \big(s(n)-\hat s(n)\big)^2}$$

$$\mathrm{SegSNR} = \frac{1}{M}\sum_{m=0}^{M-1} \mathrm{clip}_{[-10,\,35]}\left(10\log_{10}\frac{\sum_{n=mR}^{mR+N-1} s^2(n)}{\sum_{n=mR}^{mR+N-1}\big(s(n)-\hat s(n)\big)^2}\right)$$

với khung dài $N = 32$ ms, bước nhảy $R = N/2$ (chồng lấp 50 %).

$$\mathrm{SI\text{-}SDR} = 10\log_{10}\frac{\lVert \alpha s\rVert^2}{\lVert \alpha s-\hat s\rVert^2}, \qquad \alpha = \frac{\hat s^{\mathsf T} s}{\lVert s\rVert^2}$$

trong đó $s$ và $\hat s$ đã được trừ giá trị trung bình.

Tài liệu: P. C. Loizou, *Speech Enhancement: Theory and Practice*, 2013 (SNR, SegSNR);
J. Le Roux et al., "SDR – half-baked or well done?", ICASSP 2019 (SI-SDR).
"""
        )

    with st.expander("🔎 Các bước đã xử lý", expanded=bool(info["tones"])):
        for s in info["steps"]:
            st.markdown(f"- {s}")
        if info["tones"]:
            st.table([{"Tần số (Hz)": t["freq"], "Nhô hơn nền (dB)": t["prom"], "Loại": t["kind"]}
                      for t in info["tones"]])
        elif mode in (MODE_NOTCH, MODE_AUTO):
            st.markdown("- Không phát hiện đỉnh ù / tông cố định nào vượt ngưỡng.")

    st.subheader("📈 Biểu đồ trực quan")
    show_fig(fig_waveform(x, y, fs))
    show_fig(fig_psd(x, y, fs))
    show_fig(fig_spectrogram(x, y, fs))

    with st.expander("📘 Nguyên lý thuật toán"):
        st.markdown(
            r"""
**0. Mô hình và phân tích STFT.** $y(n)=x(n)+d(n)\ \Rightarrow\ Y(k,l)=X(k,l)+D(k,l)$, cửa sổ Hann dài
$N\approx 32$ ms, bước nhảy $N/4$ (chồng lấp 75 %). Ước lượng $\hat X(k,l)=G(k,l)\,Y(k,l)$, tổng hợp lại bằng
ISTFT (Overlap-Add).

**1. Ước lượng nhiễu động MCRA** (Cohen & Berdugo, 2002) – không cần khoảng lặng ở đầu file
- Làm mượt: $S_f(k,l)=\sum_{i=-1}^{1} b(i)\,|Y(k-i,l)|^2$, $b=[0{,}25;\,0{,}5;\,0{,}25]$;
  $\ S(k,l)=\alpha_s S(k,l-1)+(1-\alpha_s)S_f(k,l)$, $\alpha_s=0{,}8$.
- Cực tiểu trượt (Minimum Statistics): $S_{min}(k,l)=\min_{|l'-l|\le L/2} S(k,l')$, cửa sổ $L\approx 0{,}8$ s.
- Có tiếng nói: $I(k,l)=1$ nếu $S/S_{min}>\delta=5$; $\ p(k,l)=\alpha_p\,p(k,l-1)+(1-\alpha_p)\,I(k,l)$, $\alpha_p=0{,}2$.
- Cập nhật: $\tilde\alpha_d=\alpha_d+(1-\alpha_d)\,p$, $\ \hat\lambda_d(k,l)=\tilde\alpha_d\hat\lambda_d(k,l-1)
  +(1-\tilde\alpha_d)|Y(k,l)|^2$, $\alpha_d=0{,}95$; kẹp $1{,}2\,S_{min}\le\hat\lambda_d\le 1{,}6\,S_{min}$.
- Tinh chỉnh offline 2 lượt: ô có tiếng nói khi $\gamma=|Y|^2/\hat\lambda_d>4$, rồi
  $\hat\lambda_d'(k,l)=\dfrac{\sum_{l'} w\,|Y(k,l')|^2\,g(l-l')}{\sum_{l'} w\,g(l-l')}$, $w=(1-\text{speech})^2$,
  $g$ là cửa sổ Gauss $\sigma=0{,}5$ s.

**2. Trừ phổ Berouti** (1979)
- $\mathrm{SNR}_{seg}(l)=10\log_{10}\!\Big(\dfrac{\sum_k|Y(k,l)|^2}{\sum_k\hat\lambda_d(k,l)}-1\Big)$, kẹp trong $[-5;\,20]$ dB.
- $\alpha(l)=\max\!\big(1,\ \alpha_0-\tfrac{3}{20}\,\mathrm{SNR}_{seg}(l)\big)$;
  $\ \hat S_{ss}(k,l)=\max\!\big(|Y(k,l)|^2-\alpha(l)\hat\lambda_d(k,l),\ \beta\,\hat\lambda_d(k,l)\big)$.

**3. Hậu lọc Wiener, SNR tiên nghiệm kiểu decision-directed** (Ephraim & Malah, 1984)
- $\xi(k,l)=a\,\dfrac{G^2(k,l-1)\,|Y(k,l-1)|^2}{\hat\lambda_d(k,l)}+(1-a)\,\dfrac{\hat S_{ss}(k,l)}{\hat\lambda_d(k,l)}$,
  $\ G(k,l)=\max\!\Big(\dfrac{\xi}{1+\xi},\ G_{min}\Big)$.

**4. Lọc thông dải thoại.** Butterworth nguyên mẫu bậc 4 (bộ thông dải 300–3400 Hz bậc 8, dạng SOS), chạy hai
chiều `sosfiltfilt`: $H_{tổng}(e^{j\omega})=|H(e^{j\omega})|^2$ → pha bằng 0, không trễ nhóm.

**5. Lọc khe tự dò.** Tìm họ $k\cdot f_0$ ($f_0=50$ hoặc $60$ Hz) và tông cố định trên phổ trung vị theo thời gian
(nhô > ngưỡng so với nền ±4–20 Hz, xuất hiện trong phần lớn các khung). Mỗi đỉnh $f_c$ được cắt bằng
$H(z)=\dfrac{1-2\cos\omega_0 z^{-1}+z^{-2}}{1-2r\cos\omega_0 z^{-1}+r^2z^{-2}}$, $\omega_0=2\pi f_c/f_s$,
$Q=f_c/\Delta f$ (băng thông khe ~4 Hz), chạy hai chiều `filtfilt`.

**6. Triệt tiếng còi / chuông.** Trên STFT 64 ms, ô $(k,l)$ bị giảm 40 dB khi: là đỉnh phổ hẹp (nhô > 6 dB so với
trung vị 9 bin), đứng yên ±1 bin liên tục ≥ 0,2 s, độ lệch chuẩn biên độ < 2 dB trong 0,25 s, có ≥ 2 vạch
đồng thời và kéo dài < 3 s.

**7. Tách giọng chính (lọc lược theo cao độ).**
$\mathrm{score}(f_0,l)=\tfrac1H\sum_h A(hf_0,l)-\tfrac1H\sum_h A\big((h-\tfrac12)f_0,l\big)$, $A=\sqrt{|Y|}$.
Cao độ giọng chính là mode của $f_0$ trên toàn file; mỗi khung tìm $f_0$ trong $[0{,}75;\,1{,}33]\times f_0^{chính}$.
Mặt nạ $G=\max\!\big(e^{-d^2/2\sigma^2},\,G_{min}\big)$, $d=\big|\tfrac{f}{f_0}-\mathrm{round}\tfrac{f}{f_0}\big|f_0$,
$\sigma=0{,}15f_0$, $G_{min}=-6$ dB, giữ nguyên phần trên 2 kHz.
"""
        )


if __name__ == "__main__":
    main()
