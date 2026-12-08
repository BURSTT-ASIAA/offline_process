"""
ipfb.py -- invert BURSTT critically sampled coarse PFB channels (0.390625 MHz, 2.56 us frames)
back into a contiguous complex baseband time series, and test the auto-correlation.

F-engine: CASPER pfb_fir_generic, 4 taps, Hamming, fwidth 1, 4096-pt real FFT at 1.6 GS/s
(bf32a16x16t7_2026-09-14_1403.fpg). One frame = 4096 ADC samples = 2.56 us.

Channel k at baseband offset u (in channel widths, |u| <= 1/2) contains sky frequency k+u+n
for every integer n, with the channel response A(u+n):
    Y_k(u) = g_k * sum_n A(u+n) S_{k+n}(u)
n = 0 is the wanted signal, n = +-1 the aliases from the neighbouring channels.

Methods (all per block of L frames, FFT along time -> fine bins u_l = l/L):
  naive   : place each channel's fine bins at k+u and IFFT (no correction)
  flat    : divide each fine bin by sqrt(sum_n A(u+n)^2)   (whitens noise; does not undo aliasing)
  wiener  : solve Y = C S along k for every u (C[k,k+n] = A(u+n)), Wiener-regularised
Inverted (lower-sideband) channels must be conjugated first (inv = -1), as in cohdd.py.
"""
import numpy as np

N = 4096          # ADC samples per frame
TAPS = 4


def casper_coeffs(taps=TAPS, n=N):
    L = taps * n
    i = np.arange(L)
    return np.hamming(L) * np.sinc(i / n - taps / 2)


def response(L, nmax=2, taps=TAPS, n=N):
    """A(u+m) for u = fftfreq(L) (channel widths), m = -nmax..nmax. Returns (2*nmax+1, L) real,
    normalised to A(0) = 1. Linear phase of the 2-frame filter delay removed."""
    h = casper_coeffs(taps, n)
    M = n * L
    H = np.fft.fft(h, M)                  # bin q <-> q/M cycles/sample <-> u = q/L channels
    u = np.fft.fftfreq(L) * 1.0           # in channel widths, [-0.5, 0.5)
    out = []
    for m in range(-nmax, nmax + 1):
        q = np.round((u + m) * L).astype(int) % M
        v = H[q] * np.exp(2j * np.pi * (u + m) * (taps * n / 2) / n)   # remove delay of taps*n/2 samples
        out.append(v.real)
    A = np.array(out)
    return A / A[nmax][0], u


def to_fine(y, L):
    """y: (nframes, nch) complex -> (nblk, L, nch) fine spectra (FFT along time, per block)."""
    nblk = y.shape[0] // L
    return np.fft.fft(y[:nblk * L].reshape(nblk, L, -1), axis=1)


def wiener(Yf, A, eps=1e-2, nmax=2, kpad=None):
    """Yf: (..., L, K) fine spectra; A: (2*nmax+1, L). Deconvolve along k."""
    K = Yf.shape[-1]
    Kp = kpad or 2 ** int(np.ceil(np.log2(K + 2 * nmax + 2)))
    kap = np.arange(Kp)
    G = np.zeros((A.shape[1], Kp), complex)
    for j, m in enumerate(range(-nmax, nmax + 1)):
        G += A[j][:, None] * np.exp(2j * np.pi * kap[None, :] * m / Kp)
    W = np.conj(G) / (np.abs(G) ** 2 + eps * np.max(np.abs(G) ** 2))
    F = np.fft.fft(Yf, n=Kp, axis=-1)
    return np.fft.ifft(F * W, axis=-1)[..., :K]


def stitch(Sf):
    """(..., L, K) fine spectra (fft order in u) -> (..., K*L) global spectrum, frequency increasing."""
    L, K = Sf.shape[-2:]
    s = np.fft.fftshift(Sf, axes=-2)                  # u from -0.5 up
    s = np.moveaxis(s, -1, -2)                        # (..., K, L)
    g = s.reshape(*s.shape[:-2], K * L)               # channel k occupies [k*L, (k+1)*L): centre at k*L + L/2
    return np.fft.ifftshift(g, axes=-1)               # so that ifft gives baseband about the band centre


def synthesize(y, L=4096, method='wiener', inv=-1, A=None, eps=1e-2):
    """Contiguous complex time series at K*0.390625 MS/s (block-wise; blocks of L frames)."""
    x = np.conj(y) if inv == -1 else y
    if A is None:
        A, _ = response(L)
    Yf = to_fine(x, L)
    if method == 'flat':
        Yf = Yf / np.sqrt((A ** 2).sum(0))[None, :, None]
    elif method == 'wiener':
        Yf = wiener(Yf, A, eps)
    return np.fft.ifft(stitch(Yf), axis=-1).reshape(-1)
