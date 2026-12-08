"""
ipfb.py -- turn BURSTT critically sampled coarse PFB channels (0.390625 MHz, 2.56 us frames) back into
a contiguous complex baseband time series, e.g. as input for a software correlator.

F-engine (FUS BF256 and the RUDP64 outriggers): CASPER pfb_fir_generic, 4 taps, Hamming, fwidth 1,
4096-pt real FFT at 1.6 GS/s. One frame = 4096 ADC samples = 2.56 us; channel width DF = 0.390625 MHz.

Channel k at baseband offset u (channel widths, |u| <= 1/2) holds sky frequency k+u+n for every integer n,
with the channel response A(u+n):   Y_k(u) = g_k * sum_n A(u+n) S_{k+n}(u)
(n = 0 the wanted signal, n = +-1 aliases from the neighbouring channels).

Main entry point:
    x = synthesize(y, method='adiv')          # y: (nframes, nch) complex channel voltages
  - output: complex baseband, nch*DF MS/s (nch*0.390625 MHz sample rate), len = nframes*nch
  - time:   output sample j is at t_frame0 + j*TF/nch (TF = 2.56 us); t_frame0 = time of y[0]
            (pulse_beamform vcache: tsec + tfirst_r; per-channel windows: put them on one grid with common_grid)
  - freq:   baseband 0 Hz = band centre = (f_first + f_last)/2 of the channel centres; increasing with sky freq
  - inv=-1 (default) conjugates the input: FUS and outrigger trigger data are spectrally inverted
  - processed as overlap-save blocks of L frames (default 4096) with ov frames of overlap on each side, so the
    stream is continuous; ov=0 gives independent (circular) blocks
Methods (per fine bin, after an FFT along time):
  adiv   : divide by A(u), floored at `floor` (default; removes the +-2.56 us side peaks of the
           cross-correlation, ~2% S/N cost)
  naive  : no correction (= channels joined as recorded; side peaks 0.21 at +-2.56 us in cross-correlation)
  flat   : divide by sqrt(sum_n A(u+n)^2) (whitens the noise; cross-correlation side peaks ~0.07 remain)
  wiener : solve Y = C S across channels for every u (C[k,k+n] = A(u+n)), regularised by eps
           (best S/N on beamformed data, side peaks up to ~0.03 remain)
"""
import numpy as np

N = 4096          # ADC samples per frame
TAPS = 4
TF = 2.56e-6      # s per frame
DF = 0.390625     # MHz per channel


def casper_coeffs(taps=TAPS, n=N):
    L = taps * n
    i = np.arange(L)
    return np.hamming(L) * np.sinc(i / n - taps / 2)


_RESP = {}


def response(L, nmax=2, taps=TAPS, n=N):
    """A(u+m) for u = fftfreq(L) (channel widths), m = -nmax..nmax. Returns ((2*nmax+1, L) real, u),
    normalised to A(0) = 1, linear phase of the 2-frame filter delay removed. Cached per L."""
    key = (L, nmax, taps, n)
    if key not in _RESP:
        h = casper_coeffs(taps, n)
        M = n * L
        H = np.fft.fft(h, M)                  # bin q <-> q/M cycles/sample <-> u = q/L channels
        u = np.fft.fftfreq(L) * 1.0
        out = []
        for m in range(-nmax, nmax + 1):
            q = np.round((u + m) * L).astype(int) % M
            v = H[q] * np.exp(2j * np.pi * (u + m) * (taps * n / 2) / n)
            out.append(v.real)
        A = np.array(out)
        _RESP[key] = (A / A[nmax][0], u)
    return _RESP[key]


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


def correct(Yf, A, method='adiv', floor=0.05, eps=1e-2):
    """Per-fine-bin correction of (..., L, K) fine spectra (fft order in u)."""
    if method == 'naive':
        return Yf
    if method == 'adiv':
        return Yf / np.maximum(A[A.shape[0]//2], floor)[:, None]
    if method == 'flat':
        return Yf / np.sqrt((A ** 2).sum(0))[:, None]
    if method == 'wiener':
        return wiener(Yf, A, eps)
    raise ValueError('unknown method %r' % method)


def stitch(Sf):
    """(..., L, K) fine spectra (fft order in u) -> (..., K*L) global spectrum in fft order, 0 Hz at the band
    centre (channel k occupies [k*L, (k+1)*L) of the frequency-ordered spectrum, centre at k*L + L/2)."""
    L, K = Sf.shape[-2:]
    s = np.fft.fftshift(Sf, axes=-2)                  # u from -0.5 up
    s = np.moveaxis(s, -1, -2)                        # (..., K, L)
    g = s.reshape(*s.shape[:-2], K * L)
    return np.fft.ifftshift(g, axes=-1)


def synth_block(y, method='adiv', floor=0.05, eps=1e-2, A=None):
    """One block (L frames, K channels; already conjugated if needed) -> L*K complex samples, sample 0 at
    frame 0 of the block. Circular in time (used by synthesize)."""
    L = y.shape[0]
    if A is None:
        A, _ = response(L)
    return np.fft.ifft(stitch(correct(np.fft.fft(y, axis=0), A, method, floor, eps)))


def synthesize(y, L=4096, ov=128, method='adiv', inv=-1, floor=0.05, eps=1e-2, dtype=np.complex64):
    """Continuous complex baseband time series from channel voltages y (nframes, K): overlap-save blocks of
    L frames, keeping the central L - 2*ov frames of each. Output length nframes*K at K*DF MS/s; sample j at
    t_frame0 + j*TF/K; 0 Hz = band centre. Frames outside the data are taken as zero."""
    y = np.asarray(y)
    if inv == -1:
        y = np.conj(y)
    nf, K = y.shape
    step = L - 2 * ov
    if step <= 0:
        raise ValueError('L must exceed 2*ov')
    A, _ = response(L)
    nblk = -(-nf // step)
    yp = np.zeros((nblk * step + 2 * ov, K), y.dtype)
    yp[ov:ov + nf] = y
    out = np.empty(nblk * step * K, dtype)
    for b in range(nblk):
        x = synth_block(yp[b * step:b * step + L], method, floor, eps, A)
        # the block's time origin is frame f0 = b*step - ov; channel k's mixing frequency about the band centre is
        # (k + 1/2 - K/2) channel widths, i.e. that many turns per frame, so relative to frame 0 the block is off by
        # exp(i pi f0 (1 - K)) (a sign flip for odd f0 when K is even)
        f0 = b * step - ov
        if (f0 * (1 - K)) % 2:
            x = -x
        out[b * step * K:(b + 1) * step * K] = x[ov * K:(ov + step) * K]
    return out[:nf * K]


def common_grid(y, tfirst_r, t0_r, nframes, chans=None):
    """Put channel windows that start at different times (pulse_beamform per-channel windows, e.g. outrigger
    rings: y (nwin, nch), tfirst_r (nch,) s relative to tsec) on one grid of nframes frames starting at t0_r
    (same tsec). The offsets must be whole frames plus one common fraction; returns (y_grid, frac) where grid
    frame j holds the sample taken at t0_r + (j - frac)*TF (apply frac as a time shift after synthesis, or put
    it in the delay model). Frames outside a channel's window are zero."""
    tf = np.atleast_1d(np.asarray(tfirst_r, float))
    chans = np.arange(y.shape[1]) if chans is None else np.asarray(chans)
    x = (t0_r - tf[chans])/TF if tf.size > 1 else np.full(len(chans), (t0_r - tf[0])/TF)
    n = np.round(x).astype(np.int64); fr = x - n
    if np.ptp(fr) > 1e-6:
        raise ValueError('fractional frame offsets differ between channels (%.2e)' % np.ptp(fr))
    out = np.zeros((nframes, len(chans)), y.dtype)
    for j, k in enumerate(chans):
        a = max(0, -n[j]); b = min(nframes, y.shape[0] - n[j])
        if b > a:
            out[a:b, j] = y[n[j] + a:n[j] + b, k]
    return out, float(np.median(fr))


def synthesize_full(y, method='adiv', inv=-1, floor=0.05, eps=1e-2, nfft=None):
    """Reference: one FFT over the whole record (no blocks), length nfft >= nframes (zero-padded)."""
    y = np.conj(y) if inv == -1 else np.asarray(y)
    nf, K = y.shape
    L = nfft or nf
    A0, u0 = response(8192)
    u = np.fft.fftfreq(L)
    A = np.array([np.interp(u, np.fft.fftshift(u0), np.fft.fftshift(a)) for a in A0])
    Yf = np.fft.fft(y, n=L, axis=0)
    return np.fft.ifft(stitch(correct(Yf, A, method, floor, eps)))[:nf * K]
