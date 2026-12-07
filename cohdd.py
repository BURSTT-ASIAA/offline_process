"""
cohdd.py -- intra-channel coherent dedispersion for channelised complex baseband
that has ALREADY been incoherently dedispersed (channels shifted so that the
pulse is aligned at each channel's centre frequency).

Why this works on incoherently dedispersed data
-----------------------------------------------
The chirp used here,

    H(df) = exp( -i * 2*pi * 1e6 * K * DM * df^2 / (f0^2 * (f0 + df)) ),

has zero phase AND zero group delay at the channel centre (df = 0). It removes
only the smearing *within* each channel and does not move the channel centre.
So it composes with any channel-by-channel shift that aligned the channel
centres (incoherent dedispersion at the same DM).

If the incoherent shift was rounded to whole samples, or was done at a
different DM, or referenced the channel edge instead of the centre, pass the
leftover per-channel delay in `resid_delay_us` (see `residual_delays`). It is
applied as an exact fractional-sample phase ramp in the same FFT.

Conventions
-----------
* x: complex baseband, one row per channel. Sample interval tsamp_us
  (BURSTT: 2.56 us); channel bandwidth bw_mhz = 1/tsamp_us unless given.
* freqs_mhz: sky centre frequency of each channel.
* inv = +1: upper sideband (baseband frequency increases with sky frequency).
  inv = -1: spectrally inverted channel (= complex conjugate of the upper-
  sideband signal; the chirp is then exp(+i phi(-df))). Choosing the wrong
  inv reverses the quadratic chirp and smears the pulse by 2x the intra-channel
  smear, so the right choice is obvious on any bright pulse. BURSTT FUS BF256 and LTN/GRN RUDP64
  trigger data were inverted (inv = -1) in the Sep-2026 Crab/FRB04 work. Verify
  on a bright pulse with `pick_inversion`.
* numpy FFT convention: forward exp(-2 pi i f t). A delay tau multiplies the
  spectrum by exp(-2 pi i f tau).
* resid_delay_us: delay the pulse STILL has in each channel relative to the
  wanted alignment (positive = still late). It is removed (pulse advanced).
* Time is processed with overlap-save. The first and last `n_edge` samples of
  the output are affected by the zero padding beyond the data. The returned
  `n_edge` is the half-length of the intra-channel smear plus the largest
  |resid_delay|, in samples.

K = 4.148808e3 MHz^2 pc^-1 cm^3 s.
"""
import numpy as np

K_DM = 4.148808e3  # MHz^2 s / (pc cm^-3)


def smear_samples(freqs_mhz, dm, tsamp_us=2.56, bw_mhz=None):
    """Intra-channel dispersion smear (samples) per channel, full width."""
    f = np.asarray(freqs_mhz, float)
    bw = 1.0 / tsamp_us if bw_mhz is None else bw_mhz
    dt = K_DM * dm * (1 / (f - bw / 2) ** 2 - 1 / (f + bw / 2) ** 2)  # s
    return np.abs(dt) * 1e6 / tsamp_us


def residual_delays(freqs_mhz, dm, dm_incoh=None, fref_mhz=None,
                    applied_shift_samples=None, tsamp_us=2.56):
    """
    Leftover per-channel delay (us, positive = pulse still late) after an
    incoherent dedispersion. Two sources, both optional:
      * DM mismatch: incoherent dedispersion done at dm_incoh, wanted dm
        -> K (dm - dm_incoh) (f^-2 - fref^-2)
      * rounding: the exact delay at dm_incoh was d_k, but the data were shifted
        by applied_shift_samples[k] (integers) -> d_k - shift*tsamp.
        Needs fref_mhz (reference frequency of the incoherent dedispersion).
    """
    f = np.asarray(freqs_mhz, float)
    r = np.zeros_like(f)
    if dm_incoh is not None and dm_incoh != dm:
        r += K_DM * (dm - dm_incoh) * (f ** -2 - fref_mhz ** -2) * 1e6
    if applied_shift_samples is not None:
        d = K_DM * (dm if dm_incoh is None else dm_incoh) * (f ** -2 - fref_mhz ** -2) * 1e6
        r += d - np.asarray(applied_shift_samples, float) * tsamp_us
    return r


def chirp(nfft, freqs_mhz, dm, tsamp_us=2.56, inv=-1, bw_mhz=None,
          resid_delay_us=None, dtype=np.complex64):
    """Dedispersion transfer functions [nchan, nfft] in numpy FFT order."""
    f0 = np.asarray(freqs_mhz, float)[:, None]
    dfb = np.fft.fftfreq(nfft, d=tsamp_us)[None, :]   # baseband freq, MHz
    dfs = inv * dfb                                  # sky offset from centre
    phi = 2 * np.pi * 1e6 * K_DM * dm * dfs ** 2 / (f0 ** 2 * (f0 + dfs))
    # an inverted channel is the complex conjugate of the upper-sideband one:
    # frequency AND phase flip, hence the inv in the exponent as well.
    H = np.exp(-1j * inv * phi)
    if resid_delay_us is not None:
        tau = np.asarray(resid_delay_us, float)[:, None]
        H = H * np.exp(+2j * np.pi * dfb * tau)        # advance by tau
    return H.astype(dtype)


def coherent_dedisperse(x, freqs_mhz, dm, tsamp_us=2.56, inv=-1, time_axis=-1,
                        nfft=None, resid_delay_us=None, bw_mhz=None,
                        chan_block=64, margin=0.5, dtype=np.complex64):
    """
    Coherently dedisperse within each channel.

    x          : complex array, 2-D [nchan, ntime] (time_axis=-1) or
                 [ntime, nchan] (time_axis=0). Integer (e.g. int8 real/imag
                 already combined to complex) inputs are cast to `dtype`.
    freqs_mhz  : [nchan] sky centre frequency of each channel.
    dm         : target DM (pc cm^-3) for the intra-channel chirp. If the
                 incoherent shifts were made at a different DM (or rounded to
                 whole samples), pass the leftover channel-centre delays as
                 resid_delay_us = residual_delays(freqs, dm, dm_incoh, fref, shifts).
    inv        : +1 upper sideband, -1 inverted channels (see module doc).
    resid_delay_us : scalar or [nchan], us; positive = pulse still late.
    nfft       : FFT length for overlap-save; default = next power of two
                 >= max(16 * n_edge, 4096).
    margin     : overlap beyond half the smear, in units of the smear (default
                 0.5 -> ~1% rms difference from one FFT over the whole record,
                 0 -> ~1.5%, 2.0 -> ~0.5%; the residual is the slowly decaying
                 tail of the band-limited chirp).
    Returns (y, n_edge): y has the shape and axis order of x.
    """
    x = np.asarray(x)
    if time_axis in (0, -2) and x.ndim == 2:
        y, ne = coherent_dedisperse(x.T, freqs_mhz, dm, tsamp_us, inv, -1, nfft,
                                    resid_delay_us, bw_mhz, chan_block, margin, dtype)
        return y.T, ne
    nchan, nt = x.shape
    f = np.asarray(freqs_mhz, float)
    assert f.shape == (nchan,), "freqs_mhz must have one entry per channel"
    rd = None if resid_delay_us is None else np.broadcast_to(
        np.asarray(resid_delay_us, float), (nchan,))
    # overlap: half the smear plus margin for the slowly decaying (sinc-like)
    # tails of the band-limited chirp; `margin` = extra fraction of the smear
    half = int(np.ceil(smear_samples(f, dm, tsamp_us, bw_mhz).max() * (0.5 + margin))) + 16
    if rd is not None:
        half += int(np.ceil(np.abs(rd).max() / tsamp_us))
    if nfft is None:
        nfft = int(2 ** np.ceil(np.log2(max(16 * half, 4096))))
    if nfft <= 2 * half:
        raise ValueError(f"nfft={nfft} too short for overlap {2*half}")
    nval = nfft - 2 * half
    nblk = int(np.ceil(nt / nval))
    y = np.empty((nchan, nt), dtype)
    for c0 in range(0, nchan, chan_block):
        cs = slice(c0, min(c0 + chan_block, nchan))
        H = chirp(nfft, f[cs], dm, tsamp_us, inv, bw_mhz,
                  None if rd is None else rd[cs], dtype)
        xp = np.zeros((H.shape[0], nblk * nval + 2 * half), dtype)
        xp[:, half:half + nt] = x[cs]
        for b in range(nblk):
            s = b * nval
            seg = np.fft.ifft(np.fft.fft(xp[:, s:s + nfft], axis=-1) * H, axis=-1)
            e = min(nval, nt - s)
            y[cs, s:s + e] = seg[:, half:half + e]
    return y, half


def pick_inversion(x, freqs_mhz, dm, tsamp_us=2.56, time_axis=-1, resid_delay_us=None,
                   win=None):
    """
    Try inv = +1 and -1 on data containing a bright pulse. Returns a dict
    {inv: peak/median of the band-summed power}; the right inv gives the
    sharper peak. `win` = (start, stop) sample range to search (optional).
    """
    out = {}
    for inv in (+1, -1):
        y, _ = coherent_dedisperse(x, freqs_mhz, dm, tsamp_us, inv, time_axis,
                                   resid_delay_us=resid_delay_us)
        p = (np.abs(y) ** 2).sum(axis=0 if time_axis in (-1, 1) else 1)
        if win is not None:
            p = p[win[0]:win[1]]
        out[inv] = float(p.max() / np.median(p))
    return out


# ---------------------------------------------------------------- self test
def _selftest(dm=60.0, f_lo=400.0, nchan=32, tsamp_us=2.56, nexp=21, seed=1):
    """Disperse an impulse at full bandwidth, FFT-channelise (upper sideband),
    incoherently dedisperse with integer shifts, then run this module."""
    rng = np.random.default_rng(seed)
    bw = 1 / tsamp_us
    B = nchan * bw
    n = 2 ** nexp
    fc = f_lo + (nchan / 2) * bw                      # band centre (channel k centre = f_lo + k bw)
    fbb = np.fft.fftfreq(n, d=1 / B)                  # MHz, full-band baseband
    fsky = fc + fbb
    X = np.ones(n, complex)                           # impulse at t=0 ...
    phi = 2 * np.pi * 1e6 * K_DM * dm * (1 / fsky + (fsky - fc) / fc ** 2)  # delay rel. to fc
    xt = np.fft.ifft(X * np.exp(1j * phi))
    xt = np.roll(xt, n // 2)                          # ... moved to the middle
    xt += 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(n)
    # FFT filterbank: block of nchan samples -> nchan channels; channel k centre fc + (k - nchan/2) bw
    ch = np.fft.fftshift(np.fft.fft(xt.reshape(-1, nchan), axis=1), axes=1).T  # [nchan, ntime]
    freqs = fc + (np.arange(nchan) - nchan / 2) * bw
    d_us = K_DM * dm * (freqs ** -2 - fc ** -2) * 1e6
    sh = np.round(d_us / tsamp_us).astype(int)
    inc = np.stack([np.roll(ch[k], -sh[k]) for k in range(nchan)])
    rd = residual_delays(freqs, dm, fref_mhz=fc, applied_shift_samples=sh, tsamp_us=tsamp_us)

    def sharp(z, up=8):                               # band-limited (interpolated) peak / total
        Z = np.fft.fft(z, axis=1); m = Z.shape[1]
        P = np.zeros((Z.shape[0], m * up), complex)
        P[:, :m // 2] = Z[:, :m // 2]; P[:, -m // 2:] = Z[:, -m // 2:]
        p = (np.abs(np.fft.ifft(P, axis=1) * up) ** 2).sum(0)
        return p.max() / (np.abs(z) ** 2).sum()

    res = {"incoherent only": sharp(inc)}
    for inv in (+1, -1):
        y, ne = coherent_dedisperse(inc, freqs, dm, tsamp_us, inv=inv)
        res[f"coherent inv={inv:+d}"] = sharp(y)
        y2, _ = coherent_dedisperse(inc, freqs, dm, tsamp_us, inv=inv, resid_delay_us=rd)
        res[f"coherent inv={inv:+d} + frac"] = sharp(y2)
    # inverted-channel version of the same data (complex conjugate) -> needs inv=-1
    for inv in (+1, -1):
        y3, _ = coherent_dedisperse(np.conj(inc), freqs, dm, tsamp_us, inv=inv, resid_delay_us=rd)
        res[f"conj data, inv={inv:+d} + frac"] = sharp(y3)
    return res, float(smear_samples(freqs, dm, tsamp_us).max())


if __name__ == "__main__":
    r, sm = _selftest()
    print(f"max intra-channel smear {sm:.0f} samples")
    for k, v in r.items():
        print(f"{k:30s} pulse energy at the (interpolated) peak / total: {v:.3f}")
