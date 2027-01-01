#!/usr/bin/env python3
"""burstt_sbi: reader for BURSTT single-beam intensity files (*.sbi), FUS station.

Needs only numpy (matplotlib for the --plot option). Python >= 3.7.

One .sbi file stream = one beam, one frequency "order" (50 MHz, 128 coarse channels of 390.625 kHz),
power spectra (float32) at a fixed time and frequency resolution, written in 5-minute files.
A full 300-700 MHz recording is 8 streams (orders 0..7), one per (host, ring).

Quick use
---------
    import burstt_sbi as B
    q = B.SBIRing('data/FUS_sbi_burstt16_ring0_o0_*.sbi')      # one order (all its 5-min files)
    print(q)                                                    # summary
    p, t0 = q.read_all()          # float32 [nbins, nchan] power, start time (unix) of bin 0; missing = NaN
    q.freq, q.tbin, q.times(len(p), t0)                         # channel centres (MHz), bin time (s), bin times

    m = B.MultiOrder('data/*.sbi')                              # all orders together, sorted in frequency
    p, t0 = m.read(m.t0, 60.0)                                  # 60 s of the full band

Command line
------------
    python burstt_sbi.py FILES... --info
    python burstt_sbi.py FILES... --plot out.png [--t0 T] [--dur 30] [--tavg 8] [--favg 1]
    python burstt_sbi.py FILES... --npz out.npz  [--t0 T] [--dur 30] [--tavg 1] [--favg 1]
(T: unix time or YYYY-mm-ddTHH:MM:SS UTC; default: start of the data)
"""
import os, sys, glob, time
import warnings
import numpy as np
warnings.filterwarnings('ignore', r'(All-NaN|Mean of empty|Degrees of freedom)')

__version__ = '1.0.3 (2026-12-13)'
DT = 2.56e-6          # FPGA frame (spectrum) interval of the 390.625-kHz channels, s
FHDR = 4096           # file header bytes
HDR = np.dtype({'names': ['magic', 'version', 'hdr_size', 'host', 'site', 'ring', 'kind', 'part', 'nparts', 'nchan',
                          'groups', 'block', 'packet_number', 'f0_mhz', 'df_mhz', 'tsamp', 't_open', 'shift', 'cmdline',
                          'nint', 'nfft', 'fbin', 'inv', 'dtype'],
                'formats': ['S8', '<u4', '<u4', 'S32', 'S16', '<i4', '<i4', '<i4', '<i4', '<u4', '<u4', '<u4', '<u4',
                            '<f8', '<f8', '<f8', '<f8', '<i4', 'S1024', '<i4', '<i4', '<i4', '<i4', '<i4'],
                'offsets': [0, 8, 12, 16, 48, 64, 68, 72, 76, 80, 84, 88, 92, 96, 104, 112, 120, 128, 136, 1160, 1164,
                            1168, 1172, 1176],
                'itemsize': FHDR})
REC = np.dtype({'names': ['magic', 'type', 'flags', 'block', 'seqno', 'size', 'sample0', 't_unix', 'epoch_second',
                          'pps_count', 'wseq', 'beamid', 'ra', 'dec', 'l', 'm', 'gain', 'rms', 'clip', 't_write'],
                'formats': ['S4', '<u4', '<u4', '<i4', '<u8', '<u8', '<u8', '<f8', '<u4', '<u4', '<u4', '<i4', '<f4',
                            '<f4', '<f4', '<f4', '<f4', '<f4', '<f4', '<f8'],
                'offsets': [0, 4, 8, 12, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 96],
                'itemsize': 128})
WMETA = np.dtype({'names': ['seq', 'flags', 't_ref', 'ra', 'dec', 'l', 'm', 'gain', 't_written', 'note'],
                  'formats': ['<u4', '<u4', '<f8', '<f8', '<f8', '<f8', '<f8', '<f8', '<f8', 'S64'],
                  'offsets': [0, 4, 8, 16, 24, 32, 40, 48, 56, 64], 'itemsize': 128})
FLAG_OVERWRITTEN, FLAG_NO_BEAM, FLAG_FLOOR = 1, 2, 4


def _files(spec):
    if isinstance(spec, str):
        spec = [spec]
    out = []
    for s in spec:
        g = glob.glob(os.path.expanduser(s))
        out += g if g else ([s] if os.path.exists(s) else [])
    return sorted(set(out))


def parse_time(s):
    """unix seconds (number or string) or 'YYYY-mm-ddTHH:MM:SS[.f]' UTC -> unix seconds"""
    try:
        return float(s)
    except (TypeError, ValueError):
        from datetime import datetime, timezone
        fmt = '%Y-%m-%dT%H:%M:%S.%f' if '.' in s else '%Y-%m-%dT%H:%M:%S'
        return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()


def utc(t):
    """unix seconds -> 'YYYY-mm-dd HH:MM:SS.sss' UTC"""
    if not np.isfinite(t):
        return 'nan'
    ms = int(round(t*1000))
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(ms//1000)) + '.%03d' % (ms % 1000)


def scan(files):
    """index of the intensity records of the files (sorted by FPGA sample, duplicates dropped), the file headers,
    the weight (pointing) records"""
    rows, hdrs, wts = [], {}, []
    for fn in files:
        with open(fn, 'rb') as f:
            h = np.frombuffer(f.read(FHDR), HDR)[0]
            if bytes(h['magic'])[:5] != b'SBBF1':
                print('%s: not an SBB/SBI file, skipped' % fn, file=sys.stderr)
                continue
            if int(h['kind']) != 2:
                print('%s: a voltage (.sbb) file, not intensity; skipped' % fn, file=sys.stderr)
                continue
            hdrs[fn] = h
            off, size = FHDR, os.fstat(f.fileno()).st_size
            while off + 128 <= size:
                f.seek(off)
                r = np.frombuffer(f.read(128), REC)[0]
                if bytes(r['magic']) != b'SBBR':
                    print('%s: bad record at byte %d, rest of file skipped' % (fn, off), file=sys.stderr)
                    break
                pay = off + 128
                if pay + int(r['size']) > size:          # last record cut short (writer stopped)
                    break
                if r['type'] == 3:
                    rows.append((fn, pay) + tuple(r[k] for k in REC.names[1:]))
                elif r['type'] == 2:
                    f.seek(pay)
                    b = f.read(int(r['size']))
                    wts.append(dict(file=fn, wmeta=np.frombuffer(b[:128], WMETA)[0],
                                    cgain=np.frombuffer(b[128:128 + 2048], '<f4').copy()))
                off = pay + int(r['size'])
    dt = np.dtype([('file', object), ('off', '<i8')] + [(k, REC.fields[k][0]) for k in REC.names[1:]])
    idx = np.array(rows, dtype=dt)
    if len(idx):
        idx = idx[np.argsort(idx['sample0'], kind='stable')]
        _, u = np.unique(idx['sample0'], return_index=True)
        idx = idx[np.sort(u)]
    return idx, hdrs, wts


class SBIRing:
    """All files of one intensity stream (one host, ring and order).

    files: list of paths or glob pattern(s).
    norm_gain (default True): divide each block by gain^2. The beam's digital gain is adjusted automatically when the
        pointing is updated (every 60 s); this keeps the power scale constant across updates.
    drop_unformed (default True): blocks recorded while no beam was formed (source below 5 deg elevation) -> NaN.

    Attributes: nchan, freq (MHz, centre of each channel, ascending), df (MHz), tbin (s), nfft, fbin, nint,
    t0 / t1 (unix start / end of the data), nbins, rec (per-block records: time, pointing ra/dec, gain, flags),
    weights (pointing records), host, ring, order.
    """

    def __init__(self, files, norm_gain=True, drop_unformed=True):
        files = _files(files)
        if not files:
            raise FileNotFoundError('no files')
        self.rec, self.hdrs, self.weights = scan(files)
        if not len(self.rec):
            raise ValueError('no intensity records in %d file(s)' % len(files))
        hs = list(self.hdrs.values())
        h = hs[0]
        for k in ('nchan', 'groups', 'nint', 'nfft', 'fbin', 'f0_mhz', 'ring', 'host'):
            if any(x[k] != h[k] for x in hs):
                raise ValueError('files of different streams or settings (%s differs); open each stream separately' % k)
        self.host, self.ring = h['host'].decode(), int(h['ring'])
        self.nchan, self.nbb, self.nint = int(h['nchan']), int(h['groups']), int(h['nint'])
        self.nfft, self.fbin = max(int(h['nfft']), 1), max(int(h['fbin']), 1)
        self.f0, self.df = float(h['f0_mhz']), float(h['df_mhz'])
        self.freq = self.f0 + self.df*np.arange(self.nchan)
        self.order = int(round((self.freq.min() - 300.0)//50))
        self.bpv = 2 if int(h['dtype']) == 2 else 4      # bytes per value: float16 (default since 2026-12-13) or float32
        self.vdt = '<f2' if self.bpv == 2 else '<f4'
        self.fpb = self.nint*self.nfft                       # frames per bin
        self.tbin = self.fpb*DT
        ok = np.flatnonzero(self.rec['epoch_second'] > 0)
        self.ep = int(self.rec['epoch_second'][ok[0]])
        self.frame0 = int(self.rec['sample0'][0])
        self.t0 = self.ep + 2 + self.frame0*DT
        self.bi = (self.rec['sample0'].astype(np.int64) - self.frame0)//self.fpb      # first bin of each block
        self.nbins = int(self.bi[-1]) + self.nbb
        self.t1 = self.t0 + self.nbins*self.tbin
        self._mm = {fn: np.memmap(fn, dtype=np.uint8, mode='r') for fn in self.hdrs}
        g = self.rec['gain'].astype(np.float64)
        self.scale = np.ones(len(self.rec), np.float32)
        if norm_gain:
            self.scale = np.where(g > 0, 1/np.where(g > 0, g, 1)**2, 1).astype(np.float32)
        if drop_unformed:
            self.scale[(self.rec['flags'] & FLAG_NO_BEAM) > 0] = np.nan

    def __repr__(self):
        ngap = int(np.sum(np.diff(self.bi) != self.nbb))
        return ('<SBIRing %s ring%d order %d: %d ch %.3f-%.3f MHz (%.2f kHz), %.4f-ms bins, %s .. %s UTC '
                '(%.1f s, %d blocks, %d gaps), nfft %d nint %d fbin %d, %s>' % (
                    self.host, self.ring, self.order, self.nchan, self.freq[0], self.freq[-1], self.df*1e3,
                    self.tbin*1e3, utc(self.t0), utc(self.t1), self.t1 - self.t0, len(self.rec), ngap,
                    self.nfft, self.nint, self.fbin, 'float16' if self.bpv == 2 else 'float32'))

    def times(self, nbins, t_start):
        """start time (unix) of each of nbins bins from t_start; add tbin/2 for bin centres"""
        return t_start + self.tbin*np.arange(nbins)

    def read(self, t_start, duration=None, nbins=None, chans=None):
        """power from t_start (unix or UTC string) for duration s (or nbins bins):
        (float32 [nbins, nchan or len(chans)], start time of bin 0). Missing data = NaN."""
        t_start = parse_time(t_start)
        if nbins is None:
            nbins = int(round(duration/self.tbin))
        b0 = int(round((t_start - self.t0)/self.tbin))
        nc = self.nchan if chans is None else len(chans)
        out = np.full((nbins, nc), np.nan, np.float32)
        k0 = max(int(np.searchsorted(self.bi, b0, side='right')) - 1, 0)
        for k in range(k0, len(self.bi)):
            a = int(self.bi[k])
            if a >= b0 + nbins:
                break
            lo, hi = max(a, b0), min(a + self.nbb, b0 + nbins)
            if hi <= lo:
                continue
            e = self.rec[k]
            p = self._mm[e['file']][int(e['off']):int(e['off']) + self.nbb*self.nchan*self.bpv].view(self.vdt)
            p = p.reshape(self.nbb, self.nchan)[lo - a:hi - a]
            out[lo - b0:hi - b0] = (p if chans is None else p[:, chans])*self.scale[k]
        return out, self.t0 + b0*self.tbin

    def read_all(self, chans=None):
        return self.read(self.t0, nbins=self.nbins, chans=chans)

    def pointing(self):
        """per block: start time (unix), ra, dec (J2000 deg), gain, flags"""
        r = self.rec
        return dict(t=self.t0 + self.bi*self.tbin, ra=r['ra'].astype(float), dec=r['dec'].astype(float),
                    gain=r['gain'].astype(float), flags=r['flags'].astype(int))


class MultiOrder:
    """Several streams (orders) of the same recording, read together on a common time grid and sorted in frequency.
    All streams must have the same tbin. files: paths or glob pattern(s) of all .sbi files; they are grouped into
    streams by (host, ring, order). Keyword arguments go to SBIRing."""

    def __init__(self, files, **kw):
        groups = {}
        for fn in _files(files):
            with open(fn, 'rb') as f:
                h = np.frombuffer(f.read(FHDR), HDR)[0]
            if bytes(h['magic'])[:5] != b'SBBF1' or int(h['kind']) != 2:
                continue
            groups.setdefault((h['host'].decode(), int(h['ring']), float(h['f0_mhz'])), []).append(fn)
        if not groups:
            raise FileNotFoundError('no .sbi files')
        self.rings = sorted([SBIRing(v, **kw) for v in groups.values()], key=lambda r: r.freq[0])
        tb = set(round(r.tbin, 12) for r in self.rings)
        if len(tb) > 1:
            raise ValueError('streams with different bin times: %s' % sorted(tb))
        self.tbin = self.rings[0].tbin
        self.freq = np.concatenate([r.freq for r in self.rings])
        self.order = np.concatenate([np.full(r.nchan, r.order) for r in self.rings])
        self.t0 = min(r.t0 for r in self.rings)
        self.t1 = max(r.t1 for r in self.rings)

    def __repr__(self):
        return '<MultiOrder %d streams, %d ch %.2f-%.2f MHz, %s .. %s UTC>\n  ' % (
            len(self.rings), len(self.freq), self.freq[0], self.freq[-1], utc(self.t0), utc(self.t1)) + \
            '\n  '.join(repr(r) for r in self.rings)

    def read(self, t_start, duration=None, nbins=None):
        """(float32 [nbins, total channels], start time of bin 0), missing = NaN. Each stream is read from its bin
        nearest to t_start; the streams' bin edges can differ by up to half a bin (each stream's own times are exact:
        rings[i].read)."""
        t_start = parse_time(t_start)
        if nbins is None:
            nbins = int(round(duration/self.tbin))
        return np.concatenate([r.read(t_start, nbins=nbins)[0] for r in self.rings], axis=1), t_start


def channel0_mask(freq, df_coarse=0.390625):
    """True for channels whose range touches a multiple of 50 MHz (the first coarse channel of each order). At FUS these
    carry a narrow, constant, clock-locked tone (strong at 300 and 400 MHz) and should be masked."""
    f = np.asarray(freq)
    d = np.abs(f - 50*np.round(f/50))
    return d < df_coarse


def _avg(p, ta, fa):
    n = (p.shape[0]//ta)*ta
    m = (p.shape[1]//fa)*fa
    return np.nanmean(np.nanmean(p[:n, :m].reshape(n//ta, ta, m//fa, fa), 3), 1)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='BURSTT .sbi intensity reader (v%s)' % __version__)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--info', action='store_true', help='summary of each stream and the pointing')
    ap.add_argument('--plot', help='waterfall + band-averaged time series + spectrum, PNG')
    ap.add_argument('--npz', help='save power, freq, time to an .npz file')
    ap.add_argument('--t0', help='start (unix or YYYY-mm-ddTHH:MM:SS UTC); default: start of data')
    ap.add_argument('--dur', type=float, default=30.0, help='seconds (default 30)')
    ap.add_argument('--tavg', type=int, default=1, help='average this many bins')
    ap.add_argument('--favg', type=int, default=1, help='average this many channels')
    a = ap.parse_args(argv)
    m = MultiOrder(a.files)
    if a.info or not (a.plot or a.npz):
        print(m)
        for r in m.rings[:1]:
            pt = r.pointing()
            ch = np.r_[0, np.flatnonzero(np.diff(r.rec['wseq'].astype(np.int64)) != 0) + 1]
            print('pointing updates (%s): %d; first ra %.4f dec %.4f, last ra %.4f dec %.4f; blocks with no beam: %d' % (
                r.host, len(ch), pt['ra'][0], pt['dec'][0], pt['ra'][-1], pt['dec'][-1],
                int(np.sum(pt['flags'] & FLAG_NO_BEAM > 0))))
    if a.plot or a.npz:
        t0 = parse_time(a.t0) if a.t0 else m.t0
        p, ts = m.read(t0, a.dur)
        p[:, channel0_mask(m.freq)] = np.nan
        p = _avg(p, a.tavg, a.favg)
        f = _avg(m.freq[None, :], 1, a.favg)[0]
        t = ts + m.tbin*a.tavg*np.arange(p.shape[0])
        if a.npz:
            np.savez(a.npz, power=p, freq_mhz=f, t_unix=t, tbin=m.tbin*a.tavg)
            print('%s: power %s, %s UTC, %.3f-ms bins' % (a.npz, p.shape, utc(ts), m.tbin*a.tavg*1e3))
        if a.plot:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            bp = np.nanmedian(p, 0)
            z = p/bp - 1
            fig, ax = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw=dict(width_ratios=[4, 1], height_ratios=[1, 3]))
            ax[0, 0].plot(t - ts, np.nanmean(z, 1), lw=.6)
            ax[0, 0].set_ylabel('band mean, rel.')
            v = np.nanpercentile(z, [2, 98])
            ax[1, 0].imshow(z.T, aspect='auto', origin='lower', vmin=v[0], vmax=v[1], cmap='viridis',
                            extent=(0, t[-1] - ts + m.tbin*a.tavg, f[0], f[-1]), interpolation='nearest')
            ax[1, 0].set_xlabel('s after %s UTC' % utc(ts))
            ax[1, 0].set_ylabel('MHz')
            ax[1, 1].plot(bp, f, lw=.6)
            ax[1, 1].set_ylim(f[0], f[-1])
            ax[1, 1].set_xlabel('median power')
            ax[0, 1].axis('off')
            fig.tight_layout()
            fig.savefig(a.plot, dpi=110)
            print('%s written' % a.plot)


if __name__ == '__main__':
    main()
