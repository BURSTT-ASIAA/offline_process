#!/opt/python/miniconda3/envs/bursttda/bin/python
'''sbb_read.py: read the files of sbbw (single-beam voltages: -src sbb or -src beam).

  sbb_read.py FILES...  --info                      summary: span, gaps, flags, pointing changes
  sbb_read.py FILES...  --spec out.npz [--avg N]    mean power spectrum per block (or per N blocks)
  sbb_read.py FILES...  --dump T0 DUR out.npy       complex64 voltages (nsamp, 512) from T0 (unix or
                                                    YYYY-mm-ddTHH:MM:SS UTC) for DUR s; missing = 0
As a module (needs only numpy):
  r = SBBRing(files, norm_gain=True, drop_unformed=True); x, t = r.read(t_abs, n, chans=None)
  idx, hdrs, wts = scan(files); x, t0, info = load(idx, hdrs, t0, dur)
Files of several parts (disks) are merged by FPGA sample number; give all parts.
Outriggers (sbbw: 51200 frames x 512 ch per block) and FUS (fus_sbbw: 204800 frames x 128 ch per block, one order).
'''
import sys, os, glob, argparse
import numpy as np

FHDR = 4096
HDR = np.dtype({'names': ['magic', 'version', 'hdr_size', 'host', 'site', 'ring', 'kind', 'part', 'nparts', 'nchan',
                          'groups', 'block', 'packet_number', 'f0_mhz', 'df_mhz', 'tsamp', 't_open', 'shift', 'cmdline'],
                'formats': ['S8', '<u4', '<u4', 'S32', 'S16', '<i4', '<i4', '<i4', '<i4', '<u4', '<u4', '<u4', '<u4',
                            '<f8', '<f8', '<f8', '<f8', '<i4', 'S1024'],
                'offsets': [0, 8, 12, 16, 48, 64, 68, 72, 76, 80, 84, 88, 92, 96, 104, 112, 120, 128, 136],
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
_n = np.arange(16)
_nib = np.where(_n > 7, _n - 16, _n).astype(np.float32)
LUT = (_nib[np.arange(256) & 15] + 1j*_nib[np.arange(256) >> 4]).astype(np.complex64)   # byte -> re + i im


def scan(files):
    '''index of the data records (sorted by sample), file headers, weight records'''
    rows, hdrs, wts = [], {}, []
    for fn in files:
        with open(fn, 'rb') as f:
            h = np.frombuffer(f.read(FHDR), HDR)[0]
            if bytes(h['magic'])[:5] != b'SBBF1':
                print('%s: not an sbbw file' % fn)
                continue
            hdrs[fn] = h
            off = FHDR
            size = os.fstat(f.fileno()).st_size
            while off + 128 <= size:
                f.seek(off)
                r = np.frombuffer(f.read(128), REC)[0]
                if bytes(r['magic']) != b'SBBR':
                    print('%s: bad record at %d, stop' % (fn, off))
                    break
                pay = off + 128
                if pay + int(r['size']) > size:      # file cut short (writer stopped)
                    break
                if r['type'] == 1:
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
        _, u = np.unique(idx['sample0'], return_index=True)    # the same block twice (two runs): keep one
        idx = idx[np.sort(u)]
    return idx, hdrs, wts


def read_block(e, groups, nch=512):
    with open(e['file'], 'rb') as f:
        f.seek(int(e['off']))
        b = np.frombuffer(f.read(groups*nch), np.uint8)
    return LUT[b].reshape(groups, nch)


def parse_t(s):
    try:
        return float(s)
    except ValueError:
        from datetime import datetime, timezone
        return datetime.strptime(s, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc).timestamp()


def load(idx, hdrs, t0, dur):
    '''complex64 (nsamp, 512) from t0 for dur s (zeros where blocks are missing), the time of sample 0, the records'''
    h = next(iter(hdrs.values()))
    groups, ts, nch = int(h['groups']), float(h['tsamp']), int(h['nchan'])
    ref = idx[np.flatnonzero(idx['epoch_second'] > 0)[0]]
    s_start = int(ref['sample0'] + round((t0 - t_frame(ref))/ts))
    n = int(round(dur/ts))
    x = np.zeros((n, nch), np.complex64)
    use = idx[(idx['sample0'] + groups > s_start) & (idx['sample0'] < s_start + n)]
    for e in use:
        a = int(e['sample0']) - s_start
        blk = read_block(e, groups, nch)
        lo, hi = max(a, 0), min(a + groups, n)
        x[lo:hi] = blk[lo - a:hi - a]
    return x, t_frame(ref) + (s_start - int(ref['sample0']))*ts, use


def t_frame(e):
    '''absolute time of a record's first frame: epoch + 2 + sample0 x 2.56 us (as beamio)'''
    return e['epoch_second'] + 2 + e['sample0']*2.56e-6


def utc(t):
    import time
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(t)) + ('%.3f' % (t % 1))[1:] if np.isfinite(t) else 'nan'


def info(idx, hdrs, wts):
    for fn, h in hdrs.items():
        n = np.sum(idx['file'] == fn)
        print('%s: %s %s ring%d %s part %d/%d, %d blocks, %d ch from %.3f MHz' % (os.path.basename(fn), h['site'].decode(),
              h['host'].decode(), h['ring'], 'sbb' if h['kind'] == 0 else 'beam', h['part'], h['nparts'], n, h['nchan'],
              h['f0_mhz']))
    if not len(idx):
        return
    h = next(iter(hdrs.values()))
    groups = int(h['groups'])
    ds = np.diff(idx['sample0'].astype(np.int64))
    gaps = np.where(ds != groups)[0]
    span = (idx['sample0'][-1] - idx['sample0'][0] + groups)*float(h['tsamp'])
    print('blocks %d, %s .. %s UTC (%.1f s), %d gaps (%.1f s missing)' % (len(idx), utc(t_frame(idx[0])),
          utc(t_frame(idx[-1])), span, len(gaps), (np.sum(ds[gaps]) - len(gaps)*groups)*float(h['tsamp'])))
    print('flags: possibly overwritten %d, no beam formed %d' % (np.sum(idx['flags'] & 1 > 0), np.sum(idx['flags'] & 2 > 0)))
    key = 'wseq' if h['kind'] == 0 else 'beamid'
    ch = np.r_[0, np.where(np.diff(idx[key].astype(np.int64)) != 0)[0] + 1]
    print('%d pointing segments (%s changes):' % (len(ch), key))
    for i in ch[:30]:
        e = idx[i]
        print('   %s  %s %d  ra %.4f dec %.4f  l %+.4f m %+.4f%s' % (utc(t_frame(e)), key, e[key], e['ra'], e['dec'], e['l'],
              e['m'], '  rms %.2f clip %.3f' % (e['rms'], e['clip']) if h['kind'] == 0 else ''))
    if len(ch) > 30:
        print('   ...')
    if wts:
        nch = int(next(iter(hdrs.values()))['nchan'])
        cg = np.array([w['cgain'][:nch] for w in wts])
        print('%d weight records; coherent gain median %.2f, channels < 0.8: %.0f%%' % (len(wts), np.median(cg),
              100*np.mean(cg < 0.8)))


DT = 2.56e-6


class SBBRing:
    """beamio.Ring-like access to one ring of sbbw files (all parts): read(t0, n, chans) -> (complex64 [n, nch], t of
    the first frame). Frames are on the absolute grid t = epoch_second + 2 + sample0*2.56us (the outrigger convention of
    beamio: (pcnt - order)//2 frames). sbbd rounds (no floor truncation), so codes are used as they are (no +0.5 DC).
    self.rec: the block records (sample0, wseq/beamid, ra, dec, l, m, gain, rms, clip, flags); self.weights: weight
    records (wmeta incl. gain, coherent gain per channel)."""
    def __init__(self, files, norm_gain=False, drop_unformed=False):
        '''norm_gain: divide each block by its auto gain (sbb weights; the level then stays constant across weight
        updates); drop_unformed: return zeros for blocks with no beam formed (flags bit 1)'''
        files = sorted(sum([glob.glob(f) for f in files], []))
        self.rec, self.hdrs, self.weights = scan(files)
        if not len(self.rec):
            raise ValueError('no data blocks in %s' % files)
        h = next(iter(self.hdrs.values()))
        self.nch, self.nfr = int(h['nchan']), int(h['groups'])
        self.f0, self.df = float(h['f0_mhz']), float(h['df_mhz'])
        self.freq = self.f0 + self.df*np.arange(self.nch)
        self.kind = 'sbb' if h['kind'] == 0 else 'beam'
        self.ep = int(self.rec['epoch_second'][np.flatnonzero(self.rec['epoch_second'] > 0)[0]])
        self.frame0 = int(self.rec['sample0'][0])
        self.fr = self.rec['sample0'].astype(np.int64) - self.frame0
        self.gaps = np.flatnonzero(np.diff(self.fr) != self.nfr)
        self.t0 = self.ep + 2 + self.frame0*DT
        self.nframes = int(self.fr[-1]) + self.nfr
        self.mm = {fn: np.memmap(fn, dtype=np.uint8, mode='r') for fn in self.hdrs}
        g = self.rec['gain'].astype(np.float32)
        self.scale = np.ones(len(self.rec), np.float32)
        if norm_gain:
            self.scale = np.where(g > 0, 1/np.where(g > 0, g, 1), 1).astype(np.float32)
        if drop_unformed:
            self.scale[(self.rec['flags'] & 2) > 0] = 0

    def read(self, t0, n, chans=None):
        f0 = int(round((t0 - self.t0)/DT))
        out = np.zeros((n, self.nch if chans is None else len(chans)), np.complex64)
        k0 = max(int(np.searchsorted(self.fr, f0, side='right')) - 1, 0)
        for k in range(k0, len(self.fr)):
            a = int(self.fr[k])
            if a >= f0 + n:
                break
            lo, hi = max(a, f0), min(a + self.nfr, f0 + n)
            if hi <= lo:
                continue
            e = self.rec[k]
            p = self.mm[e['file']][int(e['off']):int(e['off']) + self.nfr*self.nch].reshape(self.nfr, self.nch)[lo - a:hi - a]
            out[lo - f0:hi - f0] = LUT[p if chans is None else p[:, chans]]
            if self.scale[k] != 1:
                out[lo - f0:hi - f0] *= self.scale[k]
        return out, self.t0 + f0*DT


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--info', action='store_true')
    ap.add_argument('--spec')
    ap.add_argument('--avg', type=int, default=1)
    ap.add_argument('--dump', nargs=3, metavar=('T0', 'DUR', 'OUT'))
    a = ap.parse_args()
    files = sorted(sum([glob.glob(f) for f in a.files], []))
    idx, hdrs, wts = scan(files)
    if a.info or not (a.spec or a.dump):
        info(idx, hdrs, wts)
    if a.spec:
        h = next(iter(hdrs.values()))
        groups, nch = int(h['groups']), int(h['nchan'])
        S, T = [], []
        for i in range(0, len(idx) - a.avg + 1, a.avg):
            p = np.zeros(nch)
            for e in idx[i:i + a.avg]:
                x = read_block(e, groups, nch)
                p += (x.real**2 + x.imag**2).mean(axis=0)
            S.append(p/a.avg)
            T.append(t_frame(idx[i]))
        f = float(h['f0_mhz']) + float(h['df_mhz'])*np.arange(nch)
        np.savez(a.spec, spec=np.array(S), t_unix=np.array(T), freq_mhz=f, ra=idx['ra'][::a.avg], dec=idx['dec'][::a.avg],
                 beamid=idx['beamid'][::a.avg], wseq=idx['wseq'][::a.avg])
        print('%s: %d spectra' % (a.spec, len(S)))
    if a.dump:
        x, t0, use = load(idx, hdrs, parse_t(a.dump[0]), float(a.dump[1]))
        np.save(a.dump[2], x)
        print('%s: %s from %s UTC, %d blocks' % (a.dump[2], x.shape, utc(t0), len(use)))
