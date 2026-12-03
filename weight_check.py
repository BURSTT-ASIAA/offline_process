#!/usr/bin/env python
'''
weight_check.py -- balance check of the 1st-stage (per FPGA) and 2nd-stage (per row) beamforming matrices

For each element (an input in the 1st stage, a row in the 2nd stage) the effective weight is
    x = |coefficient loaded at time T| x (current level of that element) / (intended weight)
A balanced matrix has all x equal. Reported per matrix:
    efficiency = (sum x)^2 / (N sum x^2)   (SNR fraction kept for equal-SNR, noise-dominated elements)
and the elements outside [1/tol, tol] x median.

1st stage (per FPGA):
    coefficients : burstt-log/bfm1/bfm-<time>-fpgaNNN.npz loaded at T (median |coef| over beams/channels)
    levels       : input voltage from the hourly FUS-spec/accum_spec (sqrt of power), per 50-MHz band
    intended     : wt_SEFD of the antCals.npz used (-b in the load command)
2nd stage (rows):
    coefficients : burstt-log/bfm2/bfm2-burstt15-ring0-*.npz loaded at T (mean |coef| per row)
    levels       : 1st-stage beam level per row. Measured from the nearest 4-bit ring dump before T and
                   carried to T with the level change predicted from the hourly spectra and the loaded
                   1st-stage matrices (beam noise power = sum_a |c_ba|^2 P_a), so no dump is needed at T.

syntax:
    weight_check.py [--time YYYYmmdd_HHMM | now] [--tol 1.5] [--eff 0.9] [--dump TIMESTAMP] [--order N] [-v]
exit status: 0 ok, 1 if any efficiency < --eff (usable from cron)
'''
import sys, os, glob, re, io, contextlib, datetime as dt
import numpy as np
sys.path.insert(0, '/data/kylin/bin')

LOG   = '/home/ubuntu/burstt-log'
BFMD  = '/data/rfsoc/python_zcu216/BFM'
SITE  = 'FUS'
CH0, CH1 = 768, 1792            # 300-700 MHz in the 2048-channel (0-800 MHz) spectra
NBAND = 8                       # 50-MHz bands

def parse_args(a):
    o = {'time':'now', 'tol':1.5, 'eff':0.9, 'dump':None, 'order':4, 'v':False}
    while a:
        k = a.pop(0)
        if k == '--time': o['time'] = a.pop(0)
        elif k == '--tol': o['tol'] = float(a.pop(0))
        elif k == '--eff': o['eff'] = float(a.pop(0))
        elif k == '--dump': o['dump'] = a.pop(0)
        elif k == '--order': o['order'] = int(a.pop(0))
        elif k == '-v': o['v'] = True
        else: sys.exit(__doc__)
    if o['time'] == 'now':
        o['T'] = dt.datetime.utcnow()
    else:
        o['T'] = dt.datetime.strptime(o['time'], '%Y%m%d_%H%M')
    return o

def latest_before(files, T, parse):
    best = None
    for f in files:
        t = parse(f)
        if t is not None and t <= T and (best is None or t > best[0]):
            best = (t, f)
    return best

def t_bfm1(f):
    m = re.search(r'bfm-(\d{8}_\d{6})-fpga', f)
    return dt.datetime.strptime(m.group(1), '%Y%m%d_%H%M%S') if m else None

def t_spec(f):
    m = re.search(r'accum_spec_(\d{8}_\d{6})_fpga', f)
    return dt.datetime.strptime(m.group(1), '%Y%m%d_%H%M%S') if m else None

def t_bfm2(f):
    m = re.search(r'ring0-(\d{6}_\d{6})-cal', f)
    return dt.datetime.strptime(m.group(1), '%y%m%d_%H%M%S') if m else None

def fpga_rows():
    from fpga_alias import site_ips
    return {ip.split('.')[-1]: r for r, ip in enumerate(site_ips[SITE])}

def load_bfm1(fid, T):
    b = latest_before(glob.glob('%s/bfm1/bfm-*-fpga%s.npz'%(LOG, fid)), T, t_bfm1)
    if b is None: return None
    d = np.load(b[1], allow_pickle=True)
    B = d['BFM'].astype(float)
    C = np.hypot(B[...,0], B[...,1])[:, ::-1, :]          # (beam, ant, chan), antenna flip undone
    cmd = str(d['attrs'].item().get('cmd', ''))
    return b[0], C, cmd

def load_spec(fid, T):
    s = latest_before(glob.glob('%s/FUS-spec/accum_spec_*_fpga%s.npz'%(LOG, fid)), T, t_spec)
    if s is None: return None
    P = 10**(np.load(s[1])['pow_dB']/10.)[:, CH0:CH1]      # (16, 1024) power, 300-700 MHz
    return s[0], P

def wt_sefd(cmd, fid):
    m = re.search(r'-b (\S+)', cmd)
    if not m: return np.ones(16), None
    fs = glob.glob('%s/%s/*fpga%s.*antCals.npz'%(BFMD, m.group(1), fid))
    if not fs: return np.ones(16), m.group(1)
    w = np.asarray(np.load(fs[0], allow_pickle=True)['wt_SEFD'], float)
    w[~np.isfinite(w) | (w <= 0)] = 1.
    return w, m.group(1)

def eff(x):
    x = np.asarray(x, float); x = x[np.isfinite(x) & (x > 0)]
    return (x.sum()**2/(len(x)*(x**2).sum())) if len(x) else np.nan

def bands(a):                                            # (..., 1024) -> (..., NBAND) median per band
    n = a.shape[-1]//NBAND
    return np.median(a[..., :n*NBAND].reshape(a.shape[:-1]+(NBAND, n)), axis=-1)

def first_stage(fid, T):
    b1 = load_bfm1(fid, T); sp = load_spec(fid, T)
    if b1 is None or sp is None: return None
    t1, C, cmd = b1; ts, P = sp
    wt, calid = wt_sefd(cmd, fid)
    c = bands(np.median(C, axis=0))                        # (16 ants, NBAND) median |coef| over beams
    v = np.sqrt(bands(P))                                  # input voltage
    live = np.median(c, axis=1) > 0
    x = c*v/wt[:, None]
    x = x/np.median(x[live], axis=0, keepdims=True)
    xa = np.median(x, axis=1); xa[~live] = np.nan
    beam_pow = np.einsum('bac,ac->bc', C**2, P)            # 1st-stage beam noise power (per beam, chan)
    level = np.sqrt(np.median(beam_pow))
    return dict(t_bfm=t1, t_spec=ts, cmd=cmd, cal=calid, x=xa, live=live, level=level,
                flags=[a for a in range(16) if not live[a]])

def dump_levels(ts, order):
    from packet_func import loadNode
    fs = sorted(glob.glob('/burstt1?/disk*/data/ring?.%s*.o%d.bin'%(ts, order)))
    fs = [f for f in fs if os.path.getsize(f) > 0]
    if not fs: return None
    with open(fs[0], 'rb') as fh, contextlib.redirect_stdout(io.StringIO()):
        spec, od = loadNode(fh, 0, 4096, nFPGA=16, bitwidth=4, get_order=True)
    re_ = np.asarray(np.ma.filled(spec, 0)).real
    return np.sqrt((re_**2).mean(axis=(1,2,3)))           # rms per FPGA slot (= physical row)

def latest_dump(T):
    ts = set()
    for f in glob.glob('/burstt1?/disk*/data/ring0.20*'):
        m = re.search(r'ring0\.(\d{8}_\d{6}Z(?:\.trig)?)\.o', f)
        if m: ts.add(m.group(1))
    best = None
    for s in ts:
        t = dt.datetime.strptime(s[:15], '%Y%m%d_%H%M%S')
        if t <= T and (best is None or t > best[0]): best = (t, s)
    return best

def main():
    o = parse_args(sys.argv[1:])
    T = o['T']; tol = o['tol']; bad = False
    rows = fpga_rows()
    print('weight_check at %s UTC (tolerance %.2fx, efficiency alarm < %.2f)'%(T.strftime('%Y-%m-%d %H:%M'), tol, o['eff']))
    # ---------------- 1st stage ----------------
    print('\n1st stage (per FPGA): effective input weight = |coef| x input voltage / wt_SEFD, rel. FPGA median')
    fs = {}
    for fid, r in sorted(rows.items(), key=lambda t: t[1]):
        res = first_stage(fid, T)
        if res is None: continue
        fs[r] = res
        x = res['x']; e = eff(x[res['live']])
        out = [(a, round(float(x[a]), 2)) for a in range(16) if res['live'][a] and (x[a] > tol or x[a] < 1/tol)]
        flag = '  <-- LOW' if e < o['eff'] else ''
        if e < o['eff']: bad = True
        print('  row%02d fpga%-3s eff %.3f  outliers %-28s flagged/zero %s%s'%(r, fid, e, out if out else '-', res['flags'], flag))
        if o['v']:
            print('        loaded %s (%s), spectra %s'%(res['t_bfm'].strftime('%m-%d %H:%M'), res['cmd'][res['cmd'].find('-t'):][:90], res['t_spec'].strftime('%m-%d %H:%M')))
    # ---------------- 2nd stage ----------------
    b2 = latest_before(glob.glob('%s/bfm2/bfm2-burstt15-ring0-*.npz'%LOG), T, t_bfm2)
    if b2 is None:
        print('\nno 2nd-stage matrix found before T'); return 1 if bad else 0
    d = np.load(b2[1], allow_pickle=True); M = d['BFM2'].astype(float)
    w = np.hypot(M[...,0], M[...,1]).mean(axis=(0,1))     # per row (axis 2)
    cal = re.search(r'cal_(\d{8}_\d{6}Z)', b2[1]).group(1)
    # row levels: dump (measured) carried to T with the predicted change
    if o['dump']:
        td = dt.datetime.strptime(o['dump'][:15], '%Y%m%d_%H%M%S'); dts = o['dump']
    else:
        ld = latest_dump(T)
        td, dts = (ld if ld else (None, None))
    g = np.full(16, np.nan); src = ''
    if dts:
        meas = dump_levels(dts, o['order'])
        if meas is not None:
            for r, res in fs.items():
                # predicted level at the dump time (matrices and spectra in force then) and at T
                fid = [f for f, rr in rows.items() if rr == r][0]
                rd = first_stage(fid, td)
                if rd is None or rd['level'] <= 0 or meas[r] <= 0: continue
                g[r] = meas[r]*res['level']/rd['level']
            src = 'dump %s (o%d) carried to T with the spectra'%(dts, o['order'])
    if not np.isfinite(g).any():
        for r, res in fs.items(): g[r] = res['level']
        src = 'predicted from spectra only (cross-row scale not verified by a dump)'
    use = (w > 0) & np.isfinite(g) & (g > 0)
    x = np.where(use, w*g, np.nan); x = x/np.nanmedian(x)
    e2 = eff(x[use])
    print('\n2nd stage: matrix loaded %s UTC (%s), row levels from %s'%(b2[0].strftime('%m-%d %H:%M'), cal, src))
    print('  row:              '+' '.join('%5d'%r for r in range(16)))
    print('  |coef| rel. med:  '+' '.join('%5.2f'%(v/np.median(w[w>0])) if v > 0 else '    -' for v in w))
    print('  level rel. med:   '+' '.join('%5.2f'%(v/np.nanmedian(g[use])) if np.isfinite(v) else '    -' for v in g))
    print('  effective weight: '+' '.join('%5.2f'%v if np.isfinite(v) else '    -' for v in x))
    out = [(r, round(float(x[r]), 2)) for r in range(16) if use[r] and (x[r] > tol or x[r] < 1/tol)]
    flag = '  <-- LOW' if e2 < o['eff'] else ''
    if e2 < o['eff']: bad = True
    print('  NS-combination efficiency %.3f   outlier rows %s%s'%(e2, out if out else '-', flag))
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
