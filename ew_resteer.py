#!/usr/bin/env python
'''ew_resteer.py: re-steer the 16 first-stage (zcu216, EW) beams of each row toward a direction (2026-12-23).

The recorded beams of a row are B = D x (x: the row's calibrated antenna voltages). A beam toward the EW direction
l (direction cosine in the array frame) is y = sum_c w[ch, c] B_c with the regularized weights
    w = s D^H (D D^H + eps lmax)^-1,    s_a = exp(-2 pi i pos_a l / lam)
(as pulse_beamform.py, confirmed on KMN with the Crab GP of 2026-12-17). D is the steering matrix of the first stage:
    -t pos, pos_* (e.g. pos_rfi):  D[c, a] = exp(-2 pi i pos_a sin(th_c) / lam),
                                   sin(th_c) = lam400/(16 sep) (c + beam0), then + theta_off (deg)
                                   (zcu216_writeBFM_log.py; beam0 -7.5 unless --beam0). The RFI projection of
                                   pos_rfi and flagged antennas (--file_flag) are not in the model: they change a
                                   few directions only.
    -t idt:                        D = reversed identity: recorded word c is antenna 15-c (the 16 "beams" are the
                                   antennas; measured on the FUS IDT Sun capture 2026-12-20 02:01Z, where the Sun at
                                   l +0.46 peaks at -0.45 with D = identity)
beam0, theta_off, the type and the antenna positions (--aconf) come from the zcu216 bfm1 logs in effect at the time.

    import ew_resteer as ER
    ei = ER.ew_setup(t_unix)                       # first-stage parameters from the bfm1 logs
    az, el, l, m = ER.source_lm(src, t_unix, site) # the source in the station's array frame (bf64_bfm2)
    w, g, q = ER.ew_weights(fMHz, l, ei)           # (nch, 16) weights, coherent gain, requantization-noise gain
    y = ER.apply(spec, w)                          # (..., 16, nch) -> (..., nch)
'''
import os, re, shlex
from glob import glob
from datetime import datetime, timezone
import numpy as np

C = 2.998e8
LAM400 = C/400e6
NB = 16
BFM1_DIRS = ['/data/burstt-log/bfm1', '/home/ubuntu/burstt-log/bfm1']
ACONF_DIRS = ['/data/burstt-config', '/data/rfsoc/python_zcu216', '/home/ubuntu/rfsoc/python_zcu216', '']


def bfm1_dir():
    for d in BFM1_DIRS:
        if os.path.isdir(d):
            return d
    return BFM1_DIRS[0]


def ew_setup(t_unix, bfm1dir=None, fpgas=None, sep_default=1.0, beam0=None, theta_off=None, verbose=True):
    '''first-stage parameters in effect at t_unix: dict(type 'pos'|'idt', beam0, theta_off, pos (centred, m), sep, logs).
    For each FPGA the latest bfm1 log before t_unix is used. FPGAs whose latest log is more than 2 days from the median
    of those times are left out (retired FPGAs, and test FPGAs reloaded since, e.g. fpga223 at FUS); fpgas (a list of
    last octets) selects them explicitly. The most common type/beam0/theta_off wins; a disagreement is reported.
    beam0, theta_off: override the logs.'''
    bfm1dir = bfm1dir or bfm1_dir()
    last = {}
    for f in glob(os.path.join(bfm1dir, 'bfm-*-fpga*.npz')):
        m_ = re.match(r'bfm-(\d{8}_\d{6})-fpga(\d+)\.npz$', os.path.basename(f))
        if not m_ or (fpgas is not None and int(m_.group(2)) not in fpgas):
            continue
        tl = datetime.strptime(m_.group(1), '%Y%m%d_%H%M%S').replace(tzinfo=timezone.utc).timestamp()
        if tl < t_unix and tl > last.get(m_.group(2), (0, ''))[0]:
            last[m_.group(2)] = (tl, f)
    notes = []
    if last:
        tmed = np.median([v[0] for v in last.values()])
        drop = sorted(k for k, v in last.items() if abs(v[0] - tmed) > 2*86400)
        if drop:
            notes.append('bfm1 logs of fpga %s left out (more than 2 days from the others)' % ','.join(drop))
        last = {k: v for k, v in last.items() if k not in drop}
    pars = []
    for k, (tl, f) in sorted(last.items()):
        try:
            cmd = shlex.split(np.load(f, allow_pickle=True)['attrs'].item()['cmd'])
        except Exception:
            continue
        g = lambda o, d: cmd[cmd.index(o) + 1] if o in cmd else d
        tp = g('-t', 'pos')
        b0 = g('--beam0', None)
        b0 = float(b0) if b0 is not None else (-7.5 if tp.startswith('pos') else None)
        ac, pos = g('--aconf', None), None
        if ac:
            for d_ in ACONF_DIRS:
                fa = os.path.join(d_, ac)
                if os.path.isfile(fa):
                    pos = np.loadtxt(fa, usecols=(1,))
                    break
        pars.append(dict(fpga=k, log=os.path.basename(f), type=('pos' if tp.startswith('pos') else tp), cmdtype=tp,
                         beam0=b0, theta_off=float(g('--theta_off', 0.)), pos=pos))
    out = dict(type='pos', beam0=-7.5, theta_off=0., pos=None, logs=[q['log'] for q in pars],
               cmdtypes=sorted({q['cmdtype'] for q in pars}))
    if pars:
        key = lambda q: (q['type'], q['beam0'], q['theta_off'])
        keys = [key(q) for q in pars]
        best = max(set(keys), key=keys.count)
        if len(set(keys)) > 1:
            notes.append('the FPGAs differ in (type, beam0, theta_off): %s; using %s (%d of %d)'
                         % (sorted(set(keys), key=str), best, keys.count(best), len(keys)))
        out['type'], out['beam0'], out['theta_off'] = best
        poss = [q['pos'] for q in pars if q['pos'] is not None and key(q) == best]
        if poss:
            out['pos'] = poss[0]
            if any(len(p_) != len(poss[0]) or np.abs(p_ - poss[0]).max() > 1e-6 for p_ in poss):
                notes.append('the rows have different antenna position files; using the first')
    else:
        notes.append('no bfm1 log before the data in %s: assuming -t pos, beam0 -7.5, theta_off 0' % bfm1dir)
    if out['type'] not in ('pos', 'idt'):
        raise ValueError('first-stage type %s (%s) cannot be re-steered' % (out['type'], out['logs'][:2]))
    if beam0 is not None:
        out['beam0'] = float(beam0)
    if theta_off is not None:
        out['theta_off'] = float(theta_off)
    pos = out['pos'] if out['pos'] is not None else np.arange(NB)*sep_default
    pos = np.sort(np.asarray(pos, float))
    out['pos'] = pos - pos.mean()
    out['sep'] = float(np.median(np.diff(out['pos'])))
    out['notes'] = notes
    if verbose:
        for n_ in notes:
            print('ew_resteer: NOTE: ' + n_)
    return out


def col_sin(c, ei):
    '''sin(theta) of first-stage column c (real); for -t idt not defined'''
    x = LAM400/(NB*ei['sep'])*(np.asarray(c, float) + ei['beam0'])
    return np.sin(np.arcsin(np.clip(x, -1, 1)) + np.radians(ei['theta_off'])) if ei['theta_off'] else x


def l_to_col(l, ei):
    '''first-stage column (real) pointing at direction cosine l (None for -t idt)'''
    if ei['type'] == 'idt':
        return None
    x = np.sin(np.arcsin(np.clip(l, -1, 1)) - np.radians(ei['theta_off'])) if ei['theta_off'] else l
    return x/(LAM400/(NB*ei['sep'])) - ei['beam0']


def source_lm(src, t_unix, site, radec=None):
    '''(az, el, l, m) of a source (name: Sun, Moon, SIMBAD/pulsar names; or radec=(ra_deg, dec_deg)) at t_unix in
    the array frame of station site (getStationConfig code: FUS, LTN, GRN, KMN; rotation included)'''
    import sys
    for d_ in ('/data/burstt-config', '/home/ubuntu/shwang/script', '/data/monitor/script'):   # getStationConfig.py
        if os.path.isfile(os.path.join(d_, 'getStationConfig.py')):
            if d_ not in sys.path:
                sys.path.append(d_)
            break
    import bf64_bfm2
    if radec is None:
        ra, dec, _ = bf64_bfm2.resolve_source(src, t_unix)
    else:
        ra, dec = radec
    return bf64_bfm2.radec_to_lm(site, ra, dec, t_unix)


def ew_weights(fMHz, l, ei, eps=0.01):
    '''(nch, 16) weights toward direction cosine l, the coherent gain per channel toward l (1: an ideal 16-antenna
    beam) and the requantization-noise gain sum |w|^2'''
    lam = C/(np.asarray(fMHz, float)*1e6)
    pos = ei['pos']
    sv = np.exp(-2j*np.pi*pos[None, :]*l/lam[:, None])                                    # (ch, a)
    if ei['type'] == 'idt':
        D = np.broadcast_to(np.eye(NB, dtype=complex)[::-1], (len(lam), NB, NB))            # word c = antenna 15-c
    else:
        sb = col_sin(np.arange(NB), ei)
        D = np.exp(-2j*np.pi*pos[None, None, :]*sb[None, :, None]/lam[:, None, None])   # (ch, c, a)
    A = D @ np.conj(np.transpose(D, (0, 2, 1)))
    ev = np.linalg.eigvalsh(A)[:, -1]
    A = A + eps*ev[:, None, None]*np.eye(NB)[None]
    rhs = np.einsum('fca,fa->fc', D, np.conj(sv))
    w = np.conj(np.linalg.solve(A, rhs[..., None])[..., 0])                               # w = s D^H A^-1 (numpy 1 and 2)
    gain = np.abs(np.einsum('fc,fca,fa->f', w, D, np.conj(sv)))/len(pos)
    return w.astype(np.complex64), gain, np.sum(np.abs(w)**2, axis=1)


def apply(spec, w, beam_axis=-2):
    '''beam toward the weights' direction: spec (..., 16, nch) [beam axis -2, channels last] -> (..., nch);
    a masked array keeps the channel mask of its first beam'''
    d = np.ma.getdata(spec)
    if beam_axis != -2:
        d = np.moveaxis(d, beam_axis, -2)
    y = np.einsum('...bc,cb->...c', d, w.astype(d.dtype) if np.iscomplexobj(d) else w)
    if np.ma.isMaskedArray(spec):
        mk = np.ma.getmaskarray(spec)
        if beam_axis != -2:
            mk = np.moveaxis(mk, beam_axis, -2)
        return np.ma.array(y, mask=mk[..., 0, :])
    return y


def describe(ei, l=None):
    s = 'first stage -t %s%s, theta_off %g deg, EW spacing %.2f m, %d bfm1 log(s)' % (
        '/'.join(ei.get('cmdtypes') or [ei['type']]), '' if ei['type'] == 'idt' else ', beam0 %g' % ei['beam0'],
        ei['theta_off'], ei['sep'], len(ei['logs']))
    if l is not None and ei['type'] != 'idt':
        s += '; l %+.4f = column %.2f' % (l, l_to_col(l, ei))
    return s
