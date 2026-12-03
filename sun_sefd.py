#!/usr/bin/env python
'''
sun_sefd.py -- per-antenna SEFD400 maps from Sun 1stcal covariances (save_eigenmode .eigen.h5)

Steps
  1. read the Sun 1stcal files (SEFD400, coeff, tauGeo, EWoff/NSoff, localip)
  2. fringe test: for every within-row baseline, coherence over time of the baseline phase
       R_sun = |< exp(i(phi - 2 pi f dtau_geo)) >_t|   (follows the Sun)
       R_raw = |< exp(i phi) >_t|                      (fixed / terrestrial source)
     channels with median R_sun > --rth and R_sun > R_raw are kept ("Sun-clean")
  3. rescale the pipeline Sun flux (default 50/70 sfu at 410/610 MHz) to the RSTN quiet-Sun flux
  4. file quality cut, median over the transit files (|EW| < --ew), per-band medians over clean channels
  5. outputs: <out>.npz, <out>_map.png, <out>_fringe.png, <out>.txt

SEFD400 = SEFD * (400/f)^2 per antenna (Jy). The fringe test needs the Sun to move: give it files
spanning >~ 20 deg in EW (default: all files that pass the quality cut, --fringe-ew 60).

examples
  sun_sefd.py ~/kylin/241212_new_bf256/16bit_300m_261203/sun/ --rstn 29.5,47
  sun_sefd.py 'sun/1stcal_20261203_0[1-3]*Z.eigen.h5' extra/1stcal_20261203_030002Z.eigen.h5 --rstn auto --date 20261203
'''
import numpy as np, h5py, glob, os, sys, argparse, json

SFU = 1e4   # Jy


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', help='directories, globs or .eigen.h5 files')
    p.add_argument('--ew', type=float, default=16., help='transit window |EW| (deg) for the SEFD median [16]')
    p.add_argument('--fringe-ew', type=float, default=60., help='|EW| limit for files used in the fringe test [60]')
    p.add_argument('--rth', type=float, default=0.7, help='R_sun threshold for a Sun-clean channel [0.7]')
    p.add_argument('--qual', type=float, default=0., help='drop files whose antenna pattern (array median divided out) deviates by more than this, median |dlog10| at 400-500 MHz; 0 = 1.3 x the median over files [0]')
    p.add_argument('--pipe-flux', default='50,70', help='Sun flux (sfu) at 410,610 MHz used by save_eigenmode [50,70]')
    p.add_argument('--rstn', default=None, help="RSTN quiet-Sun flux (sfu) at 410,610 MHz, e.g. 29.5,47; 'auto' = SWPC json; omit = no rescale")
    p.add_argument('--date', default=None, help='YYYYmmdd for --rstn auto (default: from the file names)')
    p.add_argument('--band', type=float, default=50., help='band width (MHz) [50]')
    p.add_argument('--flim', default='300,700', help='band edges range (MHz) [300,700]')
    p.add_argument('--dead', type=float, default=3., help='dead/weak if > this x band median in the low bands [3]')
    p.add_argument('-o', '--out', default='sun_sefd', help='output prefix [sun_sefd]')
    p.add_argument('--vmax', type=float, default=None, help='color scale max (MJy)')
    return p.parse_args()


def find_files(inputs):
    fs = []
    for x in inputs:
        x = os.path.expanduser(x)
        if os.path.isdir(x):
            fs += glob.glob(os.path.join(x, '*.eigen.h5'))
        else:
            fs += glob.glob(x)
    fs = [f for f in set(fs) if f.endswith('.eigen.h5')]
    return sorted(fs, key=os.path.basename)


def tstamp(fn):
    return os.path.basename(fn).split('_', 1)[1][:16]       # YYYYmmdd_HHMMSSZ


def rstn_auto(date):
    '''median over stations of the SWPC noon flux at 410/610 MHz within +-2 days of date'''
    import urllib.request, datetime
    url = 'https://services.swpc.noaa.gov/json/solar-radio-flux.json'
    try:
        js = json.load(urllib.request.urlopen(url, timeout=15))
    except Exception as e:
        sys.exit('RSTN auto: cannot fetch %s (%s); give --rstn 410,610 by hand' % (url, e))
    d0 = datetime.datetime.strptime(date, '%Y%m%d').date()
    v = {410: [], 610: []}
    used = []
    for ent in js:
        t = str(ent.get('time_tag', ''))[:10]
        try:
            d = datetime.date.fromisoformat(t)
        except ValueError:
            continue
        if abs((d - d0).days) > 2:
            continue
        for det in ent.get('details', []):
            fq = det.get('frequency'); fl = det.get('flux')
            q = str(det.get('observed_quality', '')).lower()
            if fq in (410, 610) and fl not in (None, '', -1) and 'uncertain' not in q:
                v[fq].append(float(fl)); used.append((t, ent.get('common_name', ent.get('station', '?')), fq, fl))
    if not v[410] or not v[610]:
        sys.exit('RSTN auto: no 410/610 MHz values near %s; give --rstn by hand' % date)
    for u in used:
        print('  RSTN', *u)
    return np.median(v[410]), np.median(v[610])


def load(fn, need_coeff):
    f = h5py.File(fn, 'r')
    lip = [x.decode() if isinstance(x, bytes) else str(x) for x in f.attrs['localip']]
    order = np.array([int(l.split('.')[-1]) - 8 for l in lip])    # physical row of each file row
    nrow = len(lip)
    S = f['SEFD400'][()]
    if 'SEFD400.mask' in f:
        S = np.where(f['SEFD400.mask'][()], np.nan, S)
    d = dict(fr=f['freq'][()], S=S, order=order, nrow=nrow,
             EW=np.degrees(f['EWoff'][0]), NS=np.degrees(f['NSoff'][0]))
    if need_coeff:
        tg = f['tauGeo'][()][:, 0]
        nA = 16 * nrow
        bi, bj = np.triu_indices(nA, 1)
        same = (bi // 16) == (bj // 16)
        idx = np.where(same)[0]
        d['coeff'] = f['coeff'][idx, :]          # within-row baselines, file order
        d['dtau'] = tg[bi[idx]] - tg[bj[idx]]
        d['bl'] = np.stack([bi[idx], bj[idx]], 1)
    f.close()
    return d


def to_phys(S, order):
    '''(nAnt, nChan) in file row order -> (nRowPhys, 16, nChan)'''
    out = np.full((order.max() + 1, 16, S.shape[-1]), np.nan)
    for k, r in enumerate(order):
        out[r] = S[16 * k:16 * k + 16]
    return out


def main():
    a = get_args()
    files = find_files(a.inputs)
    if not files:
        sys.exit('no .eigen.h5 files')
    f410p, f610p = [float(x) for x in a.pipe_flux.split(',')]
    lo, hi = [float(x) for x in a.flim.split(',')]

    # ---- pass 1: SEFD400 cubes + geometry, file quality
    D = [load(fn, False) for fn in files]
    fr = D[0]['fr']
    names = [tstamp(fn) for fn in files]
    EW = np.array([d['EW'] for d in D])
    cube = np.array([to_phys(d['S'], d['order']) for d in D])      # (nt, nrow, 16, nchan)
    # quality: antenna-to-antenna pattern of each file (array-median spectrum divided out, so the
    # overall time trend from the element-pattern model does not count) vs the median pattern
    with np.errstate(all='ignore'):
        cn = np.log10(cube / np.nanmedian(cube, axis=(1, 2), keepdims=True))
    qb = (fr >= 400) & (fr < 500)
    ref = np.nanmedian(cn, 0)
    dev = np.array([np.nanmedian(np.abs(c - ref)[..., qb]) for c in cn])
    thr = a.qual if a.qual > 0 else 1.3 * np.median(dev)
    ok = dev < thr
    print('%d files; pattern deviation (dex): %s' % (len(files), ' '.join('%s:%.3f' % (n[9:13], x) for n, x in zip(names, dev))))
    print('quality cut (< %.3f) drops: %s' % (thr, [n for n, o in zip(names, ok) if not o]))

    # ---- fringe test
    ff = [i for i in range(len(files)) if ok[i] and abs(EW[i]) < a.fringe_ew]
    if len(ff) < 3 or np.ptp(EW[ff]) < 10:
        sys.exit('fringe test needs >=3 good files spanning >10 deg EW (have %d, %.1f deg)' % (len(ff), np.ptp(EW[ff]) if ff else 0))
    usum = 0.; dsum = 0.
    for i in ff:
        d = load(files[i], True)
        u = d['coeff'] / np.maximum(np.abs(d['coeff']), 1e-30)
        usum = usum + u
        dsum = dsum + u * np.exp(-2j * np.pi * fr[None, :] * 1e6 * d['dtau'][:, None])
    Rraw = np.abs(usum) / len(ff)
    Rsun = np.abs(dsum) / len(ff)
    rs, rr = np.median(Rsun, 0), np.median(Rraw, 0)
    tst = (fr >= 400) & (fr < 450)
    if np.median(rs[tst]) < np.median(rr[tst]):
        print('WARNING: Sun-derotated coherence is lower than raw even at 400-450 MHz; check the sign/geometry')
    clean = (rs > a.rth) & (rs > rr)
    print('fringe test: %d files, EW %.1f..%.1f deg; Sun-clean channels %d / %d' % (len(ff), EW[ff].max(), EW[ff].min(), clean.sum(), len(fr)))

    # ---- flux rescale
    if a.rstn:
        if a.rstn == 'auto':
            date = a.date or names[0][:8]
            f410, f610 = rstn_auto(date)
        else:
            f410, f610 = [float(x) for x in a.rstn.split(',')]
        scale = (f410 + (fr - 410) * (f610 - f410) / 200.) / (f410p + (fr - 410) * (f610p - f410p) / 200.)
        print('flux scale: pipeline %.1f/%.1f sfu -> RSTN %.1f/%.1f sfu at 410/610 MHz (x%.3f..x%.3f)' % (f410p, f610p, f410, f610, scale.min(), scale.max()))
    else:
        f410, f610 = f410p, f610p
        scale = np.ones_like(fr)
        print('flux scale: pipeline %.1f/%.1f sfu (no RSTN rescale)' % (f410p, f610p))

    # ---- transit median, bands
    tr = ok & (np.abs(EW) < a.ew)
    if tr.sum() == 0:
        sys.exit('no good files with |EW| < %.1f' % a.ew)
    med = np.nanmedian(cube[tr], 0) * scale                       # (nrow,16,nchan) Jy
    edges = np.arange(lo, hi + 0.1, a.band)
    nb = len(edges) - 1
    bmap = np.full(med.shape[:2] + (nb,), np.nan)
    nch = np.zeros(nb, int)
    for b in range(nb):
        m = clean & (fr >= edges[b]) & (fr < edges[b + 1])
        nch[b] = m.sum()
        if nch[b]:
            bmap[..., b] = np.nanmedian(med[..., m], axis=2)
    bm = bmap / 1e6
    low = [b for b in range(nb) if edges[b] < 500 and nch[b] > 0] or list(range(nb))
    rel = bm[..., low] / np.nanmedian(bm[..., low], axis=(0, 1))
    dead = np.nanmedian(rel, axis=2) > a.dead
    live = np.where(dead[..., None], np.nan, bm)
    nlive = int((~dead).sum())
    bmed = np.nanmedian(live, (0, 1))
    pf = []
    for c in cube[tr]:
        pf.append([np.nanmedian(c[..., clean & (fr >= edges[b]) & (fr < edges[b + 1])], axis=2) if nch[b] else np.full(c.shape[:2], np.nan) for b in range(nb)])
    tscat = np.nanmedian(np.nanstd(np.log10(np.array(pf)), 0)) if tr.sum() > 1 else np.nan

    # ---- text summary
    L = []
    L.append('Sun SEFD400 per antenna, %d transit files (|EW|<%.0f deg): %s .. %s' % (tr.sum(), a.ew, np.array(names)[tr][0], np.array(names)[tr][-1]))
    L.append('flux %.1f / %.1f sfu at 410 / 610 MHz; Sun-clean channels R_sun>%.2f; file-to-file scatter of band values %.3f dex' % (f410, f610, a.rth, tscat))
    L.append('band(MHz)   nch  median   p10   p90 (MJy)   ideal array /%d (kJy)' % nlive)
    for b in range(nb):
        v = live[..., b]
        L.append('%4d-%-4d  %4d  %6.2f %6.2f %6.2f        %6.1f' % (edges[b], edges[b + 1], nch[b], bmed[b], np.nanpercentile(v, 10), np.nanpercentile(v, 90), bmed[b] * 1e3 / nlive))
    L.append('dead/weak (row,input, x median): ' + ', '.join('(%d,%d,%.0f)' % (r, c, np.nanmedian(rel[r, c])) for r, c in np.argwhere(dead)))
    txt = '\n'.join(L)
    print(txt)
    open(a.out + '.txt', 'w').write(txt + '\n')
    np.savez(a.out + '.npz', sefd400_MJy=bm, edges=edges, nchan=nch, dead=dead, clean=clean, fr=fr, Rsun=rs, Rraw=rr,
             sefd400_chan_Jy=med, files=np.array(names), EW=EW, ok=ok, transit=tr, flux410=f410, flux610=f610)

    # ---- plots
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ncol = min(nb, 4); nrw = int(np.ceil(nb / ncol))
    vmin = np.nanpercentile(live, 2) * 0.9
    vmax = a.vmax or np.nanpercentile(live, 98) * 1.15
    cm = plt.get_cmap('viridis').copy(); cm.set_over('#d62728')
    fig, ax = plt.subplots(nrw, ncol, figsize=(4.75 * ncol, 4.8 * nrw), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    nr = bm.shape[0]
    for b in range(nb):
        x = ax.flat[b]; v = bm[..., b]
        im = x.imshow(v, origin='lower', cmap=cm, vmin=vmin, vmax=vmax)
        mid = 0.5 * (vmin + vmax)
        for r in range(nr):
            for c in range(16):
                y = v[r, c]
                if np.isnan(y):
                    continue
                t = '%.0f' % y if y >= 10 else ('%.2f' % y if y < 1 else '%.1f' % y)
                x.text(c, r, t, ha='center', va='center', fontsize=6, color='w' if (y < mid or y > vmax) else 'k',
                       fontweight='bold' if dead[r, c] else None)
        x.set_title('%d–%d MHz  median %.2f MJy  (%d ch)' % (edges[b], edges[b + 1], bmed[b], nch[b]), fontsize=10)
        x.set_xticks(range(16)); x.set_yticks(range(nr)); x.tick_params(labelsize=7)
    for x in ax.flat[nb:]:
        x.axis('off')
    for x in ax[-1]:
        x.set_xlabel('input index')
    for x in ax[:, 0]:
        x.set_ylabel('row')
    cb = fig.colorbar(im, ax=ax, shrink=0.7, extend='max'); cb.set_label('SEFD400 per antenna (MJy)')
    fig.suptitle('SEFD400 = SEFD·(400/f)², Sun %s, %d files |EW|<%.0f°, Sun flux %.1f/%.1f sfu @410/610 MHz, Sun-clean channels only; dead/weak in red'
                 % (names[0][:8], tr.sum(), a.ew, f410, f610), fontsize=11)
    fig.savefig(a.out + '_map.png', dpi=120)

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(fr, rs, 'b', lw=.8, label='R_sun (Sun-derotated)'); ax[0].plot(fr, rr, 'r', lw=.8, label='R_raw (fixed source)')
    ax[0].axhline(a.rth, color='gray', ls=':'); ax[0].set_ylabel('median time coherence'); ax[0].legend(fontsize=8)
    ax[0].fill_between(fr, 0, 1.05, where=~clean, color='0.85', step='mid', zorder=0); ax[0].set_ylim(0, 1.05)
    ax[1].plot(fr, np.nanmedian(np.where(dead[..., None], np.nan, med), (0, 1)) / 1e6, 'k', lw=.6, label='all channels')
    ax[1].plot(fr[clean], np.nanmedian(np.where(dead[..., None], np.nan, med), (0, 1))[clean] / 1e6, 'g.', ms=2, label='Sun-clean')
    ax[1].set_ylabel('array-median SEFD400 (MJy)'); ax[1].set_xlabel('MHz'); ax[1].legend(fontsize=8)
    ax[1].set_ylim(0, np.nanpercentile(bmed, 100) * 2)
    fig.suptitle('fringe test: %d files, EW %.0f..%.0f deg (grey = rejected channels)' % (len(ff), EW[ff].max(), EW[ff].min()))
    fig.tight_layout(); fig.savefig(a.out + '_fringe.png', dpi=110)
    print('wrote %s.npz %s.txt %s_map.png %s_fringe.png' % ((a.out,) * 4))


if __name__ == '__main__':
    main()
