#!/usr/bin/env python3
"""Example: a pulsar (default B0329+54; --dm/--period/--name for others) from BURSTT .sbi intensity files -- band-pass flattening, RFI masking, incoherent
dedispersion, period search near the catalogue period, folding.

    python example_b0329.py "data/*.sbi" [--dur 600] [--out b0329]

Writes <out>_profile.png and <out>_fold.npz. Needs numpy and matplotlib; burstt_sbi.py in the same folder.
"""
import argparse
import warnings
import numpy as np
warnings.filterwarnings('ignore', r'(All-NaN|Mean of empty|Degrees of freedom)')
import burstt_sbi as B

DM = 26.7641            # pc cm^-3 (ATNF)
P0 = 0.714519699726     # s, barycentric (ATNF); the topocentric period differs by up to ~1e-4 (Earth's motion)
KDM = 4.148808e3        # s MHz^2 / (pc cm^-3)

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--t0', help='start (unix or YYYY-mm-ddTHH:MM:SS UTC); default: start of data')
ap.add_argument('--dur', type=float, default=600.0, help='seconds to use (default 600)')
ap.add_argument('--nbin', type=int, default=256, help='profile bins')
ap.add_argument('--out', default='b0329')
ap.add_argument('--name', default='B0329+54')
ap.add_argument('--dm', type=float, default=DM, help='pc cm^-3 (default B0329+54)')
ap.add_argument('--period', type=float, default=P0, help='s, approximate (default B0329+54)')
ap.add_argument('--search', type=float, default=2e-4, help='fractional period search range (default 2e-4)')
a = ap.parse_args()
DM, P0 = a.dm, a.period

m = B.MultiOrder(a.files)
print(m)
t0 = B.parse_time(a.t0) if a.t0 else m.t0
p, ts = m.read(t0, min(a.dur, m.t1 - t0))
f, dt = m.freq, m.tbin
print('read %s (%.1f s, %.3f-ms bins, %d channels)' % (p.shape, p.shape[0]*dt, dt*1e3, len(f)))

# 1. flatten: divide each channel by its running median (~10 s), mask channel 0 of each order and bad channels
p[:, B.channel0_mask(f)] = np.nan
nmed = max(int(10/dt)//2*2 + 1, 3)
for i in range(0, p.shape[0], nmed):
    seg = p[i:i + nmed]
    p[i:i + nmed] = seg/np.nanmedian(seg, 0) - 1
sd = np.nanstd(p, 0)
bad = ~np.isfinite(sd) | (sd > 3*np.nanmedian(sd))
p[:, bad] = np.nan
p = p - np.nanmean(p, 0)
print('channels masked: %d of %d' % (bad.sum(), len(f)))

# 2. incoherent dedispersion to the highest frequency
fref = np.nanmax(f[~bad])
shift = np.round(KDM*DM*(f**-2 - fref**-2)/dt).astype(int)
n = p.shape[0] - shift.max()
ts_dd = np.zeros(n)
cnt = np.zeros(n)
for c in np.flatnonzero(~bad):
    x = p[shift[c]:shift[c] + n, c]
    ok = np.isfinite(x)
    ts_dd[ok] += x[ok]
    cnt[ok] += 1
ts_dd = np.where(cnt > 0, ts_dd/np.maximum(cnt, 1), 0)
tt = ts + dt*(np.arange(n) + 0.5)          # bin centres, at fref

# 3. fold over a small period range and keep the most significant profile
def fold(P):
    ph = ((tt - tt[0])/P) % 1
    k = (ph*a.nbin).astype(int)
    prof = np.bincount(k, ts_dd, a.nbin)/np.maximum(np.bincount(k, None, a.nbin), 1)
    return prof

periods = P0*(1 + np.linspace(-a.search, a.search, 401))
snr = []
for P in periods:
    pr = fold(P)
    off = np.sort(pr)[:a.nbin//2]
    snr.append((pr.max() - np.median(off))/(np.std(off) + 1e-30))
k = int(np.argmax(snr))
Pbest, prof = periods[k], fold(periods[k])
print('best topocentric period %.9f s (%+.1e of the catalogue period), peak S/N %.1f' % (Pbest, Pbest/P0 - 1, snr[k]))

# 4. frequency-phase plot
ph = ((tt - tt[0])/Pbest) % 1
kb = (ph*a.nbin).astype(int)
fp = np.zeros((len(f), a.nbin))
for c in np.flatnonzero(~bad):
    x = p[shift[c]:shift[c] + n, c]
    ok = np.isfinite(x)
    fp[c] = np.bincount(kb[ok], x[ok], a.nbin)/np.maximum(np.bincount(kb[ok], None, a.nbin), 1)
np.savez(a.out + '_fold.npz', profile=prof, freq_phase=fp, freq_mhz=f, period=Pbest, dm=DM, t_start=ts,
         periods=periods, snr=np.array(snr))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(7, 10), gridspec_kw=dict(height_ratios=[1, 2.5, 1]))
x = (np.arange(a.nbin) + 0.5)/a.nbin
ax[0].plot(x, prof, 'k', lw=.8)
ax[0].set_ylabel('flux (rel.)')
ax[0].set_title(a.name + ', DM %.2f, P %.6f s, %s UTC + %.0f s' % (DM, Pbest, B.utc(ts), n*dt))
# on a regular frequency grid, so that missing orders show as gaps
df0 = np.min(np.diff(f))
gi = np.round((f - f[0])/df0).astype(int)
grid = np.full((gi.max() + 1, a.nbin), np.nan)
grid[gi] = np.where(bad[:, None], np.nan, fp)
v = np.nanpercentile(grid, [1, 99.5])
ax[1].imshow(grid, aspect='auto', origin='lower', extent=(0, 1, f[0] - df0/2, f[0] + (gi.max() + 0.5)*df0),
             cmap='viridis', interpolation='nearest', vmin=v[0], vmax=v[1])
ax[1].set_ylabel('MHz')
ax[1].set_xlabel('phase')
ax[2].plot((periods/P0 - 1)*1e6, snr, lw=.8)
ax[2].set_xlabel('period offset from catalogue (ppm)')
ax[2].set_ylabel('peak S/N')
fig.tight_layout()
fig.savefig(a.out + '_profile.png', dpi=110)
print('wrote %s_profile.png, %s_fold.npz' % (a.out, a.out))
