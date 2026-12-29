#!/usr/bin/env python

import sys, os.path, time
import matplotlib.pyplot as plt
from glob import glob
from subprocess import call, run
from numpy.linalg import pinv

from packet_func import *
from calibrate_func import *
from pyplanet import *
from util_func import *
from array_func import atten2d, atten2d_azel    # 2D Gaussian antenna attenuation (2026-11-15)
import ew_resteer as ER                         # EW re-steering of the first-stage beams (2026-12-23)



def atten(x, hwhm):
    '''
    Gaussian attenuation (linear) given offset x and the half-power full width
    '''
    sig = hwhm/np.sqrt(2.*np.log(2.))
    return np.exp(-x**2/2./sig**2)

def rfi_phase_fix(LV, freq, aref, method='interp', thr=0.75, nsig=5., win=33, pad=32, niter=4):
    '''
    replace the leading-mode phase in channels where the leading mode is not the calibrator
    LV: tauGeo-corrected leading eigenvector referenced to aref, shape (nChan, nAnt)
    model per antenna: delay + constant phase (fitted on clean channels) x residual phase
    smoothed over win channels (and over 4 x win, which also catches broad RFI bands that the
    short window follows); a channel is flagged when the coherence of all antennas with either
    model is below thr x median, or below median - nsig x sigma (sigma from the MAD of the clean
    channels, at least 0.01; this matters for high-SNR solutions where clean channels are ~1).
    method: 'interp' fills flagged channels with the delay model x residual phase averaged
            over the clean channels within win (4 x win, then linear interpolation, for wider
            gaps); 'delay' with the delay model only.
    amplitude is interpolated from the clean channels in both cases.
    return: fixed LV, rfi channel mask (True = replaced), coherence per channel, delay (ns)
    (same function as in save_eigenmode.py)
    '''
    V = np.ma.filled(LV, 0.).astype(complex)
    nCh, nA = V.shape
    amp = np.abs(V)
    ok = amp.sum(axis=0) > 0                    # antennas with a solution
    u = np.where(amp > 0, V/np.maximum(amp, 1e-30), 0.)
    df = freq[1]-freq[0]
    good = np.ones(nCh, dtype=bool)
    kerns = [np.ones(min(w, nCh)) for w in (win, 4*win)]
    for it in range(niter):
        FT = np.fft.fftshift(np.fft.fft(u*good.reshape((-1,1)), n=int(nCh*pad), axis=0), axes=0)
        lag = np.abs(FT).argmax(axis=0) - int(pad*nCh/2)
        tau_ns = lag/(nCh*pad*df)*1e3
        mod = np.exp(2j*np.pi*freq.reshape((-1,1))*1e-3*tau_ns.reshape((1,-1)))
        ph0 = np.angle(np.sum((u*mod.conj())[good], axis=0))
        mod *= np.exp(1j*ph0).reshape((1,-1))
        res = u*mod.conj()*good.reshape((-1,1))
        new_good = np.ones(nCh, dtype=bool)
        for k, kern in enumerate(kerns):
            sm = np.array([np.convolve(res[:,ai], kern, 'same') for ai in range(nA)]).T
            sm /= np.maximum(np.abs(sm), 1e-30)
            mk = np.abs(np.sum((u*np.conj(mod*sm))[:,ok], axis=1))/max(ok.sum(), 1)
            med = np.median(mk[good])
            sig = max(1.4826*np.median(np.abs(mk[good]-med)), 0.01)
            new_good &= mk > max(thr*med, med-nsig*sig)
            if (k == 0):
                match = mk      # short-window coherence is returned
        good = new_good
    bad = ~good
    if (method == 'none' or not bad.any()):
        return LV, bad, match, tau_ns
    ich = np.arange(nCh)
    fix = np.ma.getdata(LV).astype(complex)     # unused inputs keep their values
    for ai in np.where(ok)[0]:
        a = np.interp(ich[bad], ich[good], amp[good,ai])
        if (method == 'interp'):
            r = u[:,ai]*mod[:,ai].conj()*good
            rg = r[good]
            ri = np.interp(ich[bad], ich[good], rg.real) + 1j*np.interp(ich[bad], ich[good], rg.imag)
            for kern in kerns[::-1]:    # clean-channel average within win where available
                rs = np.convolve(r, kern, 'same')[bad]
                ri = np.where(np.abs(rs) > 0.5, rs, ri)
            ri /= np.maximum(np.abs(ri), 1e-30)
        else:
            ri = 1.
        fix[bad,ai] = a*mod[bad,ai]*ri
    ref = np.exp(1j*np.angle(fix[bad,aref]))   # keep the aref reference in the replaced channels
    fix[np.ix_(bad,ok)] /= ref.reshape((-1,1))
    return np.ma.array(fix, mask=np.ma.getmaskarray(LV)), bad, match, tau_ns


inp = sys.argv[0:]
pg  = inp.pop(0)

nChan0 = 1024
nAnt = 16

## bf256 ##
nFPGA = 16
nBeam = nFPGA*nAnt
nNode = 8
nChan = nChan0//nNode
start_off = 0          # for bf64, 400-600MHz is order=2
## bf256 ##

nFrame = 4096 #1000

no_bitmap = False
msb = False         # --msb: floored 4-bit quantisation, code k stands for k + 0.5 (2026-12-29)
aref = 0
pad  = 32   # fft padding factor; for dividing the lag sample to finer resolution

site = 'fushan6'
src  = 'sun'
#cdir_path = '/burstt12/disk12/2nd_cal'
cdir_path = '/data/2nd_cal'
if (not os.path.isdir(cdir_path)):
    cdir_path = '.'
make_copy = True

sep  = 0.5          # row spacing in meters
theta_rot_deg = 0.0     # array misalignment angle in deg
bmax = None         # auto-determine the max-intensity beam number
read_raw = True
#flim = [400, 800]
flim = [300, 700]
ant_flag = []
## phase correction over RFI dominated channels
rfi_fix = 'interp'      # 'interp', 'delay' or 'none'
rfi_thr = 0.75          # flag channels whose model coherence < rfi_thr x median
rfi_win = 33            # channels used to smooth the residual phase
## EW beam (2026-12-23): the 16 first-stage beams of each row are combined into a beam toward the calibrator
ew_mode = 'src'         # 'src' (toward --src), 'peak' (the recorded beam with the most power, the old way), or a column
ew_eps = 0.01           # regularization of the re-steering weights (x the largest eigenvalue)
ew_beam0 = None         # first-stage beam0 (default: the zcu216 bfm1 logs)
ew_site = None          # station code for the source direction (default: from --site)
bfm1dir = None          # zcu216 bfm1 logs (default /data/burstt-log/bfm1)

## arbitrary number
f410 = 5.0e5 # Jy
f610 = 7.0e5 # Jy

## for IAA LPDA
G0 = 8.0 # dB
## beam width
EW_hwhm = 33 # deg, IAA
att1d = False    # True: old separable attenuation (--att1d)
NS_hwhm = 46 # deg, IAA

usage = '''
derive delay between FPGAs from the baseband after 1st beamform (ring0, ring1 basebands)

syntax:
    %s <.bin files> [options]

currently, the .bin files are expected to be from the same snapshot
a .check folder will be created based on the files timestamp

options are:
    --att1d      # old separable attenuation on projected angles (default: 2D Gaussian on the true off-axis angle)
    -n nFrame   # instead of nPack, specify number of frames to process
                # default: %d
    -s SEP      # row spacing in meters
                # default: %.1f
                # note: the default will be overridden by site settings
                #       for longtien (2.0)
    --aref AREF # specify the reference antenna (phase ref)
                # default: 0
    --rot ROT   # array misalignment angle in deg
                # default: %.1f
                # note: the default will be overriden by site settings
                #       for fushan6 (-3.0) and longtien (+0.5)
    --site SITE # site name for the calculation
                # default: %s
    --src SRC   # source to calculate the geometric delay
                # default: %s
    --interp f410 f610
                # specify the solar flux in Jy at 410MHz and 610MHz
                # default: f410=%.4e f610=%.4e
    --flim FMIN FMAX
                # specify the frequency range in MHz (full 1024ch range)
                # default: %.0f %.0f
    --hwhm EW NS # enter the half width at half max beam width in deg (E-W and N-S direction)
                # default: %.1f %.1f
    --gant G0   # antenna forward gain
                # default: %.1f
    --bmax BB   # use the recorded EW beam BB (no re-steering; same as --ew BB)
    --ew MODE   # EW beam of each row: 'src' (default): the 16 first-stage beams combined into a beam
                # toward --src (zcu216 bfm1 logs: -t pos*, beam0, theta_off, --aconf; or -t idt);
                # 'peak': the recorded beam with the most power (before 2026-12-23 the only way);
                # a number: that recorded beam (integer) or a re-steered column (real)
    --ew_eps E  # re-steering regularization (default 0.01)
    --ew_beam0 B  # first-stage beam0 (default: from the bfm1 logs)
    --ew_site CODE  # station code for the source direction (default: from --site)
    --bfm1dir DIR   # zcu216 bfm1 log folder (default /data/burstt-log/bfm1)
    --msb       # floored 4-bit quantisation (MSB bitstreams): decode code k as k + 0.5
    --copy DIR  # change the copying destination for 2nd_cal results
                # default: %s
    --rfi-fix METHOD
                # phase correction in the channels where the leading mode is not
                # the calibrator (RFI): 'interp' (delay model x residual phase
                # interpolated from clean channels), 'delay' (delay model only),
                # or 'none'. The leading-mode solution is kept as
                # 'tau_i_lead' and 'phiCorr_lead' in solution_2ndCal.npz
                # default: %s
    --rfi-thr THR   # flag channels whose coherence with the model is below
                    # THR x median; default: %.2f
    --rfi-win NCH   # channels used to smooth the residual phase; default: %d
''' % (pg, nFrame, sep, theta_rot_deg, site, src, f410, f610, flim[0], flim[1], EW_hwhm, NS_hwhm, G0, cdir_path, rfi_fix, rfi_thr, rfi_win)

if (len(inp) < 1):
    sys.exit(usage)

files = []
while (inp):
    k = inp.pop(0)
    if (k == '--att1d'):
        att1d = True
        continue
    if (k == '-n'):
        nFrame = int(inp.pop(0))
    elif (k == '-s'):
        sep = float(inp.pop(0))
    elif (k == '--aref'):
        aref = int(inp.pop(0))
    elif (k == '--site'):
        site = inp.pop(0)
    elif (k == '--src'):
        src = inp.pop(0)
    elif (k == '--interp'):
        f410 = float(inp.pop(0))
        f610 = float(inp.pop(0))
    elif (k == '--rot'):
        theta_rot_deg = float(inp.pop(0))
    elif (k == '--bmax'):
        bmax = int(inp.pop(0))
        ew_mode = 'peak'
    elif (k == '--ew'):
        ew_mode = inp.pop(0)
        if ew_mode not in ('src', 'peak'):
            try:
                float(ew_mode)
            except ValueError:
                sys.exit('--ew must be src, peak or a column number')
    elif (k == '--ew_eps'):
        ew_eps = float(inp.pop(0))
    elif (k == '--ew_beam0'):
        ew_beam0 = float(inp.pop(0))
    elif (k == '--ew_site'):
        ew_site = inp.pop(0)
    elif (k == '--bfm1dir'):
        bfm1dir = inp.pop(0)
    elif (k == '--flim'):
        fmin = float(inp.pop(0))
        fmax = float(inp.pop(0))
        flim = [fmin, fmax]
    elif (k == '--hwhm'):
        EW_hwhm = float(inp.pop(0))
        NS_hwhm = float(inp.pop(0))
    elif (k == '--gant'):
        G0 = float(inp.pop(0))
    elif (k == '--copy'):
        cdir_path = inp.pop(0)
    elif (k == '--rfi-fix'):
        rfi_fix = inp.pop(0)
        if rfi_fix not in ('interp', 'delay', 'none'):
            sys.exit('--rfi-fix must be interp, delay or none')
    elif (k == '--rfi-thr'):
        rfi_thr = float(inp.pop(0))
    elif (k == '--rfi-win'):
        rfi_win = int(inp.pop(0))
    elif (k == '--msb'):
        msb = True
    elif (k.startswith('_')):
        sys.exit('unknown option: %s'%k)
    else:
        files.append(k)


nPack = nFPGA * nFrame // 4 ## bf256

#files = glob('/burstt3/disk?/data/ring*.20240808115800.bin')
#files = glob('./burstt2/ring*.20240807115800.bin')
files.sort()
print(files)
nFile = len(files)
epochs = filesEpoch(files, hdver=2, meta=64)

stamps = []
for f in files:
    fb = os.path.basename(f)
    i = fb.find('ring')
    j = fb.find('.bin')
    tmp = fb[i+6:j]
    tmp = tmp.split('.')[0]
    stamps.append(tmp)
nStamp = len(np.unique(stamps))
if (nStamp == 1):
    stamp_name = stamps[0]
    print(stamps, stamp_name)
    epoch0 = epochs[0]
    dt0 = Time(epoch0, format='unix').to_datetime()
else:
    sys.exit('more than one timestamp found. abort!')


cdir = 'cal_%s.check'%(stamp_name,)
call('mkdir -p %s'%cdir, shell=True)


if (site == 'fushan6'):
    theta_rot_deg = -3.0
elif (site == 'longtien'):
    theta_rot_deg = 0.5
    sep = 2.0


fMHz = np.linspace(flim[0], flim[1], nChan0, endpoint=False)

## EW beam of this run, and of a cached covariance (no ew_mode.txt: the peak beam, before 2026-12-23)
if (bmax is not None and ew_mode == 'peak'):
    ew_tag = 'beam %d' % bmax
elif (ew_mode == 'peak'):
    ew_tag = 'peak'
elif (ew_mode == 'src'):
    ew_tag = 'src %s' % src
else:
    ew_tag = 'column %s' % ew_mode
if (os.path.isfile('%s/ant_cov_coeff.npy'%cdir)):
    fe_ = '%s/ew_mode.txt'%cdir
    tag_ = open(fe_).read().strip() if os.path.isfile(fe_) else 'peak'
    if (tag_ == ew_tag or (ew_tag == 'peak' and tag_.startswith('beam '))):
        read_raw = False
    else:
        print('cached covariance in %s is for the EW beam "%s", this run "%s": reading the raw data' % (cdir, tag_, ew_tag))

if (read_raw):
    # ## correlate 4 rows of FPGA (each server) separately
    spec1 = np.ma.array(np.zeros((nFPGA, nFrame, nAnt, nChan0), dtype=complex), mask=True)

    t0 = time.time()
    for i in range(nFile):
        fh0 = open(files[i], 'rb')
        mdict0 = metaRead(fh0)
        #print(mdict0)
        data0, order0 = loadNode(fh0, 0, nPack, nFPGA=nFPGA, verbose=1, no_bitmap=no_bitmap, get_order=True, MSB=msb)
        start_chan = nChan * order0
        wfreq = np.arange(start_chan, start_chan+nChan)
        print('order:', order0, data0.shape, 'time', time.time()-t0, 'sec')
        spec1[:,:,:,wfreq] = data0
        spec1[:,:,:,wfreq].mask = False



    inten1 = np.mean(np.ma.abs(spec1)**2, axis=3)    # shape(nFPGA, nFrame, nAnt)
    xx = np.arange(nFrame)
    ## estimate the peak beam
    inten2 = np.mean(inten1, axis=(0,1))    # shape(nAnt,) or nBeam
    if (bmax is None):
        bb = np.ma.argmax(inten2)
    else:
        bb = bmax

    fig, sub = plt.subplots(16,16,figsize=(32,24),sharey=True, sharex=True)
    for row in range(nFPGA):
        for ai in range(nAnt):
            ii = row
            jj = ai
            ax = sub[ii,jj]
            if (ai == bb):
                color = 'r'
            else:
                color = 'b'
            ax.plot(xx, inten1[row,:,ai], color=color, label='row%d, beam-%d'%(row,ai))
            ax.legend()
    fig.savefig('%s/intensity_vs_beam.png'%cdir)
    plt.close(fig)


    ## EW beam of each row: re-steered toward the calibrator (default), or a recorded beam
    ew_info = dict(mode=ew_tag)
    if (ew_mode == 'peak' or (ew_mode not in ('src', 'peak') and float(ew_mode) == int(float(ew_mode)))):
        if (ew_mode not in ('src', 'peak')):
            bb = int(float(ew_mode))
        print('EW: recorded beam %d (%s)' % (bb, ew_tag))
        spec = spec1[:,:,bb]
        ew_info.update(beam=int(bb))
    else:
        ei = ER.ew_setup(epoch0, bfm1dir=bfm1dir, beam0=ew_beam0)
        if (ew_mode == 'src'):
            az_, el_, l_ew, m_ew = ER.source_lm(src, epoch0, ew_site or {'fushan6': 'FUS', 'longtien': 'LTN', 'lyudao': 'GRN', 'kinmen': 'KMN'}.get(site, site))
            print('EW: %s at az %.1f el %.1f deg: l %+.4f, m %+.4f (%s)' % (src, az_, el_, l_ew, m_ew, ew_site or {'fushan6': 'FUS', 'longtien': 'LTN', 'lyudao': 'GRN', 'kinmen': 'KMN'}.get(site, site)))
        else:
            l_ew = float(ER.col_sin(float(ew_mode), ei))
        w_ew, g_ew, q_ew = ER.ew_weights(fMHz, l_ew, ei, eps=ew_eps)
        print('EW: re-steered: ' + ER.describe(ei, l_ew))
        print('EW: coherent gain toward the target median %.3f (min %.3f), requantization-noise gain median %.2f; '
              'nearest recorded beam %d, peak-power beam %d' % (np.median(g_ew), g_ew.min(), np.median(q_ew),
              int(np.clip(np.rint(ER.l_to_col(l_ew, ei)), 0, nAnt-1)) if ei['type'] != 'idt' else -1, bb))
        spec = np.ma.array(np.zeros((nFPGA, nFrame, nChan0), dtype=complex), mask=True)
        for r_ in range(nFPGA):
            spec[r_] = ER.apply(spec1[r_], w_ew)
        ew_info.update(l=float(l_ew), type=ei['type'], beam0=ei['beam0'], theta_off=ei['theta_off'], sep=ei['sep'],
                       eps=ew_eps, logs=ei['logs'], notes=ei['notes'], gain_med=float(np.median(g_ew)),
                       column=(float(ER.l_to_col(l_ew, ei)) if ei['type'] != 'idt' else None))
        bb = -1
        ## intensity of the re-steered beam against the recorded beams
        inten_r = np.mean(np.ma.abs(spec)**2, axis=2)    # (nFPGA, nFrame)
        fig, sub = plt.subplots(int(np.ceil(nFPGA/4)), 4, figsize=(16, 3*int(np.ceil(nFPGA/4))), sharex=True, squeeze=False)
        for r_ in range(nFPGA):
            ax = sub.flat[r_]
            ax.plot(xx, inten1[r_].max(axis=1), color='gray', lw=0.8, label='max of recorded beams')
            ax.plot(xx, inten_r[r_], color='r', lw=0.8, label='re-steered')
            ax.set_title('row %d' % r_, fontsize=9)
            if (r_ == 0):
                ax.legend(fontsize=8)
        fig.suptitle('%s/intensity_resteered.png: EW %s' % (cdir, ew_tag))
        fig.tight_layout()
        fig.savefig('%s/intensity_resteered.png'%cdir)
        plt.close(fig)
    import json
    with open('%s/ew_mode.txt'%cdir, 'w') as fh:
        print(ew_tag, file=fh)
    with open('%s/ew_resteer.json'%cdir, 'w') as fh:
        json.dump(ew_info, fh, indent=1, default=str)
    auto = np.ma.abs(spec).mean(axis=1) # shape=(nFPGA, nChan0)
    nBl = nFPGA * (nFPGA-1) // 2
    coeff1 = np.ma.zeros((nBl,nChan0), dtype=complex)
    b = -1
    for ai in range(nFPGA-1):
        normi = auto[ai]
        for aj in range(ai+1, nFPGA):
            normj = auto[aj]
            b += 1
            normij = np.ma.abs(spec[ai])*np.ma.abs(spec[aj])
            cross = (spec[ai] * spec[aj].conjugate()/normij)
            cross[normij==0.] = 0j
            coeff1[b] = cross.mean(axis=0)

    ## calculate covarinace
    cov1 = np.zeros((nFPGA,nFPGA, 1024), dtype=complex)
    for i in range(nFPGA):
        cov1[i,i] = 1.+0.j

    b = -1
    for i in range(nFPGA-1):
        for j in range(i+1,nFPGA):
            b += 1
            cov1[i,j] = coeff1[b]
            cov1[j,i] = coeff1[b].conjugate()

    ## save the auto and cov
    ofile = '%s/ant_auto.npy'%cdir
    np.save(ofile, auto.data)

    ofile = '%s/ant_cov_coeff.npy'%cdir
    np.save(ofile, cov1)


else: # not read_raw
    auto = np.load('%s/ant_auto.npy'%cdir)
    cov1 = np.load('%s/ant_cov_coeff.npy'%cdir)
    nBl = int(nFPGA*(nFPGA-1)/2)
    coeff1 = np.ma.zeros((nBl,nChan0), dtype=complex)
    b = -1
    for ai in range(nFPGA-1):
        for aj in range(ai+1,nFPGA):
            b += 1
            #print(b, ai,aj)
            coeff1[b] = cov1[ai,aj]



fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(32,18), sharey=True, sharex=True)
for ii in range(1,nFPGA-1):
    for jj in range(ii):
        sub[ii,jj].remove()

b = -1
for ai in range(nFPGA-1):
    ii = ai
    for aj in range(ai+1, nFPGA):
        jj = aj-1
        b += 1
        ax = sub[ii,jj]
        #tau1 = taus1[ai]-taus1[aj]
        #tau2 = taus2[ai]-taus2[aj]
        ax.plot(fMHz, np.ma.angle(coeff1[b]), 'b.')
        #ax.plot(fMHz, np.angle(coeff1[b]*np.exp(2j*np.pi*fMHz*1e-3*tau1)), 'c.', label='SEFD*lam^2')
        ax.set_ylim(-3.3, 3.3)
        ax.grid()
        
        if (ii==jj):
            ax.set_ylabel('Phase (rad)')
            ax.set_xlabel('Frequency (MHz)')
        
fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/coeff_phase_raw.png'%cdir)
plt.close(fig)




fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(32,18), sharey=True, sharex=True)
for ii in range(1,nFPGA-1):
    for jj in range(ii):
        sub[ii,jj].remove()

b = -1
for ai in range(nFPGA-1):
    ii = ai
    for aj in range(ai+1, nFPGA):
        jj = aj-1
        b += 1
        ax = sub[ii,jj]
        ax.plot(fMHz, np.ma.abs(coeff1[b]), 'b.')
        ax.grid()
        
        if (ii==jj):
            ax.set_ylabel('abs(coeff)')
            ax.set_xlabel('Frequency (MHz)')
        
fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/coeff_ampld.png'%cdir)
plt.close(fig)


## for attenuation correction
dtarr = [dt0]
az, el = getAzEl(dtarr, body=src, site=site)
za = np.pi/2 - el
pntr = np.sin(za)
pntz = np.cos(za)
pntx = pntr * np.sin(az)
pnty = pntr * np.cos(az)
EWoff = np.arctan2(pntx,pntz) # rad
NSoff = np.arctan2(pnty,pntz) # rad
Eatt = atten(EWoff/np.pi*180., EW_hwhm)
Hatt = atten(NSoff/np.pi*180., NS_hwhm)
att0 = Eatt*Hatt if att1d else atten2d(pntx, pnty, pntz, EW_hwhm, NS_hwhm)
print('atten:', att0)

## calculate SEFD
flux = f410 + (fMHz-410)*(f610-f410)/200.
flux *= att0[0]

SEFD1 = flux.reshape((1,nChan0))/np.ma.abs(coeff1) * (1.-np.ma.abs(coeff1))
lam = 2.998e8/(fMHz*1e6)  # meter
mSEFD1 = SEFD1 / (fMHz/400.)**2


fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(32,18), sharey=True, sharex=True)
for ii in range(1,nFPGA-1):
    for jj in range(ii):
        sub[ii,jj].remove()

b = -1
for ai in range(nFPGA-1):
    ii = ai
    for aj in range(ai+1, nFPGA):
        jj = aj-1
        b += 1
        ax = sub[ii,jj]
        ax.plot(fMHz, mSEFD1[b], 'b.', label='SEFD*lam^2')
        ax.plot(fMHz, SEFD1[b], 'c.', label='SEFD')
        ax.set_ylim(0, 5e5)
        ax.legend()
        ax.grid()
        
        if (ii==jj):
            ax.set_ylabel('SEFD (Jy)')
            ax.set_xlabel('Frequency (MHz)')
        
fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/SEFD.png'%cdir)
plt.close(fig)


## solve for each antenna
# construct matrix B: 
B = np.zeros((nBl, nAnt))
b = -1
for ai in range(nAnt-1):
    for aj in range(ai+1, nAnt):
        b += 1
        if (ai in ant_flag or aj in ant_flag):
            continue # keep coefficient as zero
        else:
            B[b,ai] = 0.5
            B[b,aj] = 0.5


# pseudo-inverse
Binv = pinv(B)
# shape (nAnt, nBl)

# model M = Ainv . D
# residual R = B . M - D
D = np.log10(mSEFD1)    # data, shape:(nBl, nChan)
M = np.dot(Binv, D)     # model, shape:(nAnt,)
BM = np.dot(B, M)
R = BM - D              # residual, shape: (nBl, nChan)
amSEFD1 = 10**(M)       # linear modified SEFD per ant, shape: (nAnt, nChan)
med_SEFD = np.median(amSEFD1, axis=0, keepdims=True) # median between antennas
del_SEFD = amSEFD1/med_SEFD
wt_SEFD = 1./np.median(del_SEFD, axis=1) # weighting based on relative SEFD
print('wt_SEFD:', wt_SEFD)
med_aSEFD = np.median(amSEFD1, axis=1)

fig, s2d = plt.subplots(4,4,figsize=(12,8), sharex=True, sharey=True)
sub = s2d.flatten()
for ai in range(nAnt):
    ax = sub[ai]
    ax.plot(fMHz, amSEFD1[ai]/1e6)
    ax.set_yscale('log')
    ax.set_ylim(0.03, 1.00)
    ax.grid(True, which='both')
    ax.text(0.02, 0.02, 'Row%02d: %.3fMJy'%(ai+1, med_aSEFD[ai]/1e6), color='r', transform=ax.transAxes)
    ax.axhline(med_aSEFD[ai]/1e6, color='r', ls=':')

for i in range(4):
    s2d[i,0].set_ylabel('mSEFD (MJy)')
    s2d[3,i].set_xlabel('Frequency (MHz)')

fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/ant_SEFD.png'%cdir)
plt.close(fig)


## convert to Tsys
gain = 10.**(G0/10.)

Aeff = lam**2*gain/(4.*np.pi)  # meter^2
Aeff *= 16 # after bf16
scale = Aeff / (2*1.38e-23) * 1e-26
Tsys1 = SEFD1 * scale


fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(32,18), sharey=True, sharex=True)
for ii in range(1,nFPGA-1):
    for jj in range(ii):
        sub[ii,jj].remove()

b = -1
for ai in range(nFPGA-1):
    ii = ai
    for aj in range(ai+1, nFPGA):
        jj = aj-1
        b += 1
        ax = sub[ii,jj]
        ax.plot(fMHz, Tsys1[b], 'b.', label='Tsys')
        ax.set_ylim(0, 300)
        ax.grid()
        
        if (ii==jj):
            ax.set_ylabel('Tsys (K)')
            ax.set_xlabel('Frequency (MHz)')
        
fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/Tsys.png'%cdir)
plt.close(fig)


## solve eigenmodes
W1, V1 = Cov2Eig(cov1, ant_flag=[])

fig, ax = plt.subplots(1,1,figsize=(10,6), sharex=True, sharey=True)

for i in range(nFPGA):
    ax.plot(fMHz, 10*np.log10(W1[:,i]))

ax.set_xlabel('Frequency (MHz)')
ax.set_ylabel('W (dB)')

fig.savefig('%s/eigenvalue.png'%cdir)
plt.close(fig)




#Vref1 = V1[:,:,-1]
Vref1 = np.ma.array(V1[:,:,-1], mask=~np.isfinite(V1[:,:,-1]))

fig, s2d = plt.subplots(4,4,figsize=(32,18), sharex=True, sharey=True)
sub = s2d.flatten()

Vref1p = Vref1 / (Vref1[:,aref]/np.abs(Vref1[:,aref])).reshape((-1,1))

for i in range(nFPGA):
    ax = sub[i]
    ax.plot(fMHz, np.angle(Vref1p[:,i]), 'b.')

fig.savefig('%s/ant_phase_raw.png'%cdir)
plt.close(fig)



## define antenna positions
# start with no misalignment
print('array misalignment (deg):', theta_rot_deg)
theta_rot = theta_rot_deg / 180. * np.pi
pos0 = np.zeros((nFPGA,3))
pos0[:,1] = np.arange(nFPGA)*sep
pos = rot(pos0, theta_rot)
#print(pos0, pos)    # debug

tauGeo = get_tauGeo(dtarr, pos, body=src, site=site, aref=aref)
ns_tau = tauGeo * 1e9
#print(ns_tau.shape)
print('tauGeo (ns):', ns_tau)





#ns_deg = -8 # Sun offset in NS direction, deg
#ns_rad = ns_deg/180*np.pi
#ns_tau = pos * ns_rad / 2.998e8 * 1e9 # delay in ns

# correct for geometric delay
VrefTau = Vref1p * np.exp(-2j*np.pi*ns_tau.reshape((1,-1))*fMHz.reshape((-1,1))*1e-3)
# replace the phase in RFI dominated channels; keep the leading-mode solution
VrefTau_lead = VrefTau.copy()
VrefTau, rfi_chan, rfi_match, rfi_tau = rfi_phase_fix(VrefTau, fMHz, aref, method=rfi_fix,
        thr=rfi_thr, win=rfi_win, pad=pad)
print('RFI phase fix (%s): %d channels'%(rfi_fix, rfi_chan.sum()))

ofile = '%s/eigenvector_TauGeo_correct.npy'%cdir
np.save(ofile, VrefTau.data)
ofile = '%s/eigenvector_TauGeo_correct_lead.npy'%cdir
np.save(ofile, VrefTau_lead.data)

## plot the normalization and eigenvector for each row
fig, s2d = plt.subplots(4,4,figsize=(10,8), sharex=True, sharey=True)
sub = s2d.flatten()
med_auto = np.ma.median(auto, axis=0, keepdims=True)
auto2 = auto/med_auto
#normCorr = (np.abs(VrefTau.T)/0.25 / auto2 / del_SEFD).reshape(1,nAnt,nChan0)
normCorr = (np.abs(VrefTau.T)/0.25 / auto2 * wt_SEFD.reshape(nAnt,1)).reshape(1,nAnt,nChan0)
phiCorr = np.exp(-1.j * np.angle(VrefTau.T)).reshape(1,nAnt,nChan0)
fcal2 = '%s/solution_2ndCal.npz'%(cdir,)
phiCorr_lead = np.exp(-1.j * np.angle(VrefTau_lead.T)).reshape(1,nAnt,nChan0)
np.savez(fcal2, auto2=auto2, tau_i=VrefTau, wt_SEFD=wt_SEFD, phiCorr=phiCorr, normCorr=normCorr, del_SEFD=del_SEFD,
        tau_i_lead=VrefTau_lead, phiCorr_lead=phiCorr_lead, rfi_fix=rfi_fix, rfi_chan=rfi_chan, rfi_match=rfi_match,
        ew_mode=(open('%s/ew_mode.txt'%cdir).read().strip() if os.path.isfile('%s/ew_mode.txt'%cdir) else 'peak'))
# auto2: relative ampld btw rows
# tau_i: eigenvector including instrument delay and weighting between rows (RFI channels replaced)
# tau_i_lead, phiCorr_lead: leading-mode solution before the RFI-channel replacement
# rfi_chan: True where the phase was replaced; rfi_match: coherence of the leading mode with the delay model

med_auto2 = np.median(auto2, axis=1)
med_Vamp = np.median(np.abs(VrefTau), axis=0)
print('norm:', med_auto2)
print('Vamp:', med_Vamp)
fnorm = '%s/ant_norm_correct.txt'%cdir
with open(fnorm, 'w') as fh:
    print('# normalization correction needed are (ns):', file=fh)
    line2 = ' '.join(['%.3f'%x for x in 1/med_auto2])
    print("--norm '%s'"%line2, file=fh)

for i in range(nFPGA):
    ax = sub[i]
    ax.plot(fMHz, 1/auto2[i], label='rel.gain')
    ax.plot(fMHz, np.abs(VrefTau[:,i])/0.25, label='abs(V)/0.25')
    ax.plot(fMHz, 1/del_SEFD[i], color='g', alpha=0.5, lw=0.5, label='1/del_SEFD')
    ax.plot(fMHz, np.ones(nChan0)*wt_SEFD[i], color='g', ls='--', label='wt_SEFD')
    ax.plot(fMHz, normCorr[0,i], color='k', ls=':', lw=2, label='normCorr')
    if (i == 0):
        ax.legend()
    if (i>=12):
        ax.set_xlabel('Frequency (MHz)')
    if (i%4==0):
        ax.set_ylabel('rel.strength')
    ax.set_ylim(0, 2)

fig.tight_layout(rect=[0,0.03,1,0.95])
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/weighting.png'%cdir)
plt.close(fig)


## delay fitting
FTVref = np.fft.fft(VrefTau, n=int(nChan0*pad), axis=0)
FTVref = np.fft.fftshift(FTVref, axes=0)
peak_lag = np.abs(FTVref).argmax(axis=0) - int(pad*nChan0/2)
#print(peak_lag)
peak_ns = peak_lag * 1e9/400e6 / pad # convert to ns
#print(peak_ns)
# coarse delay correction
VrefC = VrefTau*np.exp(-2j*np.pi*peak_ns.reshape((1,-1))*fMHz.reshape((-1,1))*1e-3)
# fine delay correction
#medphi = np.median(np.angle(VrefC), axis=0)
med_r = np.median(VrefC.real, axis=0)
med_i = np.median(VrefC.imag, axis=0)
medphi = np.angle(med_r + 1.j*med_i)
dtau = medphi / (2.*np.pi) * lam.mean() / 2.998e8 * 1e9 # ns
#print(dtau)
VrefF = VrefC*np.exp(-2j*np.pi*dtau.reshape((1,-1))*fMHz.reshape((-1,1))*1e-3)
tauCorr = -(peak_ns + dtau)
#tauStr = ', '.join(['%.3f'%x for x in tauCorr])

ftau = '%s/ant_delay_correct.txt'%cdir
with open(ftau, 'w') as fh:
    print('# delay correction needed are (ns):', file=fh)
    line = ' '.join(['%.3f'%x for x in tauCorr])
    print("--ds '%s'"%line, file=fh)

print('\ndelay correction needed (ns):')
print("--ds '%s'"%line, "--norm '%s'"%line2)
print('')


fig, s2d = plt.subplots(4,4,figsize=(24,16), sharex=True, sharey=True)
sub = s2d.flatten()

for i in range(nFPGA):
    ax = sub[i]
    ax.plot(fMHz, np.angle(VrefTau_lead[:,i]), color='k', marker='.', ms=2, ls='none', alpha=0.4, label='rem_geo(lead)')
    ax.plot(fMHz, np.angle(VrefTau[:,i]), color='gray', marker='.', ls='none', label='rem_geo')
    ax.plot(fMHz, np.angle(VrefC[:,i]), color='orange', marker='.', ls='none', label='rem_coarse')
    ax.plot(fMHz, np.angle(VrefF[:,i]), color='b', marker='.', ls='none', label='rem_fine')
    ax.text(0.05, 0.90, 'tau: %.3f'%tauCorr[i], transform=ax.transAxes)
    ax.grid()
    if (i==0):
        ax.legend()

for i in range(4):
    s2d[i,0].set_ylabel('Phase (rad)')
    s2d[1,i].set_xlabel('Frequency (MHz)')

fig.tight_layout(rect=[0,0.03,1,0.95])
png = '%s/ant_phase_correct.png'%cdir
fig.suptitle(png)
fig.savefig(png)
plt.close(fig)


if (make_copy and os.path.isdir(cdir_path)):
    if (cdir_path == '.'):
        print('skip copying to self')
    else:
        #cdir2 = '%s/%s'%(cdir_path, cdir)
        #if (not os.path.isdir(cdir2)):
        cmd = 'rsync -avu %s %s/'%(cdir, cdir_path)
        print(cmd)
        res = run(cmd, shell=True, capture_output=True)
        print(res.stdout)

