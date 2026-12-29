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

from  getStationConfig import *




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

## bf64 ##
nFPGA = 4
nBeam = nFPGA*nAnt
nNode = 2  # number of ring buffers, each handling 200 MHz BW
nChan = nChan0//nNode
start_off = 0          # for bf64, 400-600MHz is order=2
## bf64 ##


nFrame = 4096 #1000

no_bitmap = False
msb = False         # --msb: floored 4-bit quantisation, code k stands for k + 0.5 (2026-12-29)
RefAntID = 0
pad  = 32   # fft padding factor; for dividing the lag sample to finer resolution

sitename = 'longtien'
src  = 'sun'
make_copy = True

separation_m  = 2.0          # row spacing in meters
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
copy_set = False
chlim = None

## arbitrary number
flux_sun_410MHz = 5.0e5 # Jy
flux_sun_610MHz = 7.0e5 # Jy

# MobileMark LPDA;  Ehwhm, Hhwhm= (40, 35) for MED
Antenna = {
    "MMLPDA"    : {"Gain": 6., "Ehwhm": 30., "Hhwhm": 60.},
    "ASIAALPDA" : {"Gain": 8., "Ehwhm": 30., "Hhwhm": 45.},
    "MED"       : {"Gain": 8., "Ehwhm": 40., "Hhwhm": 35.}
}

## with MED by default
antenna_type = 'MED'

G0 = Antenna[antenna_type]['Gain']     #7.0 # dB
## beam width
EW_hwhm   = Antenna[antenna_type]['Ehwhm'] # E-W beam half width (deg) at half max
hwhm_set = False
att1d = False    # True: old separable attenuation (--att1d)
NS_hwhm   = Antenna[antenna_type]['Hhwhm'] # N-S beam half width (deg) at half max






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
    --chlim CHMIN CHMAX
                # specify the delay fitting channel range
    --bmax BB   # use the recorded EW beam BB (no re-steering; same as --ew BB)
    --ew MODE   # EW beam of each row: 'src' (default): the 16 first-stage beams combined into a beam
                # toward --src (zcu216 bfm1 logs: -t pos*, beam0, theta_off, --aconf; or -t idt);
                # 'peak': the recorded beam with the most power (before 2026-12-23 the only way);
                # a number: that recorded beam (integer) or a re-steered column (real)
    --ew_eps E  # re-steering regularization (default 0.01)
    --ew_beam0 B  # first-stage beam0 (default: from the bfm1 logs)
    --ew_site CODE  # station code for the source direction (default: from --site)
    --bfm1dir DIR   # zcu216 bfm1 log folder (default /data/burstt-log/bfm1)
    --gant G0   # antenna forward gain in dB
                # default: %.1f
    --hwhm EW NS # enter the EW and NS hphm beam width in deg
                # default: %.1f %.1f
    --ant antenna_type  # 'MMLPDA', 'ASIAALPDA', 'MED' use pre-defined gain and beamwidth (default: %s)

    --msb       # floored 4-bit quantisation (MSB bitstreams): decode code k as k + 0.5
    --copy DIR  # change the copying destination for 2nd_cal results
                # default: site-dependent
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
''' % (pg, nFrame, separation_m, theta_rot_deg, sitename, src, flux_sun_410MHz, flux_sun_610MHz, G0, EW_hwhm, NS_hwhm, antenna_type, rfi_fix, rfi_thr, rfi_win)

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
        separation_m = float(inp.pop(0))
    elif (k == '--aref'):
        RefAntID = int(inp.pop(0))
    elif (k == '--site'):
        sitename = inp.pop(0)
    elif (k == '--src'):
        src = inp.pop(0)
    elif (k == '--interp'):
        flux_sun_410MHz = float(inp.pop(0))
        flux_sun_610MHz = float(inp.pop(0))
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
    elif (k == '--chlim'):
        ch1 = int(inp.pop(0))
        ch2 = int(inp.pop(0))
        chlim = [ch1, ch2]
    elif (k == '--gant'):
        G0 = float(inp.pop(0))
    elif (k == '--hwhm'):
        hwhm_set = True
        EW_hwhm = float(inp.pop(0))
        NS_hwhm = float(inp.pop(0))
    elif (k == '--ant'):
        ant_ = inp.pop(0)
        if ant_.upper() in Antenna:
            antenna_type = ant_
            print("use pre-defined antenna type: [%s]"%ant_)
        else:
            print("unknown antenna type: [%s]. Ignore"%ant_)
    elif (k == '--copy'):
        cdir_path = inp.pop(0)
        copy_set = True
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
    elif (k == '--no-bitmap'):
        no_bitmap = True
    elif (k.startswith('_')):
        sys.exit('unknown option: %s'%k)
    else:
        files.append(k)


G0 = Antenna[antenna_type]['Gain']     #7.0 # dB
## beam width
if not hwhm_set:     # keep a user --hwhm (it used to be overwritten here)
    EW_hwhm   = Antenna[antenna_type]['Ehwhm'] # E-W beam half width (deg) at half max
    NS_hwhm   = Antenna[antenna_type]['Hhwhm'] # N-S beam half width (deg) at half max

print(f'antenna gain {G0} dBi, half-width hallf maximum = {EW_hwhm} deg (E-W), {NS_hwhm} deg (N-S)')
print(f'reference antenna: {RefAntID}')

if (chlim is None):
    ch1 = 0
    ch2 = nChan0
else:
    ch1 = chlim[0]
    ch2 = chlim[1]
chlim = [ch1, ch2]

nBaseline = int(nFPGA*(nFPGA-1)/2)
#nPack = nFPGA * nFrame // 4 ## bf256
nPack = nFPGA * nFrame // 1 ## bf64

#files = glob('/burstt3/disk?/data/ring*.20240808115800.bin')
#files = glob('./burstt2/ring*.20240807115800.bin')
files.sort()
print(files)
nFile = len(files)
epochs = filesEpoch(files, hdver=2, meta=64)
print('epochs:', epochs)

# extract timestamp from file name; files for different ring buffers should have identical timestamp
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
    print('ep0', epoch0, 'dt0', dt0)
else:
    sys.exit('more than one timestamp found. abort!')


cdir = 'cal_%s.check'%(stamp_name,)
call('mkdir -p %s'%cdir, shell=True)


# use general station config
# Overwrite current setting if station name is found
station_config = GetStationConfig(sitename)
print(f'Station Config for {sitename}: ', station_config)
if station_config:
    #sitename = station_config["Name"]
    sitename = station_config["Code"]
    theta_rot_deg = station_config["Rotate_deg"]
    # overwrite the arguments
    #nAnt    = station_config["NAntPerRow"]
    #nRow    = station_config["NRow"]
    separation_m = station_config["Spacing_NS_m"]
#else:
#    sys.exit('Invalid site name: %s' % sitename)

#if (sitename == 'longtien' or sitename.lower()=='ltn'):
#    cdir_path = '/burstt5/disk1/2nd_cal'
    #theta_rot_deg = 0.5
    #separation_m = 2.0
#elif (sitename == 'lyudao' or sitename.lower()=='grn'):
#    cdir_path = '/burstt6/disk8/2nd_cal'
    #separation_m = 1.0
    #theta_rot_deg = 0.0
#elif (sitename == 'fushan6' or sitename.lower()=='fus'):
#    cdir_path = '/burstt12/disk12/2nd_cal'
    #theta_rot_deg = -3.0
    #separation_m = 1.0

## unified copy path (a --copy DIR is kept: it used to be overwritten here)
if not copy_set:
    cdir_path = '/data/2nd_cal'

if (not os.path.isdir(cdir_path)):
    cdir_path = '.'


## added (2026-03-26, Sujin)
if flim[0] == 400:
    start_off = -2  # for bf64, 400-600MHz is order=2


freq_MHz = np.linspace(flim[0], flim[1], nChan0, endpoint=False)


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
        start_chan = nChan * (order0 + start_off)
        wfreq = np.arange(start_chan, start_chan+nChan)
        print('order:', order0, data0.shape, 'time', time.time()-t0, 'sec')
        spec1[:,:,:,wfreq] = data0
        spec1[:,:,:,wfreq].mask = False



    inten1 = np.mean(np.ma.abs(spec1[:,:,:,chlim[0]:chlim[1]])**2, axis=3)    # shape(nFPGA, nFrame, nAnt)
    xx = np.arange(nFrame)
    ## estimate the peak beam  along E-W
    inten2 = np.mean(inten1, axis=(0,1))    # shape(nAnt,) or nBeam
    if (bmax is None):
        bb = np.ma.argmax(inten2)
    else:
        bb = bmax

    fig, sub = plt.subplots(nFPGA,nAnt,figsize=(32,12),sharey=True, sharex=True)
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
            az_, el_, l_ew, m_ew = ER.source_lm(src, epoch0, ew_site or sitename)
            print('EW: %s at az %.1f el %.1f deg: l %+.4f, m %+.4f (%s)' % (src, az_, el_, l_ew, m_ew, ew_site or sitename))
        else:
            l_ew = float(ER.col_sin(float(ew_mode), ei))
        w_ew, g_ew, q_ew = ER.ew_weights(freq_MHz, l_ew, ei, eps=ew_eps)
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
    coeff1 = np.ma.zeros((nBaseline,nChan0), dtype=complex)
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
    cov1 = np.zeros((nFPGA,nFPGA, nChan0), dtype=complex)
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
    nBaseline = int(nFPGA*(nFPGA-1)/2)
    coeff1 = np.ma.zeros((nBaseline,nChan0), dtype=complex)
    b = -1
    for ai in range(nFPGA-1):
        for aj in range(ai+1,nFPGA):
            b += 1
            #print(b, ai,aj)
            coeff1[b] = cov1[ai,aj]



fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(16,9), sharey=True, sharex=True)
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
        ax.plot(freq_MHz, np.ma.angle(coeff1[b]), 'b.')
        #ax.plot(freq_MHz, np.angle(coeff1[b]*np.exp(2j*np.pi*freq_MHz*1e-3*tau1)), 'c.', label='SEFD*lam^2')
        ax.set_ylim(-3.3, 3.3)
        ax.grid()
        
        if (ii==jj):
            ax.set_ylabel('Phase (rad)')
            ax.set_xlabel('Frequency (MHz)')
        
fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/coeff_phase_raw.png'%cdir)
plt.close(fig)




fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(16,9), sharey=True, sharex=True)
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
        ax.plot(freq_MHz, np.ma.abs(coeff1[b]), 'b.')
        ax.grid()
        
        if (ii==jj):
            ax.set_ylabel('abs(coeff)')
            ax.set_xlabel('Frequency (MHz)')
        
fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/coeff_ampld.png'%cdir)
plt.close(fig)


## for attenuation correction
# direction to the source -> offset angle from antenna boresight, assumed toward the zenith (not true for OGW and PYC)
dtarr = [dt0]
az, el = getAzEl(dtarr, body=src, site=sitename)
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
flux = flux_sun_410MHz + (freq_MHz-410)*(flux_sun_610MHz-flux_sun_410MHz)/200.
flux *= att0[0]

SEFD1 = flux.reshape((1,nChan0))/np.ma.abs(coeff1) * (1.-np.ma.abs(coeff1))
lambda_m = 2.998e8/(freq_MHz*1e6)  # meter

#  scaled relative to SEFD at 400 MHz
mSEFD1 = SEFD1 / (freq_MHz/400.)**2


fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(16,9), sharey=True, sharex=True)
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
        ax.plot(freq_MHz, mSEFD1[b], 'b.', label='SEFD*lam^2')
        ax.plot(freq_MHz, SEFD1[b], 'c.', label='SEFD')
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
B = np.zeros((nBaseline, nFPGA))
b = -1
for ai in range(nFPGA-1):
    for aj in range(ai+1, nFPGA):
        b += 1
        if (ai in ant_flag or aj in ant_flag):
            continue # keep coefficient as zero
        else:
            B[b,ai] = 0.5
            B[b,aj] = 0.5


# pseudo-inverse
Binv = pinv(B)
# shape (nAnt, nBaseline)

# model M = Ainv . D
# residual R = B . M - D
D = np.log10(mSEFD1)    # data, shape:(nBaseline, nChan)
M = np.dot(Binv, D)     # model, shape:(nAnt,)
BM = np.dot(B, M)
R = BM - D              # residual, shape: (nBaseline, nChan)
amSEFD1 = 10**(M)       # linear modified SEFD per ant, shape: (nAnt, nChan)
med_SEFD = np.median(amSEFD1, axis=0, keepdims=True) # median between antennas
del_SEFD = amSEFD1/med_SEFD
wt_SEFD = 1./np.median(del_SEFD[:,chlim[0]:chlim[1]], axis=1) # weighting based on relative SEFD
print('wt_SEFD:', wt_SEFD)
med_aSEFD = np.median(amSEFD1[:,chlim[0]:chlim[1]], axis=1)

fig, s2d = plt.subplots(2,2,figsize=(12,8), sharex=True, sharey=True)
sub = s2d.flatten()
for ai in range(nFPGA):
    ax = sub[ai]
    ax.plot(freq_MHz, amSEFD1[ai]/1e6)
    ax.set_yscale('log')
    ax.set_ylim(0.03, 1.00)
    ax.grid(True, which='both')
    ax.text(0.02, 0.02, 'Row%02d: %.3fMJy'%(ai+1, med_aSEFD[ai]/1e6), color='r', transform=ax.transAxes)
    ax.axhline(med_aSEFD[ai]/1e6, color='r', ls=':')

for i in range(2):
    s2d[i,0].set_ylabel('mSEFD (MJy)')
    s2d[1,i].set_xlabel('Frequency (MHz)')

fig.tight_layout()
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/ant_SEFD.png'%cdir)
plt.close(fig)


## convert to Tsys
gain = 10.**(G0/10.)

Aeff = lambda_m**2*gain/(4.*np.pi)  # meter^2
Aeff *= nAnt    # after bf16
scale = Aeff / (2*1.38e-23) * 1e-26
Tsys1 = SEFD1 * scale


fig, sub = plt.subplots(nFPGA-1,nFPGA-1,figsize=(16,9), sharey=True, sharex=True)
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
        ax.plot(freq_MHz, Tsys1[b], 'b.', label='Tsys')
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
    ax.plot(freq_MHz, 10*np.log10(W1[:,i]))

ax.set_xlabel('Frequency (MHz)')
ax.set_ylabel('W (dB)')

fig.savefig('%s/eigenvalue.png'%cdir)
plt.close(fig)



# leading eigen vector (nChan0, nFPGA), supposedly from the cal source
#Vref1 = V1[:,:,-1]
Vref1 = np.ma.array(V1[:,:,-1], mask=~np.isfinite(V1[:,:,-1]))

fig, s2d = plt.subplots(2,2,figsize=(16,9), sharex=True, sharey=True)
sub = s2d.flatten()
# phase relative to ref one
Vref1p = Vref1 / (Vref1[:,RefAntID]/np.abs(Vref1[:,RefAntID])).reshape((-1,1))

for i in range(nFPGA):
    ax = sub[i]
    ax.plot(freq_MHz, np.angle(Vref1p[:,i]), 'b.')
    ax.set(xlabel='frequency (MHz)', ylabel='phase (rad)',
       title=f'FPGA {i}')

fig.savefig('%s/ant_phase_raw.png'%cdir)
plt.close(fig)



## define antenna positions
# start with no misalignment
print('array misalignment (deg):', theta_rot_deg)
theta_rot = theta_rot_deg / 180. * np.pi
pos0 = np.zeros((nFPGA,3))
pos0[:,1] = np.arange(nFPGA)*separation_m
pos = rot(pos0, theta_rot)
#print(pos0, pos)    # debug

tauGeo = get_tauGeo(dtarr, pos, body=src, site=sitename, aref=RefAntID)
ns_tau = tauGeo * 1e9
#print(ns_tau.shape)
print('geometric delay  (ns):', ns_tau)





#ns_deg = -8 # Sun offset in NS direction, deg
#ns_rad = ns_deg/180*np.pi
#ns_tau = pos * ns_rad / 2.998e8 * 1e9 # delay in ns

# correct for geometric delay
VrefTau = Vref1p * np.exp(-2j*np.pi*ns_tau.reshape((1,-1))*freq_MHz.reshape((-1,1))*1e-3)
nChan1 = ch2-ch1
VrefTau = VrefTau[ch1:ch2]
# replace the phase in RFI dominated channels; keep the leading-mode solution
VrefTau_lead = VrefTau.copy()
VrefTau, rfi_chan, rfi_match, rfi_tau = rfi_phase_fix(VrefTau, freq_MHz[ch1:ch2], RefAntID, method=rfi_fix,
        thr=rfi_thr, win=rfi_win, pad=pad)
print('RFI phase fix (%s): %d channels'%(rfi_fix, rfi_chan.sum()))

ofile = '%s/eigenvector_TauGeo_correct.npy'%cdir
np.save(ofile, VrefTau.data)
ofile = '%s/eigenvector_TauGeo_correct_lead.npy'%cdir
np.save(ofile, VrefTau_lead.data)

## plot the normalization and eigenvector for each row
fig, s2d = plt.subplots(2,2,figsize=(10,8), sharex=True, sharey=True)
sub = s2d.flatten()
med_auto = np.ma.median(auto, axis=0, keepdims=True)
auto2 = (auto/med_auto)[:,ch1:ch2]
med_auto2 = np.median(auto2[:,ch1:ch2], axis=1)
med_Vamp = np.median(np.abs(VrefTau)[ch1:ch2], axis=0)
#normCorr = (np.abs(VrefTau.T)/0.25 / auto2 / del_SEFD).reshape(1,nAnt,nChan0)
normCorr = np.zeros((1,nFPGA,nChan0))
print(VrefTau.shape, auto2.shape, wt_SEFD.shape)
normCorr[:,:,ch1:ch2] = (np.abs(VrefTau.T)/0.5 / auto2 * wt_SEFD.reshape(nFPGA,1)).reshape(1,nFPGA,nChan1)
phiCorr  = np.zeros((1,nFPGA,nChan0), dtype=complex)
phiCorr[:,:,ch1:ch2]  = np.exp(-1.j * np.angle(VrefTau.T)).reshape(1,nFPGA,nChan1)
fcal2 = '%s/solution_2ndCal.npz'%(cdir,)
phiCorr_lead = np.zeros((1,nFPGA,nChan0), dtype=complex)
phiCorr_lead[:,:,ch1:ch2] = np.exp(-1.j * np.angle(VrefTau_lead.T)).reshape(1,nFPGA,nChan1)
np.savez(fcal2, auto2=auto2, tau_i=VrefTau, wt_SEFD=wt_SEFD, phiCorr=phiCorr, normCorr=normCorr, del_SEFD=del_SEFD,
        tau_i_lead=VrefTau_lead, phiCorr_lead=phiCorr_lead, rfi_fix=rfi_fix, rfi_chan=rfi_chan, rfi_match=rfi_match,
        ew_mode=(open('%s/ew_mode.txt'%cdir).read().strip() if os.path.isfile('%s/ew_mode.txt'%cdir) else 'peak'))
# auto2: relative ampld btw rows
# tau_i: eigenvector including instrument delay and weighting between rows (RFI channels replaced)
# tau_i_lead, phiCorr_lead: leading-mode solution before the RFI-channel replacement
# rfi_chan: True where the phase was replaced (channels ch1:ch2); rfi_match: coherence of the leading mode with the delay model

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
    ax.plot(freq_MHz[ch1:ch2], 1/auto2[i], label='rel.gain')
    ax.plot(freq_MHz[ch1:ch2], np.abs(VrefTau[:,i])/0.5, label='abs(V)/0.5')
    ax.plot(freq_MHz[ch1:ch2], (1/del_SEFD[i])[ch1:ch2], color='g', alpha=0.5, lw=0.5, label='1/del_SEFD')
    ax.plot(freq_MHz[ch1:ch2], (np.ones(nChan1)*wt_SEFD[i]), color='g', ls='--', label='wt_SEFD')
    ax.plot(freq_MHz[ch1:ch2], normCorr[0,i][ch1:ch2], color='k', ls=':', lw=2, label='normCorr')
    if (i == 0):
        ax.legend()
    if (i>=2):
        ax.set_xlabel('Frequency (MHz)')
    if (i%4==0):
        ax.set_ylabel('rel.strength')
    ax.set_ylim(0, 2)

fig.tight_layout(rect=[0,0.03,1,0.95])
fig.subplots_adjust(wspace=0, hspace=0)
fig.savefig('%s/weighting.png'%cdir)
plt.close(fig)


## delay fitting
# find delay between FPGAs;  this uses periodicity of wrapped phase to find the delay:  2*pi* Df * tau = 2*pi; 
FTVref = np.fft.fft(VrefTau, n=int(nChan1*pad), axis=0)

# shift 0 to center -> delay range [0, 2t] -> [-t,t]
FTVref = np.fft.fftshift(FTVref, axes=0)    

# index at peak relative to center; index corresponds to a delay with interval =  1/(nChan0*pad * df) = 1/(BW*pad)
peak_lag = np.abs(FTVref).argmax(axis=0) - int(pad*nChan1/2)
#print(peak_lag)
#peak_ns = peak_lag * 1e9/400e6 / pad # convert to ns
peak_ns = peak_lag * 1e9/(400e6*nChan1/nChan0*pad)
#print('coarse delay correction (ns)', peak_ns)
# coarse delay correction
VrefC = VrefTau*np.exp(-2j*np.pi*peak_ns.reshape((1,-1))*freq_MHz[ch1:ch2].reshape((-1,1))*1e-3)
# fine delay correction
#medphi = np.median(np.angle(VrefC), axis=0)
med_r = np.median(VrefC.real, axis=0)
med_i = np.median(VrefC.imag, axis=0)
medphi = np.angle(med_r + 1.j*med_i)

# fine delay correction ; phase is supposedly near 0, e.g., residual from phase response of Rx
dtau = medphi / (2.*np.pi) * lambda_m[ch1:ch2].mean() / 2.998e8 * 1e9 # ns
#print(dtau)
VrefF = VrefC*np.exp(-2j*np.pi*dtau.reshape((1,-1))*freq_MHz[ch1:ch2].reshape((-1,1))*1e-3)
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


fig, s2d = plt.subplots(2,2,figsize=(12,8), sharex=True, sharey=True)
sub = s2d.flatten()

for i in range(nFPGA):
    ax = sub[i]
    ax.plot(freq_MHz[ch1:ch2], np.angle(VrefTau_lead[:,i]), color='k', marker='.', ms=2, ls='none', alpha=0.4, label='rem_geo(lead)')
    ax.plot(freq_MHz[ch1:ch2], np.angle(VrefTau[:,i]), color='gray', marker='.', ls='none', label='rem_geo')
    ax.plot(freq_MHz[ch1:ch2], np.angle(VrefC[:,i]), color='orange', marker='.', ls='none', label='rem_coarse')
    ax.plot(freq_MHz[ch1:ch2], np.angle(VrefF[:,i]), color='b', marker='.', ls='none', label='rem_fine')
    ax.text(0.05, 0.90, 'tau: %.3f'%tauCorr[i], transform=ax.transAxes)
    ax.grid()
    if (i==0):
        ax.legend()

for i in range(2):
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

