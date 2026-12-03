#!/usr/bin/env python

import sys, os.path
import re
import time, gc
from glob import glob
import matplotlib.pyplot as plt
from astropy.time import Time
from astropy.stats import sigma_clip
from numpy.linalg import pinv

from packet_func import *
from calibrate_func import *
from loadh5 import *
from pyplanet import *
from delay_func2 import *

import plot_util
from array_func import atten2d, atten2d_azel    # 2D Gaussian antenna attenuation (2026-11-15)

DB = loadDB()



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

def loadNoiseCov(fnoise, nA, freq_ref, localip_ref=None):
    '''
    noise covariance in raw voltage units, shape (nChan, nA, nA), from an eigen.h5 file
    (V3_coeff, W3_coeff and N3_coeff; the coeff covariance is rescaled by the voltage norm)
    inputs are reordered to localip_ref when both files carry the localip attribute
    '''
    V = np.asarray(np.ma.getdata(getData(fnoise, 'V3_coeff')))
    W = np.asarray(np.ma.getdata(getData(fnoise, 'W3_coeff')))
    N = np.ma.filled(getData(fnoise, 'N3_coeff'), 0.)       # (nAnt, nChan)
    fq = np.asarray(np.ma.getdata(getData(fnoise, 'freq')))
    if (V.shape[1] != nA):
        sys.exit('noise file %s has %d inputs, expected %d'%(fnoise, V.shape[1], nA))
    if (not np.allclose(fq, freq_ref)):
        sys.exit('noise file %s has different channels'%fnoise)
    R = np.matmul(V*W[:,None,:], V.conj().transpose(0,2,1))
    n = N.T
    R *= n[:,:,None]*n[:,None,:]
    nattrs = getAttrs(fnoise)
    lip = nattrs.get('localip') if nattrs is not None else None
    if (localip_ref is not None and lip is not None):
        lip = [x.decode() if isinstance(x,bytes) else str(x) for x in lip]
        ref = [x.decode() if isinstance(x,bytes) else str(x) for x in localip_ref]
        if (sorted(lip) != sorted(ref)):
            sys.exit('noise file %s covers different FPGAs: %s'%(fnoise, lip))
        nAf = nA//len(ref)
        perm = np.concatenate([np.arange(nAf)+lip.index(x)*nAf for x in ref])
        R = R[:,perm][:,:,perm]
    return R


def noiseLead(V, W, N, Rn, method='gev', load=1e-3, ant_flag=[]):
    '''
    leading calibrator mode in the presence of a known noise covariance
    input:
        V, W: eigen decomposition of the on-source coeff covariance (nChan,nA,nA), (nChan,nA)
        N:    its voltage norm (nA, nChan)
        Rn:   noise covariance in raw voltage units (nChan, nA, nA)
        method:
            'gev' solve C a = lam Rn a; the steering vector is Rn^(1/2) times the leading
                  whitened eigenvector. Insensitive to an overall gain change between the two
                  data sets, and suppresses RFI/sky that is present in both.
            'sub' leading eigenvector of C - Rn (needs stable gains between the two data sets)
    output:
        LV  (nChan, nA): calibrator steering vector in the normalized-voltage space of V,
                         same convention as V[:,:,-1]; unit norm
        lam (nChan,):    leading (generalized) eigenvalue
    '''
    n = np.ma.filled(N, 0.).T                               # (nChan, nA)
    nChan, nA = n.shape
    C = np.matmul(V*W[:,None,:], V.conj().transpose(0,2,1)) * n[:,:,None]*n[:,None,:]
    use = np.ones(nA, dtype=bool)
    use[list(ant_flag)] = False
    use &= (n > 0).any(axis=0)
    ui = np.where(use)[0]
    Cg = C[:,ui][:,:,ui]
    Rg = Rn[:,ui][:,:,ui]
    nu = len(ui)
    LV = np.zeros((nChan, nA), dtype=complex)
    lam = np.zeros(nChan)
    if (method == 'sub'):
        w, v = np.linalg.eigh(Cg - Rg)
        a = v[:,:,-1]
        lam = w[:,-1]
    else:
        d = np.real(np.einsum('cii->c', Rg))/nu
        dz = (d <= 0)
        d[dz] = 1.
        Rl = Rg + (load*d)[:,None,None]*np.eye(nu)[None]
        Rl[dz] = np.eye(nu)
        L = np.linalg.cholesky(Rl)
        Li = np.linalg.inv(L)
        M = np.matmul(np.matmul(Li, Cg), Li.conj().transpose(0,2,1))
        w, v = np.linalg.eigh(M)
        a = np.matmul(L, v[:,:,-1:])[:,:,0]
        lam = w[:,-1]
    ng = n[:,ui]
    a = np.where(ng > 0, a/np.where(ng > 0, ng, 1.), 0.)    # back to normalized-voltage space
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    LV[:,ui] = a
    return LV, lam


def writeRfiModes(fname, sl):
    '''
    strongest modes of the noise covariance for inputs sl (one FPGA row), saved for -t pos_rfi
    (raw 16-bit voltage space, same format as make_rfi_modes.py)
    '''
    from make_rfi_modes import rawRowModes, rfiChannels, saveModes
    R = noise_R[:, sl][:, :, sl]
    vec, lam, alive = rawRowModes(R, rfim_nmode)
    rchan = rfiChannels(lam, freq, rfim_thr, rfim_bands)
    saveModes(fname, vec, lam, rchan, freq, 'raw', np.array(noise_files), rfim_thr, alive)
    print('rfiModes: %s, %d channels'%(os.path.basename(fname), rchan.sum()))


def applyNoise(LV0, V, W, N, nA, localip_ref, ant_flag):
    '''
    replace the leading mode LV0 by the noise-corrected solution and report the change
    '''
    Rn = None
    for fn in noise_files:
        print('loading noise covariance:', fn)
        R1 = loadNoiseCov(fn, nA, freq, localip_ref)
        Rn = R1 if Rn is None else Rn + R1
    Rn /= len(noise_files)
    global noise_R
    noise_R = Rn
    LV, lam = noiseLead(V, W, N, Rn, method=noise_method, load=noise_load, ant_flag=ant_flag)
    ov = np.abs(np.sum(np.conj(np.ma.filled(LV0,0.))*LV, axis=1))/np.maximum(
            np.linalg.norm(np.ma.filled(LV0,0.), axis=1), 1e-30)
    for lo in range(int(flim[0]), int(flim[1]), 50):
        m = (freq >= lo) & (freq < lo+50)
        print('  noise-corrected (%s) %d-%d MHz: median lam %.2f, overlap with plain leading mode %.4f'%(
            noise_method, lo, lo+50, np.median(lam[m]), np.median(ov[m])))
    return LV, lam


bitwidth = 16
nAnt    = 16
nChan   = 1024
flim    = [300., 700.]
blocklen = 128000
nBlock  = 1
autoblock = True
nPack   = 10000
p0      = 0
hdver   = 2
meta    = 64
order_off = 0
fout    = 'output.eigen.h5'
user_fout = False
no_bitmap = False
hdlen   = 64
paylen  = 8192
combine = False
group_ts = False     # --group: run each timestamp group of --combine input files
group_partial = False
group_jobs = 1
group_list = False
redo    = False
nPool   = 4
do_model = True
body    = 'sun'
site    = 'fushan6'
arr_config = '16x1.0y0.5'
rows    = None
aref    = None
theta_rot = None
## IAA ant beam width in deg
EW_hwhm = 33.
att1d = False    # True: old separable attenuation (--att1d)
NS_hwhm = 46.
## solar flux placeholder
f410 = 5e5
f610 = 7e5
## misc
chlim   = None

pad  = 32


ant_flag = []
nFlag   = 0
## phase correction over RFI dominated channels
rfi_fix = 'interp'      # 'interp', 'delay' or 'none'
rfi_thr = 0.75          # flag channels whose model coherence < rfi_thr x median
rfi_win = 33            # channels used to smooth the residual phase
## noise covariance (sky/RFI without the calibrator, e.g. NS-off) to improve the calibrator solution
noise_files  = []       # eigen.h5 files (same inputs and channels) giving the noise covariance
noise_method = 'gev'    # 'gev': generalized eigenvector C a = lam R a; 'sub': leading mode of C - R
noise_load   = 1e-3     # diagonal loading of R, fraction of its mean diagonal
noise_R      = None     # noise covariance (raw units) once loaded, for the rfiModes files
rfim_thr     = 20.      # rfiModes: keep channels whose leading whitened eigenvalue exceeds this
rfim_bands   = None     # rfiModes: restrict to these bands [[lo,hi],...] in MHz
rfim_nmode   = 3        # rfiModes: modes stored per channel

usage   = '''
compute covariance matrix and save the eigenmodes from a FPGA binary file
if multiple files are given, two modes are available:
    the default mode is to process each file (16-element) independently
    the combine mode will group the files into a larger array 
        (nFile*nAnt-element) for covariance computation

syntax:
    %s <bin file(s)> [options]

options are:
    --hwhm EW NS # half width at half max of the antenna beam in deg (default 30 46)
    --att1d      # old separable attenuation on projected angles (default: 2D Gaussian on the true off-axis angle)
    -n nPack    # read nPack from the binary file (%d)

    --p0 p0     # starting packet offset (%d)

    --blocklen blocklen
                # change the packet number per block
                # (default: %d)
    --nB nB     # specify the block length of the binary data
                # (default: determined by autoblock %d)
    -o fout     # specify an output file name
                # (default: timestamped name in --combine mode,
                # otherwise %s)
    --flag 'ant(s)'
                # specify the input number (0--nAnt*nFPGA) to be flagged
    --hd VER    # header version (1, 2)
                # (default: %d)
    --meta bytes # number of bytes in the ring buffer or file metadata
                # ring buffer: 128 bytes
                # file: 64 bytes
                # (default: %d)
    --combine   # combine the bin files to for a larger covariance matrix
    --group     # (needs --combine) sort the input files into groups by the timestamp
                # in the file name and run each group as a separate --combine job
                # (one 1stcal_<timestamp>.eigen.h5 per group), e.g.
                #   save_eigenmode.py --combine --group /burstt1?/disk?/data/fpga?.20261203_0[1-3]*Z.bin
                # groups with fewer files than the largest group are skipped (see --group-partial);
                # a failed group does not stop the others; exit status 1 if any group failed
    --group-partial  # also run the groups with fewer files than the largest group
    --group-jobs N   # run N groups in parallel; each job's output goes to group_<timestamp>.log
                     # (default: 1, sequential, output to the terminal)
    --group-list     # only print the groups and the commands, do not run them
    --array <CONFIG>
                # specify the array config (predefined or a config filename)
                # (default: %s)
    --flim LOW HIGH
                # specify the frequency range in MHz
                # (%.0f %.0f)
    --chlim MIN MAX
                # channel range used for spectral avg
    --rows 'rows'
                # specify the rows of the files in the --combine mode
                # quote the numbers, separate with spaces
                # default to the first nFile rows
    --aref aref # choose a reference antenna for geometric delay calc
                # default to the array origin
    --body <BODY>   # set the target to calculate geometric delay
                    # (default: %s)
    --interp f410 f610
                    # solar flux in Jy at 410MHz and 610MHz respectively
                    3 (default: %.2e %.2e)
    --site <SITE>   # specify the site (pre-defined sites)
                    # (default: %s)
    --rot theta_rot # the array misalignment angle in deg
                    # default to 0.0 if a config file is provided
                    # or the predefined value of the site
                    # (fushan6 default to -3.0)
                    # (longtien default to +0.5)
                    # 0.0 if it is not defined yet

    --redo      # re-generate eigenmodes
                # (default is to plot existing eigenmodes)
    --pool nPool
                # number of channel partitions in makeCov2; the covariance
                # diagonal is averaged within each partition (as in the old makeCov)
                # (default: %d)
    --rfi-fix METHOD
                # phase correction in the channels where the leading mode is not
                # the calibrator (RFI): 'interp' (delay model x residual phase
                # interpolated from clean channels), 'delay' (delay model only),
                # or 'none'. The leading-mode solution is kept as
                # 'eigenvector_lead' in antCals.npz
                # (default: %s)
    --rfi-thr THR   # flag channels whose coherence with the model is below
                    # THR x median (default: %.2f)
    --rfi-win NCH   # channels used to smooth the residual phase (default: %d)

    --noise <eigen.h5>
                # noise covariance (same inputs, no calibrator: NS-off, off-source, or
                # the same field at another time) used to improve the calibrator mode.
                # Repeat the option to average several files. Combine (--combine) and
                # single-file modes; the files are matched by localip when available.
    --noise-method gev|sub
                # gev: generalized eigenvector (C a = lam R a), default
                # sub: leading mode of C - R (needs identical gains in both data sets)
    --noise-load L
                # diagonal loading of R as a fraction of its mean diagonal (1e-3)
                # with --noise, rfiModes.npz files (strongest RFI modes per row, from the
                # noise covariance) are written next to antCals.npz, for
                # zcu216_writeBFM_log.py -t pos_rfi -b3 (see also make_rfi_modes.py)
    --rfi-modes-thr T       # keep channels with leading whitened eigenvalue above T (20)
    --rfi-modes-bands 'lo-hi lo-hi'  # restrict the rfiModes channels to these bands (MHz)
    --rfi-modes-nmode N     # modes stored per channel (3)

    (special)
    --no-bitmap # ignore the bitmap
    --4bit      # read 4-bit data
    --ooff OFF  # offset added to the packet_order

''' % (pg, nPack, p0, blocklen, nBlock, fout, hdver, meta, arr_config, flim[0], flim[1], body, f410, f610, site, nPool, rfi_fix, rfi_thr, rfi_win)

if (len(inp) < 1):
    sys.exit(usage)

files0 = []
argv_all = list(inp)    # for --group: the options are passed on to each group's job
file_pos = []
skip_pos = []
while (inp):
    k = inp.pop(0)
    if (k == '--att1d'):
        att1d = True
        continue
    if (k == '--hwhm'):
        EW_hwhm = float(inp.pop(0))
        NS_hwhm = float(inp.pop(0))
        continue
    if (k == '-n'):
        nPack = int(inp.pop(0))
    elif (k == '--p0'):
        p0 = int(inp.pop(0))
    elif (k == '--blocklen'):
        blocklen = int(inp.pop(0))
    elif (k == '--nB'):
        nBlock = int(inp.pop(0))
    elif (k == '-o'):
        user_fout = True
        fout = inp.pop(0)
    elif (k == '--flag'):
        tmp = inp.pop(0).split()
        ant_flag = [int(x) for x in tmp]
        print('ant_flag:', ant_flag)
        nFlag = len(ant_flag)
    elif (k == '--no-bitmap'):
        no_bitmap = True
    elif (k == '--4bit'):
        bitwidth = 4
    elif (k == '--hd'):
        hdver = int(inp.pop(0))
    elif (k == '--meta'):
        meta = int(inp.pop(0))
        hdver = 2   # override
    elif (k == '--ooff'):
        order_off = int(inp.pop(0))
    elif (k == '--combine'):
        combine = True
    elif (k == '--array'):
        arr_config = inp.pop(0)
    elif (k == '--rows'):
        tmp = inp.pop(0)
        rows = [int(x) for x in tmp.split()]
    elif (k == '--aref'):
        aref = int(inp.pop(0))
    elif (k == '--rfi-fix'):
        rfi_fix = inp.pop(0)
        if rfi_fix not in ('interp', 'delay', 'none'):
            sys.exit('--rfi-fix must be interp, delay or none')
    elif (k == '--rfi-thr'):
        rfi_thr = float(inp.pop(0))
    elif (k == '--rfi-win'):
        rfi_win = int(inp.pop(0))
    elif (k == '--body'):
        body = inp.pop(0)
    elif (k == '--interp'):
        f410 = float(inp.pop(0))
        f610 = float(inp.pop(0))
    elif (k == '--site'):
        site = inp.pop(0)
    elif (k == '--rot'):
        theta_rot = float(inp.pop(0))
    elif (k == '--flim'):
        flim[0] = float(inp.pop(0))
        flim[1] = float(inp.pop(0))
    elif (k == '--chlim'):
        chmin = int(inp.pop(0))
        chmax = int(inp.pop(0))
        chlim = [chmin, chmax]
    elif (k == '--redo'):
        redo = True
    elif (k == '--pool'):
        nPool = int(inp.pop(0))
    elif (k == '--noise'):
        noise_files.append(inp.pop(0))
    elif (k == '--noise-method'):
        noise_method = inp.pop(0)
        if noise_method not in ('gev', 'sub'):
            sys.exit('--noise-method must be gev or sub')
    elif (k == '--noise-load'):
        noise_load = float(inp.pop(0))
    elif (k == '--rfi-modes-thr'):
        rfim_thr = float(inp.pop(0))
    elif (k == '--rfi-modes-bands'):
        rfim_bands = [[float(x) for x in b.split('-')] for b in inp.pop(0).split()]
    elif (k == '--rfi-modes-nmode'):
        rfim_nmode = int(inp.pop(0))
    elif (k == '--group'):
        group_ts = True
        skip_pos.append(len(argv_all)-len(inp)-1)
    elif (k == '--group-partial'):
        group_partial = True
        skip_pos.append(len(argv_all)-len(inp)-1)
    elif (k == '--group-list'):
        group_list = True
        skip_pos.append(len(argv_all)-len(inp)-1)
    elif (k == '--group-jobs'):
        skip_pos += [len(argv_all)-len(inp)-1, len(argv_all)-len(inp)]
        group_jobs = int(inp.pop(0))
    elif (k.startswith('-')):
        sys.exit('unknown option: %s'%k)
    else:
        files0.append(k)
        file_pos.append(len(argv_all)-len(inp)-1)

# for autoblock
byteBlockBM = blocklen//8
byteBlock = (hdlen + paylen)*blocklen + byteBlockBM
# frequency in MHz
freq = np.linspace(flim[0], flim[1], nChan, endpoint=False)
if (chlim is None):
    chlim = [0, nChan]

nBl = int(nAnt * (nAnt-1) / 2)

# SH : we need to update pyplanet.py obsSite as well
if (site == 'fushan6' or site.lower() == 'fus'):
    if (theta_rot is None):
        theta_rot = -3.0    # sujin's number
        #theta_rot = -1.8    # old number
elif (site == 'longtien' or site.lower()=='ltn'): #or site == 'LTN'):
    if (arr_config == '16x1.0y0.5'):    # the default
        arr_config = '16x1.0y2.0'
        if (theta_rot is None):
            theta_rot = 0.5
elif (site == 'lyudao' or site.lower()=='grn'): # or site == 'GRN'):
    if (arr_config == '16x1.0y0.5'):    # the default
        arr_config = '16x1.0y1.0'
        if (theta_rot is None):
            #theta_rot = +1.7   #based on photogrametry
            theta_rot = 0.0   # new IAA LPDA, 20260630

if (theta_rot is None):
    theta_rot = 0.
print('using theta_rot:', theta_rot)


def file_timestamp(fbin):
    timestamp_matches = re.findall(r'(?<!\d)(\d{8}_\d{6}Z|\d{14})(?!\d)', os.path.basename(fbin))
    if len(timestamp_matches) != 1:
        return None
    timestamp = timestamp_matches[0]
    if len(timestamp) == 14:
        timestamp = '%s_%sZ'%(timestamp[:8],timestamp[8:])
    return timestamp

if (group_ts or group_list or group_partial or group_jobs != 1) and not combine:
    sys.exit('--group options require --combine')
if (group_list or group_partial or group_jobs != 1) and not group_ts:
    sys.exit('--group-partial/--group-jobs/--group-list require --group')

if (combine and group_ts):
    import subprocess
    groups = {}
    for fbin in files0:
        ts = file_timestamp(fbin)
        if ts is None:
            sys.exit('expected one YYYYMMDD_HHMMSSZ or YYYYMMDDHHMMSS timestamp in input filename: %s'%fbin)
        groups.setdefault(ts, []).append(fbin)
    if not groups:
        sys.exit('--group: no input files')
    if user_fout and len(groups) > 1:
        sys.exit('-o cannot be used with --group when the files have %d timestamps'%len(groups))
    nmax = max(len(v) for v in groups.values())
    drop = set(file_pos) | set(skip_pos)
    opts = [argv_all[i] for i in range(len(argv_all)) if i not in drop]
    me = os.path.abspath(pg)
    jobs = []
    print('--group: %d input files, %d timestamps'%(len(files0), len(groups)))
    for ts in sorted(groups):
        fl = groups[ts]
        ok = len(fl) == nmax or group_partial
        print('  %s  %2d files  %s'%(ts, len(fl), 'run' if ok else 'SKIP (fewer than %d files; --group-partial to run)'%nmax))
        if ok:
            jobs.append((ts, [sys.executable, '-u', me] + opts + fl))
    if group_list:
        for ts, cmd in jobs:
            print(' '.join(cmd))
        sys.exit(0)
    results = {}
    running = []
    t0g = time.time()
    def reap(block):
        for item in list(running):
            ts, p, fh = item
            if block or p.poll() is not None:
                results[ts] = p.wait()
                if fh is not None:
                    fh.close()
                running.remove(item)
                print('--group: %s finished, status %d (%.0f s elapsed)'%(ts, results[ts], time.time()-t0g), flush=True)
                if not block:
                    return
    for ts, cmd in jobs:
        while len(running) >= max(group_jobs, 1):
            time.sleep(2)
            reap(False)
        print('--group: start %s'%ts, flush=True)
        if group_jobs > 1:
            fh = open('group_%s.log'%ts, 'w')
            running.append((ts, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh))
        else:
            running.append((ts, subprocess.Popen(cmd), None))
            reap(True)
    while running:
        reap(True)
    bad = [ts for ts in results if results[ts] != 0]
    print('--group: %d groups run, %d failed%s, %d skipped'%(len(results), len(bad), (' (%s)'%' '.join(sorted(bad))) if bad else '', len(groups)-len(jobs)))
    sys.exit(1 if bad else 0)

if (combine):
    ts_all = sorted(set(file_timestamp(x) for x in files0) - {None})
    if len(ts_all) > 1:
        sys.exit("input files have different timestamps: %s (use --group to run each timestamp separately)"%", ".join(ts_all))
    file_timestamps = {}
    combine_rows = []
    for fbin in files0:
        timestamp_matches = re.findall(r'(?<!\d)(\d{8}_\d{6}Z|\d{14})(?!\d)', os.path.basename(fbin))
        if len(timestamp_matches) != 1:
            sys.exit('expected one YYYYMMDD_HHMMSSZ or YYYYMMDDHHMMSS timestamp in input filename: %s'%fbin)
        timestamp = timestamp_matches[0]
        if len(timestamp) == 14:
            timestamp = '%s_%sZ'%(timestamp[:8],timestamp[8:])
        file_timestamps[fbin] = timestamp

        with open(fbin, 'rb') as fh:
            fh.seek(64)
            header = fh.read(64)
        if len(header) != 64:
            sys.exit('incomplete 64-byte packet header in %s'%fbin)
        if header[-8:] != b'BURSTTTT':
            sys.exit('invalid packet-header trailer in %s: %r'%(fbin,header[-8:]))
        header_info = decHeader2(header, ip=True, verbose=False)
        if header_info is None:
            sys.exit('could not decode packet header in %s'%fbin)
        source_ip = header_info[5]
        ip_parts = source_ip.split('.')
        if len(ip_parts) != 4 or ip_parts[:3] != ['10','17','16']:
            sys.exit('unexpected source IP in %s: %s'%(fbin,source_ip))
        row = int(ip_parts[3])-8
        if row < 0 or row >= 16:
            sys.exit('source IP %s in %s does not identify row00-row15'%(source_ip,fbin))
        combine_rows.append(row)
        print('%s -> row%02d (source IP %s)'%(fbin,row,source_ip))

    if len(set(combine_rows)) != len(combine_rows):
        sys.exit('multiple input files resolve to the same row: %s'%combine_rows)
    if rows is not None and rows != combine_rows:
        sys.exit('--rows %s conflicts with packet-header rows %s'%(rows,combine_rows))
    rows = combine_rows
    unique_timestamps = sorted(set(file_timestamps.values()))
    if len(unique_timestamps) != 1:
        sys.exit('input files have different timestamps: %s (use --group to run each timestamp separately)'%', '.join(unique_timestamps))
    combine_timestamp = unique_timestamps[0]
    if not user_fout:
        fout = '1stcal_%s.eigen.h5'%combine_timestamp
    nLoop = 1
    loop_files = [files0]
else:
    nLoop = len(files0)
    loop_files = [[x] for x in files0]


t00 = time.time()

for ll in range(nLoop):
    files = loop_files[ll]

    nFile = len(files)
    if (not combine and not user_fout):
        if (nFile == 1):   # override default fout if input is a single file
            fout = files[0] + '.eigen.h5'
    cdir = '%s.check'%fout
    if (not os.path.isdir(cdir)):
        call('mkdir %s'%cdir, shell=True)
    print('eigenmode is saved in:', fout, '...')

    tag = '/'.join(os.path.abspath(cdir).split('/')[-2:])

    if (os.path.isfile(arr_config)):
        pos = arrayConf(arr_config, theta_rot=theta_rot)
        if (len(pos) != nFile*nAnt):
            sys.exit('array config %s has %d antennas, expected %d (nFile*nAnt, in input order)'%(arr_config,len(pos),nFile*nAnt))
    else:
        pos = arrayConf(arr_config, nFile, rows=rows, theta_rot=theta_rot)
    #print('debug:', 'pos.shape=',pos.shape, pos)
    if combine:
        if aref is None:
            aref = combine_rows[0]*nAnt
            aref_index = 0
            BVec = pos
        else:
            ref_row, ref_ant = divmod(aref, nAnt)
            if ref_row not in combine_rows:
                sys.exit('reference row%02d from --aref %d is not present in input rows %s'%
                        (ref_row,aref,combine_rows))
            aref_index = combine_rows.index(ref_row)*nAnt+ref_ant
            BVec = pos-pos[aref_index]
    else:
        if (aref is None):
            BVec = pos
            aref = 0
        else:
            BVec = pos - pos[aref]
        aref_index = aref


    if (os.path.isfile(fout) and not redo):
        attrs = getAttrs(fout)
        if (combine and attrs.get('localip') is not None):
            # the stored covariance keeps the input order it was made with; the geometry (pos, aref,
            # tauGeo) and the rowNN output folders follow the order of the files given now
            stored_rows = [int((x.decode() if isinstance(x,bytes) else str(x)).split('.')[-1])-8
                    for x in attrs['localip']]
            if (stored_rows != list(combine_rows)):
                sys.exit('%s was made with the inputs in row order %s, but the files are given in row order %s.\n'
                        'Give the files in the same order, or use --redo.'%(fout, stored_rows, list(combine_rows)))
        savN2 = getData(fout, 'N2_scale')
        savW2 = getData(fout, 'W2_scale')
        savV2 = getData(fout, 'V2_scale')
        savN3 = getData(fout, 'N3_coeff')
        savW3 = getData(fout, 'W3_coeff')
        savV3 = getData(fout, 'V3_coeff')
        tsec  = getData(fout, 'winSec')
        freq  = getData(fout, 'freq')
        coeff1 = getData(fout, 'coeff')
        #tauGeo = getData(fout, 'tauGeo')

    else:   # redo or file not exist
        attrs = {}
        attrs['bitwidth'] = bitwidth
        attrs['nPack'] = nPack
        attrs['p0'] = p0
        attrs['filename'] = files
        attrs['nAnt'] = nAnt
        attrs['nChan'] = nChan
        attrs['nFPGA'] = nFile
        attrs['aref'] = aref
        attrs['flim'] = flim

        ftime0 = None
        tsec = []
        savW2 = []  # 2 for scaled
        savV2 = []
        savN2 = []  # normalization used to scale the data
        savN2mask = []  # normalization used to scale the data
        savW3 = []  # 3 for coeff
        savV3 = []
        savN3 = []
        savN3mask = []

        if (bitwidth==4):
            nFrame = nPack // 2
        elif (bitwidth==16):
            nFrame = nPack // 8
        # note, the shape is after transpose
        spec = np.ma.array(np.zeros((nFile,nAnt,nFrame,nChan), dtype=complex), mask=True)

        t0 = time.time()

        localip = []
        dest_ip = []
        ii = -1
        for i in range(nFile):
            print(i, files[i])
            ii += 1

            fbin = files[i]

            fbase = os.path.basename(fbin)   # use 1st dir as reference
            tmp = fbase.split('.')
            ftpart = tmp[1]

            if (hdver==1):
                if (len(ftpart)==10):
                    ftstr = '23'+ftpart # hard-coded to 2023!!
                elif (len(ftpart)==14):
                    ftstr = ftpart[2:]  # strip leading 20
                ftime = datetime.strptime(ftstr, '%y%m%d%H%M%S')
            elif (hdver==2):
                epoch = filesEpoch(fbin, hdver=2)
                ftime = Time(epoch[0], format='unix').to_datetime()
                ftstr = ftime.strftime('%y%m%d%H%M%S')

            if (ftime0 is None):
                ftime0 = ftime
                unix0 = Time(ftime0, format='datetime').to_value('unix')    # local time
                #unix0 -= 3600.*8.                                           # convert to UTC
                attrs['unix_utc_open'] = unix0

            dt = (ftime - ftime0).total_seconds()
            print('(%d/%d)'%(ii+1,nFile), fbin, 'dt=%dsec'%dt)
            tsec.append(dt)

            if (autoblock):
                fsize = os.path.getsize(fbin)
                nBlock = np.rint((fsize-meta)/byteBlock).astype(int)
                print('auto block, nB:', nBlock)
                autoblock=False

            fh = open(fbin, 'rb')
            if (hdver == 2):
                fh.seek(meta)
                hbuf = fh.read(hdlen)
                tmp = decHeader2(hbuf, ip=True)
                localip.append(tmp[5])
                dest_ip.append(tmp[6])

            BM = loadFullbitmap(fh, nBlock, blocklen=blocklen, meta=meta)
            bitmap = BM[p0:p0+nPack]
            if (no_bitmap):
                bitmap = np.ones(nPack, dtype=bool)
            # spec0.shape = (nFrame, nAnt, nChan)
            tick, spec0 = loadSpec(fh, p0, nPack, bitmap=bitmap, bitwidth=bitwidth, hdver=hdver, order_off=order_off, verbose=1, meta=meta)
            #tick, spec0 = loadSpec(fh, p0, nPack, bitmap=bitmap, bitwidth=bitwidth, verbose=1)
            #tick, spec0 = loadSpec(fh, p0, nPack, nBlock=nBlock, bitwidth=bitwidth, verbose=1)
            fh.close()

            # trasposed shape = (nAnt, nFrame, nChan)
            spec[i] = spec0.transpose((1,0,2))
            del tick, spec0
            gc.collect()
            t1 = time.time()
            print('... data', i, 'loaded. elapsed:', t1-t0)

        spec = spec.reshape((-1,nFrame,nChan))
        ## new shape (nFile*nAnt, nFrame, nChan), only 3 axes
        tsec = np.array(tsec).reshape((nFile, -1)).mean(axis=0)
        
        if (len(localip)>0):
            attrs['localip'] = localip
        if (len(dest_ip)>0):
            attrs['dest_ip'] = dest_ip

        Cov2, norm2 = makeCov2(spec, scale=True, coeff=False, bandpass=True, ant_flag=ant_flag, nPool=nPool)
        #Cov2, norm2 = makeCov(spec, scale=True, coeff=False, bandpass=False, ant_flag=ant_flag)
        W2, V2 = Cov2Eig(Cov2)
        savW2.append(W2)
        savV2.append(V2)
        savN2.append(norm2)
        savN2mask.append(norm2.mask)
        Cov3, norm3 = makeCov2(spec, scale=False, coeff=True, ant_flag=ant_flag, nPool=nPool)
        W3, V3 = Cov2Eig(Cov3)
        savW3.append(W3)
        savV3.append(V3)
        savN3.append(norm3)
        savN3mask.append(norm3.mask)

        # all baselines of the (nFile*nAnt)-input covariance, order (ai<aj)
        bi, bj = np.triu_indices(Cov3.shape[0], 1)
        coeff1 = np.ma.array(Cov3[bi,bj])

        #Vlast[ii] = V[:,:,nAnt-1]
        t2 = time.time()
        print('... eigenmode got. elapsed:', t2-t0)

        print('files loaded')
        savW2 = np.array(savW2).mean(axis=0)
        savV2 = np.array(savV2).mean(axis=0)
        savN2 = np.ma.array(savN2, mask=savN2mask).mean(axis=0)
        savW3 = np.array(savW3).mean(axis=0)
        savV3 = np.array(savV3).mean(axis=0)
        savN3 = np.ma.array(savN3, mask=savN3mask).mean(axis=0)
        tsec  = np.array(tsec)



        adoneh5(fout, savN2, 'N2_scale')    # shape (nAnt, nChan)
        adoneh5(fout, savW2, 'W2_scale')    # shape (nChan, nMode)
        adoneh5(fout, savV2, 'V2_scale')    # shape (nChan, nAnt, nMode)
        adoneh5(fout, savN3, 'N3_coeff')    # shape (nAnt, nChan)
        adoneh5(fout, savW3, 'W3_coeff')
        adoneh5(fout, savV3, 'V3_coeff')

        adoneh5(fout, tsec, 'winSec')
        adoneh5(fout, freq, 'freq')
        adoneh5(fout, coeff1, 'coeff')
        putAttrs(fout, attrs)


    if (do_model):
        ## calculate geometric delay
        uttime = tsec + attrs['unix_utc_open']
        dtime = Time(uttime, format='unix').to_datetime()
        b, obs = obsBody(body, time=dtime[0], site=site, retOBS=True, DB=DB)

        az = []
        el = []
        for ti in dtime:
            obs.date = ti
            b.compute(obs)
            az.append(b.az)
            el.append(b.alt)
        az = np.array(az)
        el = np.array(el)
        phi    = np.pi/2. - az
        theta  = np.pi/2. - el
        unitVec  = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)], ndmin=2).T
        unitVec *= -1

        # BVec.shape = (nFPGA*nAnt, 3)
        # unitVec.shape = (nTime, 3)
        tauGeo = np.tensordot(BVec, unitVec, axes=(1,1))  # delay in meters, shape (nFPGA*nAnt, nTime)
        tauGeo /= 2.998e8   # delay in sec.

        adoneh5(fout, tauGeo, 'tauGeo')
        attrs2 = {'body':body, 'site':site}
        attrs2['array'] = arr_config
        attrs2['theta_rot'] = theta_rot
        putAttrs(fout, attrs2, dest='tauGeo')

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
        adoneh5(fout, att0, 'atten')
        adoneh5(fout, EWoff, 'EWoff')
        adoneh5(fout, NSoff, 'NSoff')

        if not combine:
            ## calculate SEFD
            flux = f410 + (freq-410)*(f610-f410)/200.
            flux *= att0[0]

            SEFD1 = flux.reshape((1,nChan))/np.ma.abs(coeff1) * (1.-np.ma.abs(coeff1))
            lam = 2.998e8/(freq*1e6)  # meter
            mSEFD1 = SEFD1 / (freq/400.)**2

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

            Binv = pinv(B)
            D = np.log10(mSEFD1)
            M = np.dot(Binv, D)
            BM = np.dot(B, M)
            R = BM - D
            amSEFD1 = 10**(M)
            adoneh5(fout, amSEFD1, 'SEFD400')
            med_SEFD = np.median(amSEFD1, axis=0, keepdims=True)
            del_SEFD = amSEFD1/med_SEFD
            wt_SEFD = 1./np.median(del_SEFD[:,chlim[0]:chlim[1]], axis=1)
            print('wt_SEFD:', wt_SEFD)
            med_aSEFD = np.median(amSEFD1[:,chlim[0]:chlim[1]], axis=1)
            adoneh5(fout, wt_SEFD, 'wt_SEFD')

            fig, s2d = plt.subplots(4,4,figsize=(12,8), sharex=True, sharey=True)
            sub = s2d.flatten()
            for ai in range(nAnt):
                ax = sub[ai]
                ax.plot(freq, amSEFD1[ai]/1e6)
                ax.set_yscale('log')
                ax.set_ylim(0.02, 5.00)
                ax.grid(True, which='both')
                ax.text(0.02, 0.02, 'Ant%02d: %.3fMJy'%(ai+1, med_aSEFD[ai]/1e6), color='r', transform=ax.transAxes)
                ax.axhline(med_aSEFD[ai]/1e6, color='r', ls=':')

            for i in range(4):
                s2d[i,0].set_ylabel('mSEFD (MJy)')
                s2d[3,i].set_xlabel('Frequency (MHz)')

            fig.tight_layout()
            fig.subplots_adjust(wspace=0, hspace=0)
            fig.savefig('%s/ant_SEFD.png'%cdir)
            plt.close(fig)




    (nChan3, nAnt3, nMode3) = savV3.shape
    if combine:
        if nAnt3 % nAnt:
            sys.exit('combined antenna count %d is not divisible by nAnt=%d'%(nAnt3,nAnt))
        nRow3 = nAnt3//nAnt
        if nRow3 != len(combine_rows):
            sys.exit('combined antenna rows (%d) do not match packet-header rows (%d)'%(nRow3,len(combine_rows)))
        eigenvector_norm = np.sqrt(nRow3*nAnt)
        nBl3 = nAnt*(nAnt-1)//2
        outbase = os.path.basename(fout)

        freq2 = freq*1e6
        c_arr = phiCorr(tauGeo, freq2).conjugate()
        LV3 = savV3[:,:,-1].copy()
        if (len(noise_files) > 0):
            LV3, lam_noise = applyNoise(LV3, savV3, savW3, savN3, nAnt3, attrs.get('localip'), ant_flag)
            adoneh5(fout, LV3, 'lead_noise')
            adoneh5(fout, lam_noise, 'lam_noise')
            putAttrs(fout, {'noise_files':noise_files, 'noise_method':noise_method,
                'noise_load':noise_load}, dest='lead_noise')
        ref = np.ma.exp(1.j*np.ma.angle(LV3[:,aref_index]))
        LV3 /= ref.reshape((-1,1))
        LV3C = LV3*c_arr.T.reshape((nChan3,nAnt3))
        refC = np.ma.exp(1.j*np.ma.angle(LV3C[:,aref_index]))
        LV3C /= refC.reshape((-1,1))
        # replace the phase in RFI dominated channels; keep the leading-mode solution
        LV3C_lead = LV3C.copy()
        LV3C, rfi_chan, rfi_match, rfi_tau = rfi_phase_fix(LV3C, freq, aref_index, method=rfi_fix,
                thr=rfi_thr, win=rfi_win, pad=pad)
        print('RFI phase fix (%s): %d channels'%(rfi_fix, rfi_chan.sum()))
        adoneh5(fout, LV3C_lead, 'antCal_lead')

        NLV3C = savN3.T*LV3C
        NLV3C.fill_value = 0j
        NLV3C2 = 1./savN3.T*LV3C
        NLV3C2.fill_value = 0j
        adoneh5(fout, LV3C, 'antCal')

        antenna_median_amp = np.ma.median(np.ma.abs(LV3C), axis=0)
        amplitude_map = np.ma.masked_all((16,16), dtype=float)
        for file_index, physical_row in enumerate(combine_rows):
            ant_slice = slice(file_index*nAnt,(file_index+1)*nAnt)
            amplitude_map[physical_row,:] = antenna_median_amp[ant_slice]

        amp_fig, amp_ax = plt.subplots(figsize=(10,8))
        amp_image = amp_ax.imshow(amplitude_map, origin='lower', aspect='equal',
                interpolation='nearest', cmap='coolwarm_r')
        amp_ax.set_xticks(np.arange(16), labels=np.arange(16))
        amp_ax.set_yticks(np.arange(16), labels=['row%02d'%row for row in range(16)])
        amp_ax.set_xlabel('antenna ID within row')
        amp_ax.set_ylabel('physical row')
        amp_ax.set_title('%s: leading eigenvector median amplitude'%combine_timestamp)
        amp_fig.colorbar(amp_image, ax=amp_ax, label='median |eigenvector|')
        amp_fig.tight_layout()
        amp_fig.savefig(os.path.join(cdir,outbase+'.amp_median.png'))
        plt.close(amp_fig)

        amplitude_power = amplitude_map**2
        relative_map = amplitude_power/np.ma.median(amplitude_power)
        cap = 4.
        weight_vmin = 1./cap
        weight_vmax = cap
        weight_norm = plt.matplotlib.colors.LogNorm(vmin=weight_vmin,vmax=weight_vmax,clip=True)
        weight_fig, weight_ax = plt.subplots(figsize=(10,8))
        weight_image = weight_ax.imshow(relative_map, origin='lower', aspect='equal',
                interpolation='nearest', cmap='coolwarm_r', norm=weight_norm)
        weight_ax.set_xticks(np.arange(16), labels=np.arange(16))
        weight_ax.set_yticks(np.arange(16), labels=['row%02d'%row for row in range(16)])
        weight_ax.set_xlabel('antenna ID within row')
        weight_ax.set_ylabel('physical row')
        weight_ax.set_title('%s: relative SEFD for each antenna'%combine_timestamp)
        colorbar = weight_fig.colorbar(weight_image, ax=weight_ax, ticks=[1./cap,1.,cap])
        colorbar.set_label('relative SEFD (squared eigenvector; log scale)')
        colorbar.ax.set_yticklabels(['1/4','1.0','4'])
        weight_fig.tight_layout()
        weight_fig.savefig(os.path.join(cdir,outbase+'.amp_relative.png'))
        plt.close(weight_fig)

        VrefTau = LV3C.copy()
        FTVref = np.fft.fftshift(np.fft.fft(VrefTau, n=int(nChan*pad), axis=0), axes=0)
        peak_lag = np.abs(FTVref).argmax(axis=0)-int(pad*nChan/2)
        peak_ns = peak_lag*1e9/400e6/pad
        VrefC = VrefTau*np.exp(-2j*np.pi*peak_ns.reshape((1,-1))*freq.reshape((-1,1))*1e-3)

        flux = f410+(freq-410)*(f610-f410)/200.
        flux *= att0[0]
        all_coeff = np.ma.masked_all((nRow3*nBl3,nChan3),dtype=complex)
        all_SEFD = np.ma.masked_all((nAnt3,nChan3))
        flagged = set(ant_flag)
        for row in range(nRow3):
            first = row*nAnt
            last = first+nAnt
            row_vec = savV3[:,first:last,:]
            row_cov = np.einsum('cik,ck,cjk->cij',row_vec,savW3,row_vec.conjugate(),optimize=True)
            row_coeff = np.ma.masked_all((nBl3,nChan3),dtype=complex)
            B = np.zeros((nBl3,nAnt))
            bidx = -1
            for ai in range(nAnt-1):
                for aj in range(ai+1,nAnt):
                    bidx += 1
                    row_coeff[bidx] = row_cov[:,ai,aj]
                    if first+ai not in flagged and first+aj not in flagged:
                        B[bidx,ai] = 0.5
                        B[bidx,aj] = 0.5
            all_coeff[row*nBl3:(row+1)*nBl3] = row_coeff

            coeff_abs = np.ma.abs(row_coeff)
            sefd_bl = flux.reshape((1,nChan3))/coeff_abs*(1.-coeff_abs)
            sefd_bl /= (freq/400.)**2
            sefd_bl = np.ma.masked_where((coeff_abs<=0.)|(coeff_abs>=1.),sefd_bl)
            M = np.dot(pinv(B),np.ma.log10(sefd_bl).filled(0.))
            row_mask = np.array([first+ai in flagged for ai in range(nAnt)]).reshape((-1,1))
            all_SEFD[first:last] = np.ma.array(10.**M,mask=np.broadcast_to(row_mask,(nAnt,nChan3)))

        del_SEFD = np.ma.masked_all(all_SEFD.shape)
        wt_SEFD = np.ma.masked_all(nAnt3)
        for row in range(nRow3):
            first = row*nAnt
            last = first+nAnt
            row_slice = slice(first,last)
            med_SEFD = np.ma.median(all_SEFD[row_slice],axis=0,keepdims=True)
            del_SEFD[row_slice] = all_SEFD[row_slice]/med_SEFD
            wt_SEFD[row_slice] = 1./np.ma.median(del_SEFD[row_slice,chlim[0]:chlim[1]],axis=1)
        # save all nAnt3*(nAnt3-1)/2 baselines (incl. cross-row), order (ai<aj); all_coeff (within-row only) is for the row SEFD
        full_cov = np.einsum('cik,ck,cjk->cij',savV3,savW3,savV3.conjugate(),optimize=True)
        bi, bj = np.triu_indices(nAnt3, 1)
        adoneh5(fout,np.ma.array(full_cov[:,bi,bj].T),'coeff')
        adoneh5(fout,all_SEFD,'SEFD400')
        adoneh5(fout,wt_SEFD,'wt_SEFD')

        med_ampld = np.ma.median(savN3,axis=0)
        rel_ampld = savN3/med_ampld.reshape((1,-1))
        med_rel_ampld = np.ma.median(rel_ampld[:,chlim[0]:chlim[1]],axis=1)
        for row in range(nRow3):
            first = row*nAnt
            last = first+nAnt
            physical_first = combine_rows[row]*nAnt
            ant_slice = slice(first,last)
            rowdir = os.path.join(cdir,'row%02d'%combine_rows[row])
            os.makedirs(rowdir,exist_ok=True)
            row_coeff = all_coeff[row*nBl3:(row+1)*nBl3]
            row_SEFD = all_SEFD[ant_slice]
            row_wt = wt_SEFD[ant_slice]
            row_med_SEFD = np.ma.median(row_SEFD[:,chlim[0]:chlim[1]],axis=1)

            fig, sub = plt.subplots(3,1,figsize=(15,15),sharex=True)
            for ai in range(first,last):
                if ai not in flagged:
                    physical_ai = physical_first+(ai-first)
                    sub[0].plot(freq,savN3[ai],label='Ant%d'%physical_ai)
                    sub[2].plot(freq,np.ma.angle(LV3C[:,ai]),label='Ant%d'%physical_ai)
            sub[0].set_yscale('log')
            sub[0].set_ylabel('Voltage normalization')
            sub[0].legend(ncols=4)
            for mode in range(nMode3):
                if mode >= nFlag:
                    sub[1].plot(freq,sigma_clip(10.*np.log10(savW3[:,mode]),sigma=10))
            sub[1].set_ylabel('Power (dB)')
            sub[2].set_ylabel('Phase (rad)')
            sub[2].set_xlabel('Frequency (MHz)')
            sub[2].set_xlim(flim[0],flim[1])
            fig.tight_layout(rect=[0,0.03,1,0.95])
            fig.suptitle('%s, row%02d'%(combine_timestamp,combine_rows[row]))
            fig.savefig(os.path.join(rowdir,outbase+'.png'))
            plt.close(fig)

            fig_phase, sub_phase = plt.subplots(4,4,figsize=(16,8),sharex=True,sharey=True)
            fig_ampld, sub_ampld = plt.subplots(4,4,figsize=(16,8),sharex=True,sharey=True)
            fig_weight, sub_weight = plt.subplots(4,4,figsize=(16,8),sharex=True,sharey=True)
            for local_ant in range(nAnt):
                ai = first+local_ant
                physical_ai = physical_first+local_ant
                ax = sub_phase.flat[local_ant]
                ax2 = sub_ampld.flat[local_ant]
                ax3 = sub_weight.flat[local_ant]
                if ai not in flagged:
                    ax.plot(freq,np.ma.angle(LV3[:,ai]),label='obs')
                    ax.plot(freq,np.ma.angle(LV3C_lead[:,ai]),color='k',lw=0.5,alpha=0.4,label='inst.(lead)')
                    ax.plot(freq,np.ma.angle(LV3C[:,ai]),label='inst.')
                    ax.plot(freq,np.ma.angle(VrefC[:,ai]),color='gray',label='resid.')
                    ax.text(0.55,0.85,'tau:%.2fns'%peak_ns[ai],transform=ax.transAxes,color='C1')
                    ax.set_ylim(-3.5,4.5)
                    ax2.plot(freq,10*np.ma.log10(np.ma.abs(LV3C[:,ai]*savN3[ai])))
                    ax3.plot(freq,1./rel_ampld[ai],color='b',alpha=0.3)
                    ax3.axhline(1./med_rel_ampld[ai],color='b',ls='--',label='rel_norm')
                    ax3.plot(freq,np.abs(LV3C[:,ai])*eigenvector_norm,color='g',label='abs(V)*sqrt(nRow*nAnt)')
                    ax3.plot(freq,1./del_SEFD[ai],color='r',alpha=0.3)
                    ax3.axhline(row_wt[local_ant],color='r',ls='--',label='wt_SEFD')
                    ax3.set_ylim(0,2)
                if ai == aref_index:
                    ax.legend()
                for panel in (ax,ax2,ax3):
                    panel.text(0.05,0.85,'Ant%03d'%physical_ai,transform=panel.transAxes)
                if local_ant%4 == 0:
                    ax.set_ylabel('Phase (rad)')
                    ax2.set_ylabel('Power (dB)')
                    ax3.set_ylabel('Scaling')
                if local_ant>=12:
                    ax.set_xlabel('Frequency (MHz)')
                    ax2.set_xlabel('Frequency (MHz)')
                    ax3.set_xlabel('Frequency (MHz)')
            for figx,suffix,title in ((fig_phase,'phases','phases'),(fig_ampld,'ampld','amplitude'),(fig_weight,'weight','scaling')):
                figx.tight_layout(rect=[0,0.03,1,0.95])
                figx.subplots_adjust(wspace=0,hspace=0)
                figx.suptitle('%s, row%02d, %s'%(combine_timestamp,combine_rows[row],title))
                figx.savefig(os.path.join(rowdir,'%s.%s.png'%(outbase,suffix)))
                plt.close(figx)

            fig, s2d = plt.subplots(4,4,figsize=(12,8),sharex=True,sharey=True)
            for local_ant in range(nAnt):
                ai = first+local_ant
                physical_ai = physical_first+local_ant
                ax = s2d.flat[local_ant]
                if ai not in flagged:
                    ax.plot(freq,row_SEFD[local_ant]/1e6)
                    ax.set_yscale('log')
                    ax.set_ylim(0.02,5.00)
                    ax.grid(True,which='both')
                    ax.axhline(row_med_SEFD[local_ant]/1e6,color='r',ls=':')
                ax.text(0.02,0.02,'Ant%03d: %.3fMJy'%(physical_ai,row_med_SEFD[local_ant]/1e6),color='r',transform=ax.transAxes)
                if local_ant%4 == 0:
                    ax.set_ylabel('mSEFD (MJy)')
                if local_ant>=12:
                    ax.set_xlabel('Frequency (MHz)')
            fig.tight_layout(rect=[0,0.03,1,0.95])
            fig.subplots_adjust(wspace=0,hspace=0)
            fig.suptitle('%s, row%02d, SEFD'%(combine_timestamp,combine_rows[row]))
            fig.savefig(os.path.join(rowdir,outbase+'.ant_SEFD.png'))
            plt.close(fig)

            np.save(os.path.join(rowdir,outbase+'.antCal.npy'),NLV3C[:,ant_slice].filled())
            np.save(os.path.join(rowdir,outbase+'.antCal2.npy'),NLV3C2[:,ant_slice].filled())
            np.savez(os.path.join(rowdir,outbase+'.antCals.npz'),
                    attrs=attrs,
                    reference_antenna=aref,
                    antenna_indices=np.arange(physical_first,physical_first+nAnt),
                    atten=att0,
                    EWoff_deg=EWoff/np.pi*180.,
                    NSoff_deg=NSoff/np.pi*180.,
                    tauGeo_sec=tauGeo[ant_slice],
                    tauGeo_attrs=attrs2,
                    tauI_ns=peak_ns[ant_slice],
                    phiCorr=c_arr[ant_slice],
                    freq_MHz=freq,
                    winSec=tsec,
                    auto=savN3[ant_slice].T,
                    eigenvector=LV3C[:,ant_slice],
                    eigenvector_lead=LV3C_lead[:,ant_slice],
                    rfi_fix=rfi_fix,
                    rfi_chan=rfi_chan,
                    rfi_match=rfi_match,
                    antCal2=NLV3C2[:,ant_slice].filled(),
                    coeff=row_coeff,
                    wt_SEFD=row_wt,
                    SEFD400=row_SEFD)
            if (noise_R is not None):
                writeRfiModes(os.path.join(rowdir,outbase+'.rfiModes.npz'), ant_slice)
        t3 = time.time()
        print('... all done. elapsed:',t3-t00)
        continue

    nCol = nAnt3//nAnt


    # rainbow color map
    antenna_colors = plot_util.get_beam_colors(nAnt3)


    ## plot normalization and eigenvalues
    fig, sub = plt.subplots(3,1,figsize=(15,15),sharex=True)

    # normalization
    ax = sub[0]
    if (not savN3 is None):
        norm = savN3
    elif (not savN2 is None):
        norm = savN2
    for ai in range(nAnt3):
        if (not ai in ant_flag):
            ax.plot(freq, norm[ai], label='Ant%d'%ai, color=antenna_colors[ai])
    ax.set_yscale('log')
    ax.set_ylabel('Voltage normalization')
    #ax.legend(ncols=nCol)
    if (nAnt3<=64):
        ax.legend(ncols=nCol)

    # eigenvalues
    ax = sub[1]
    for ai in range(nMode3):  # nMode = nAnt
        if (ai < nFlag):    # skip first n (weakest) modes correspondsng to the flagged antennas
            continue
        y = savW3[:,ai]
        y2 = sigma_clip(10.*np.log10(y), sigma=10)
        #ax.plot(freq, 10.*np.log10(y), label='Mode%d'%ai)
        ax.plot(freq, y2, label='Mode%d'%ai, color=antenna_colors[ai])
    ax.set_ylabel('Power (dB)')
    ax.set_ylim(-15, 25)
    if (nAnt3<=64):
        ax.legend(ncols=nCol)

    # eigenvector of leading mode, phase
    ax = sub[2]
    for ai in range(nAnt3):
        if (ai in ant_flag):
            continue
        y = savV3[:,ai,-1]
        ax.plot(freq, np.ma.angle(y), label='Ant%02d'%ai, color=antenna_colors[ai])
    ax.set_ylabel('Phase (rad)')
    #ax.legend(ncols=nCol)
    if (nAnt3<=64):
        ax.legend(ncols=nCol)
    ax.set_xlabel('Frequency (MHz)')
    ax.set_xlim(flim[0], flim[1])
    if (nAnt3<=64):
        ax.set_xlim(flim[0], flim[1]*1.1)

    fig.tight_layout(rect=[0,0.03,1,0.95])
    fig.suptitle(fout)
    #fig.savefig('%s.png'%fout)

    plot_util.set_style(fig)

    fig.savefig('%s/%s.png'%(cdir, fout))
    plt.close(fig)



    ## plot phase of individual antennas
    if (nAnt3==64):
        nx = 8
        ny = 8
        ww = 16
        hh = 16
    elif (nAnt3==16):
        nx = 8
        ny = 2
        ww = 16
        hh = 4
    else:
        nx = 16
        ny = nAnt3//nx
        ww = 16
        hh = 1.0*ny

    fig, sub = plt.subplots(ny,nx,figsize=(ww,hh),sharex=True,sharey=True)
    png = '%s/%s.phases.png'%(cdir, fout)
    fig2, sub2 = plt.subplots(ny,nx,figsize=(ww,hh),sharex=True,sharey=True)
    png2 = '%s/%s.ampld.png'%(cdir, fout)
    fig3, sub3 = plt.subplots(ny,nx,figsize=(ww,hh),sharex=True,sharey=True)
    png3 = '%s/%s.weight.png'%(cdir, fout)

    freq2 = freq * 1e6  # to Hz
    c_arr = phiCorr(tauGeo, freq2).conjugate()

    print('savN3.shape:', savN3.shape)
    print('savV3.shape:', savV3.shape)


    LV3  = savV3[:,:,-1]                            # uncorrected eigenvector
    if (len(noise_files) > 0):
        LV3, lam_noise = applyNoise(LV3, savV3, savW3, savN3, nAnt3, attrs.get('localip'), ant_flag)
        adoneh5(fout, LV3, 'lead_noise')
        adoneh5(fout, lam_noise, 'lam_noise')
        putAttrs(fout, {'noise_files':noise_files, 'noise_method':noise_method,
            'noise_load':noise_load}, dest='lead_noise')
    ## LV3.shape = (nChan, nAnt)
    ## uncorrected eigenvector, not used
    ref  = np.ma.exp(1.j*np.ma.angle(LV3[:,aref_index]))   # uncorrected phase of antenna aref
    LV3  /= ref.reshape((-1,1))                     # uncorrected eigenvector referenced to aref

    ## tauGeo corrected eigenvector
    LV3C = LV3 * c_arr.T.reshape((nChan, nAnt3))    # eigenvector with tauGeo corrected
    refC  = np.ma.exp(1.j*np.ma.angle(LV3C[:,aref_index])) # corrected phase of antenna aref
    LV3C  /= refC.reshape((-1,1))                   # corrected eigenvector referenced to aref
    # replace the phase in RFI dominated channels; keep the leading-mode solution
    LV3C_lead = LV3C.copy()
    LV3C, rfi_chan, rfi_match, rfi_tau = rfi_phase_fix(LV3C, freq, aref_index, method=rfi_fix,
            thr=rfi_thr, win=rfi_win, pad=pad)
    print('RFI phase fix (%s): %d channels'%(rfi_fix, rfi_chan.sum()))
    adoneh5(fout, LV3C_lead, 'antCal_lead')

    ## version 1, with incorrect weighting
    NLV3C = savN3.T * LV3C  # shape (nChan, nAnt)
    NLV3C.fill_value = 0j
    adoneh5(fout, LV3C, 'antCal')
    fnpy = '%s/%s.antCal.npy'%(cdir, fout)
    #np.save(fnpy, LV3C)    # LV3C is phase-only
    np.save(fnpy, NLV3C.filled())    # NLV3C includes bandpass EQ

    ## version 2
    NLV3C2 = 1./savN3.T * LV3C  # shape (nChan, nAnt)
    NLV3C2.fill_value = 0j
    fnpy = '%s/%s.antCal2.npy'%(cdir, fout)
    np.save(fnpy, NLV3C2.filled())    # NLV3C includes bandpass EQ


    ## delay fitting
    VrefTau = LV3C.copy()
    FTVref = np.fft.fft(VrefTau, n=int(nChan*pad), axis=0)
    FTVref = np.fft.fftshift(FTVref, axes=0)
    peak_lag = np.abs(FTVref).argmax(axis=0) - int(pad*nChan/2)
    #print(peak_lag)
    peak_ns = peak_lag * 1e9/400e6 / pad # convert to ns
    #print(peak_ns)
    # coarse delay correction
    VrefC = VrefTau*np.exp(-2j*np.pi*peak_ns.reshape((1,-1))*freq.reshape((-1,1))*1e-3)




    ## relative weighting between antennas
    # median of antennas
    med_ampld = np.ma.median(savN3, axis=0)
    rel_ampld = savN3 / med_ampld.reshape(1,-1)
    med_rel_ampld = np.ma.median(rel_ampld[:,chlim[0]:chlim[1]], axis=1) # one number per antenna


    ai = -1
    for ii in range(ny):
        for jj in range(nx):
            ai += 1
            ax  = sub[ii,jj]
            ax2 = sub2[ii,jj]
            ax3 = sub3[ii,jj]
            if (not ai in ant_flag):
                ax.plot(freq, np.ma.angle(LV3[:,ai]), label='obs')
                ax.plot(freq, np.ma.angle(LV3C_lead[:,ai]), color='k', lw=0.5, alpha=0.4, label='inst.(lead)')
                ax.plot(freq, np.ma.angle(LV3C[:,ai]), label='inst.')
                ax.plot(freq, np.ma.angle(VrefC[:,ai]), color='gray', label='resid.')
                ax.text(0.55, 0.85, 'tau:%.2fns'%peak_ns[ai], transform=ax.transAxes, color='C1')
                ax.set_ylim(-3.5, 4.5)
                ax2.plot(freq, 10*np.ma.log10(np.ma.abs(LV3C[:,ai]*savN3[ai])))
                ax3.plot(freq, 1/rel_ampld[ai], color='b', alpha=0.3)
                ax3.axhline(1/med_rel_ampld[ai], color='b', ls='--', label='rel_norm')
                ax3.plot(freq, np.abs(LV3C[:,ai])/0.25, color='g', label='abs(V)/0.25')
                ax3.plot(freq, 1/del_SEFD[ai], color='r', alpha=0.3)
                ax3.axhline(wt_SEFD[ai], color='r', ls='--', label='wt_SEFD')
                ax3.set_ylim(0,2)
            if (ai == aref_index):
                ax.legend()

            #ax.legend()
            ax.text(0.05, 0.85, 'Ant%02d'%ai, transform=ax.transAxes)
            ax2.text(0.05, 0.85, 'Ant%02d'%ai, transform=ax2.transAxes)
            ax3.text(0.05, 0.85, 'Ant%02d'%ai, transform=ax3.transAxes)
            if (ai==0):
                ax3.legend()

            if (jj==0):
                ax.set_ylabel('Phase (rad)')
                ax2.set_ylabel('Power (dB)')
                ax3.set_ylabel('scaling')
            if (ii==ny-1):
                ax.set_xlabel('Frequency (MHz)')
                ax2.set_xlabel('Frequency (MHz)')
                ax3.set_xlabel('Frequency (MHz)')

    fig.tight_layout(rect=[0,0.03,1,0.95])
    fig.subplots_adjust(wspace=0, hspace=0)
    fig.suptitle('%s, phases'%tag)
    fig.savefig(png)
    plt.close(fig)
    fig2.tight_layout(rect=[0,0.03,1,0.95])
    fig2.subplots_adjust(wspace=0, hspace=0)
    fig2.suptitle('%s, ampld'%tag)
    fig2.savefig(png2)
    plt.close(fig2)
    fig3.tight_layout(rect=[0,0.03,1,0.95])
    fig3.subplots_adjust(wspace=0, hspace=0)
    fig3.suptitle('%s, scaling'%tag)
    fig3.savefig(png3)
    plt.close(fig3)


    ## npz with more info
    if (noise_R is not None and nAnt3 == nAnt):
        writeRfiModes('%s/%s.rfiModes.npz'%(cdir, fout), slice(0, nAnt))
    fnpz = '%s/%s.antCals.npz'%(cdir, fout)
    np.savez(fnpz,
            attrs=attrs,
            atten=att0,
            EWoff_deg=EWoff,
            NSoff_deg=NSoff,
            tauGeo_sec=tauGeo,
            tauGeo_attrs=attrs2,
            tauI_ns=peak_ns,
            phiCorr=c_arr,
            freq_MHz=freq,
            winSec=tsec,
            auto=savN3.T,       # (nChan, nAnt)
            eigenvector=LV3C,   # (nChan, nAnt), tauGeo corrected, mainly instrument tau left; RFI channels replaced
            eigenvector_lead=LV3C_lead, # leading-mode solution before the RFI-channel replacement
            rfi_fix=rfi_fix,
            rfi_chan=rfi_chan,  # (nChan,) True where the phase was replaced
            rfi_match=rfi_match,    # (nChan,) coherence of the leading mode with the delay model
            antCal2=NLV3C2.filled(),
            wt_SEFD=wt_SEFD,    # relative weight factor based on SEFD ratio between antennas
            SEFD400=amSEFD1     # antenna SEFD scaled to 400MHz
            )



    t3 = time.time()
    print('... all done. elapsed:', t3-t00)
