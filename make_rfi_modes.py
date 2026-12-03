#!/usr/bin/env python
'''
make per-FPGA RFI-mode files for zcu216_writeBFM_log.py -t pos_rfi -b3 <RFI_ID>

For each row (16 inputs = one FPGA) and channel, the row covariance is decomposed and the
strongest modes are kept where they stand well above the row's noise floor (strong RFI, e.g. TV).
save_eigenmode.py --noise writes the same files (rowNN/*.rfiModes.npz) from the noise covariance.

input file types (eigen.h5 from save_eigenmode*.py):
  16-bit 1stcal (has V2_scale):  vectors in raw F-engine voltage space  -> space='raw'
                                 (the writer maps them with the 1st cal TauCorr and BEQ)
  IDT recal (V3_coeff only):     vectors in the equalized, phase-corrected BF input space -> space='eq'
                                 (valid only if the IDT data were taken with the same -b/-b2/--adjust
                                  calibration that the pos_rfi BFM will use)

syntax:
    make_rfi_modes.py <eigen.h5> <out_dir> [options]
options:
    --site SSS      site for the FPGA names (FUS)
    --thr T         keep channels whose leading whitened eigenvalue exceeds T (default 20)
    --bands 'lo-hi lo-hi'   restrict to these bands in MHz (default: whole band)
    --nmode N       number of modes stored per channel (default 3)
    --rows 'r r'    physical rows to process (default: all in the file)
'''
import sys, os
import numpy as np, h5py

nAnt = 16


def rowModes(C, n, nmode=3):
    '''
    strongest modes of one row
    input:
        C: row covariance in normalized-voltage space (nChan, 16, 16)
        n: voltage norm used for that normalization (nChan, 16); 0 for dead inputs
    output:
        vec (nChan, 16, nmode): unit-norm mode vectors in voltage units
        lam (nChan, nmode):     eigenvalues relative to the median of the weaker half
        alive (16,):            inputs used
    '''
    nChan = C.shape[0]
    alive = (n > 0).any(axis=0) & (np.abs(np.einsum('cii->ci', C)).sum(0) > 0)
    w, v = np.linalg.eigh(C[:, alive][:, :, alive])
    w = w[:, ::-1]; v = v[:, :, ::-1]
    floor = np.median(w[:, alive.sum()//2:], axis=1)
    lam = w[:, :nmode]/np.maximum(floor, 1e-30)[:, None]
    vec = np.zeros((nChan, C.shape[1], nmode), complex)
    vec[:, alive, :] = v[:, :, :nmode] * n[:, alive][:, :, None]
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-30)
    return vec, lam, alive


def rawRowModes(R, nmode=3):
    '''same as rowModes for a covariance in raw voltage units (nChan, 16, 16)'''
    n = np.sqrt(np.maximum(np.real(np.einsum('cii->ci', R)), 0.))
    nn = np.where(n > 0, n, 1.)
    return rowModes(R/(nn[:, :, None]*nn[:, None, :]), n, nmode)


def rfiChannels(lam, freq, thr=20., bands=None):
    sel = np.ones(len(freq), bool)
    if bands is not None:
        sel[:] = False
        for lo, hi in bands:
            sel |= (freq >= lo) & (freq < hi)
    return sel & (lam[:, 0] > thr)


def saveModes(fout, vec, lam, rfi_chan, freq, space, source, thr, alive):
    np.savez(fout, vec=vec, lam=lam, rfi_chan=rfi_chan, freq_MHz=freq, space=space,
             source=source, thr=thr, alive=alive)


def rowFileName(odir, site, row, base):
    from fpga_alias import site_ips, fpga_alias, fpga_id
    name = fpga_alias[site_ips[site][row]]
    return os.path.join(odir, '%s.fpga%s.%s.rfiModes.npz'%(name, fpga_id[name], base))


if __name__ == '__main__':
    sys.path.insert(0, '/data/kylin/bin')
    inp = sys.argv[1:]
    if len(inp) < 2:
        sys.exit(__doc__)
    fin = inp.pop(0); odir = inp.pop(0)
    site = 'FUS'; thr = 20.; bands = None; nmode = 3; rsel = None
    while inp:
        k = inp.pop(0)
        if k == '--site': site = inp.pop(0).upper()
        elif k == '--thr': thr = float(inp.pop(0))
        elif k == '--bands': bands = [[float(x) for x in b.split('-')] for b in inp.pop(0).split()]
        elif k == '--nmode': nmode = int(inp.pop(0))
        elif k == '--rows': rsel = [int(x) for x in inp.pop(0).split()]
        else: sys.exit('unknown option %s'%k)

    f = h5py.File(fin, 'r')
    freq = f['freq'][()]
    if 'V2_scale' in f:     # 16-bit: linear (scaled) covariance
        space = 'raw'; Vn, Wn, Nn = 'V2_scale', 'W2_scale', 'N2_scale'
    else:                   # IDT: coeff covariance
        space = 'eq'; Vn, Wn, Nn = 'V3_coeff', 'W3_coeff', 'N3_coeff'
    W = f[Wn][()]
    N = f[Nn][()]
    if Nn+'.mask' in f:
        N = np.where(f[Nn+'.mask'][()], 0., N)
    nA = f[Vn].shape[1]
    lip = f.attrs.get('localip')
    if lip is not None and len(lip) == nA//nAnt:
        rows = [int((x.decode() if isinstance(x,bytes) else str(x)).split('.')[-1])-8 for x in lip]
    else:
        rows = list(range(nA//nAnt))           # IDT recal: inputs in physical row order
    V = f[Vn][()]
    f.close()
    base = os.path.basename(fin)
    os.makedirs(odir, exist_ok=True)
    for k, row in enumerate(rows):
        if rsel is not None and row not in rsel:
            continue
        sl = slice(k*nAnt, (k+1)*nAnt)
        Vr = V[:, sl, :]
        C = np.matmul(Vr*W[:,None,:], Vr.conj().transpose(0,2,1))
        vec, lam, alive = rowModes(C, N[sl].T, nmode)
        rfi_chan = rfiChannels(lam, freq, thr, bands)
        fout = rowFileName(odir, site, row, base)
        saveModes(fout, vec, lam, rfi_chan, freq, space, fin, thr, alive)
        print('row%02d -> %s: %d RFI channels (lam1 median there %.1f), space=%s'%(
            row, os.path.basename(fout), rfi_chan.sum(), np.median(lam[rfi_chan,0]) if rfi_chan.any() else 0, space))
