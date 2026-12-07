#!/usr/bin/env python3
"""sbb_cut.py FILE T1 T2 [C0 C1] > out.sbb
Write a time-cut copy of one sbbw file to stdout: the 4096-B file header, every weight record (type 2), and the data
records (type 1) whose block overlaps [T1, T2] (unix s; t = epoch_second + 2 + sample0*2.56us). With C0 C1, data
records keep only channels C0..C1-1 (header nchan / f0_mhz and record size are rewritten). Pure python, read-only."""
import sys, struct
FHDR, RH = 4096, 128
fn, t1, t2 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
c = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None
out = sys.stdout.buffer
with open(fn, 'rb') as f:
    h = bytearray(f.read(FHDR))
    if h[:5] != b'SBBF1':
        sys.exit('not sbbw')
    nch, groups = struct.unpack_from('<II', h, 80)
    if c:
        f0, df = struct.unpack_from('<dd', h, 96)
        struct.pack_into('<I', h, 80, c[1] - c[0])
        struct.pack_into('<d', h, 96, f0 + df*c[0])
    out.write(h)
    ep, nd, nw = 0, 0, 0
    while True:
        r = f.read(RH)
        if len(r) < RH or r[:4] != b'SBBR':
            break
        typ, = struct.unpack_from('<I', r, 4)
        size, s0 = struct.unpack_from('<QQ', r, 24)
        e, = struct.unpack_from('<I', r, 48)
        if e > 0:
            ep = e
        if typ == 2:
            p = f.read(size)
            if len(p) < size:
                break
            out.write(r); out.write(p); nw += 1
            continue
        t = ep + 2 + s0*2.56e-6
        if typ == 1 and ep > 0 and t + groups*2.56e-6 > t1 and t < t2:
            p = f.read(size)
            if len(p) < size:
                break
            if c:
                rb = bytearray(r)
                b = memoryview(p)
                q = b''.join(bytes(b[g*nch + c[0]:g*nch + c[1]]) for g in range(groups))
                struct.pack_into('<Q', rb, 24, len(q))
                out.write(rb); out.write(q)
            else:
                out.write(r); out.write(p)
            nd += 1
        else:
            f.seek(size, 1)
            if typ == 1 and ep > 0 and t >= t2:
                pass
sys.stderr.write('%s: %d data, %d weight records\n' % (fn, nd, nw))
