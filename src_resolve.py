'''source name -> J2000 RA/Dec (deg). The one source table of the BURSTT scripts (/data/kylin/bin, 2027-01-01).

  Sun / Moon: ephem, each call (J2000 astrometric). Other names: astropy name services (NAME, then 'PSR NAME'), then
  the local table LOCAL below; resolved once and cached. Short names are accepted when they match the start of exactly
  one known source (case and spaces ignored, 'PSR' dropped): B0329 -> B0329+54, J0332 -> J0332+5434 (= B0329+54),
  CAS -> CASA, RRAT2108 -> RRAT2108+5055.

  To add a source: LOCAL (J2000 degrees), and JNAME for another name of it. Nothing else holds a table:
  bf64_bfm2.resolve_source calls resolve() here.
  Used by pulse_beamform.py, check_times_bf256_target.py, ew_resteer.py / second_cal*.py (via bf64_bfm2) and the
  tracking beam (sbb_weights.py, fus_sbb_weights.py, beam_track.py, run_sbb_new.sh, fus_run_sbb.sh).

Check a name from the shell: python src_resolve.py NAME  (prints ra dec how; exit 1 if it does not resolve).'''
import sys
import numpy as np

LOCAL = {'3C286': (202.784535, 30.509156), '3C48': (24.422081, 33.159759), '3C147': (85.650575, 49.852009),
         '3C295': (212.835879, 52.202778), '3C196': (123.400138, 48.217396), '3C123': (69.268230, 29.670490),
         'CYGA': (299.868153, 40.733916), 'CASA': (350.850000, 58.815000), 'TAUA': (83.633083, 22.014500),
         'CRAB': (83.633083, 22.014500), 'VIRA': (187.705930, 12.391123),
         'B0329+54': (53.247333, 54.578778), 'B0531+21': (83.633083, 22.014500), 'B0950+08': (148.288792, 7.926611),
         'B1133+16': (174.013542, 15.851250), 'B1933+16': (293.949292, 16.277778), 'B2016+28': (304.640625, 28.668917),
         'B1642-03': (251.258471, -3.299222),
         # RRAT / PSR J2108+5055 (CHIME, arXiv:2608.21940 Table 1: 21h08m56.751s +50d55m53.1s, timing position)
         'RRAT2108+5055': (317.236463, 50.931417)}
JNAME = {'J0332+5434': 'B0329+54', 'J0953+0755': 'B0950+08', 'J1935+1616': 'B1933+16', 'J2018+2839': 'B2016+28',
         'J0534+2200': 'B0531+21', 'J1136+1551': 'B1133+16', 'J1645-0317': 'B1642-03',
         'J2108+5055': 'RRAT2108+5055'}
_cache = {}


def _key(name):
    return name.upper().replace(' ', '').replace('PSR', '')


def expand(name):
    '''full name for a unique prefix of a known source (or a J name of a known pulsar), else the name itself'''
    key = _key(name)
    known = set(LOCAL) | set(JNAME)
    if key in known:
        return JNAME.get(key, key)
    hits = sorted(set(JNAME.get(k, k) for k in known if k.startswith(key))) if len(key) >= 3 else []
    return hits[0] if len(hits) == 1 else name


def _body(key, t_unix):
    import ephem
    from datetime import datetime, timezone
    b = ephem.Sun() if key == 'SUN' else ephem.Moon()
    b.compute(ephem.Date(datetime.fromtimestamp(t_unix, timezone.utc).replace(tzinfo=None)), epoch=ephem.J2000)
    return np.degrees(float(b.a_ra)), np.degrees(float(b.a_dec)), 'ephem (J2000 astrometric at the event)'


def _lookup(name):
    '''astropy name services, then LOCAL'''
    err = ''
    try:
        from astropy.coordinates import SkyCoord
        for q in (name, 'PSR ' + name):
            try:
                c = SkyCoord.from_name(q)
                return float(c.icrs.ra.deg), float(c.icrs.dec.deg), 'SkyCoord.from_name(%r)' % q
            except Exception as e:
                err = str(e)
    except ImportError:
        err = 'no astropy'
    key = _key(name)
    for k in (key, JNAME.get(key, key), key.replace('-', '').replace('_', '')):
        if k in LOCAL:
            return LOCAL[k] + ('local table',)
    raise ValueError('cannot resolve source %r (%s; use --radec)' % (name, err[:60]))


def resolve(name, t_unix):
    key = _key(name)
    if key in ('SUN', 'MOON'):
        return _body(key, t_unix)
    if key in _cache:
        return _cache[key]
    full = expand(name)
    r = _lookup(full)
    if _key(full) != key:
        r = r[:2] + ('%s = %s, %s' % (name, full, r[2]),)
    _cache[key] = r
    return r


if __name__ == '__main__':
    import time
    try:
        ra, dec, how = resolve(' '.join(sys.argv[1:]), time.time())
        print('%.6f %.6f %s' % (ra, dec, how))
    except Exception as e:
        print('cannot resolve %r: %s' % (' '.join(sys.argv[1:]), e))
        sys.exit(1)
