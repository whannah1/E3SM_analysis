#---------------------------------------------------------------------------------------------------
# Sanity check for the limited-overshoot (ovsf) runs: did the CAPE parcel LEL collapse (as in the
# unlimited allow_plume_overshoot runs), and how much deeper are the plume tops than the capped run?
#   data: 3-hourly instantaneous 2D output (output.3hr), 20S-20N ocean, active ZM columns,
#         days 5-60 (the 2-month screening segment), zm_prec 4-16 mm/d and 16-64 mm/d
#   reference (capped): E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_<F|T> with the same pfrz value
#   PASS (healthy) if, for 4-16 mm/d:  frac(p_lel >= 750 hPa) < 0.15   (capped ~0.01, collapsed ~0.67)
#                                  and mean zm_cape >= 0.7 x capped  (collapsed ~0.3 x)
#   also reports the cloud-top deepening (capped p_top - case p_top), which is what we want for the
#   Kelvin-wave test; a healthy run with ~no deepening is flagged NO-DEEPENING.
# usage: micromamba run -n ux_env python calc.zm-dev.ovsf-check.v1.py <case suffix> [...]
#   e.g. calc.zm-dev.ovsf-check.v1.py pfrz_T.ovs_T.ovsf_0.75     (exit code 0 if all PASS)
#---------------------------------------------------------------------------------------------------
import sys, glob, numpy as np, xarray as xr
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
pre = 'E3SM.2026-ZM-DEV-05.ne30pg2.LEL'
lat_max, t1, t2 = 20, 5., 61.
pbins = [(4,16), (16,64)]
lf_case = 'E3SM.2026-ZM-DEV-05.ne30pg2.pfrz_F'
landfrac = np.nan_to_num(xr.open_dataset(f'{scratch}/{lf_case}/run/{lf_case}.elm.h0.0001-01.nc')['landfrac'].values.squeeze())
#---------------------------------------------------------------------------------------------------
def stats(suffix):
  case = f'{pre}.{suffix}'
  fl = sorted(f for f in glob.glob(f'{scratch}/{case}/run/output.3hr.*.nc') if 'rhist' not in f)
  ds = xr.open_mfdataset(fl, combine='nested', concat_dim='time', decode_times=False,
                         data_vars='minimal', coords='minimal', compat='override')
  tt = ds['time'].values
  ds = ds.isel(time=np.where((tt >= t1) & (tt < t2))[0])
  with xr.open_dataset(sorted(glob.glob(f'{scratch}/{case}/run/output.1ma.*.nc'))[0], decode_times=False) as dm:
    hyam, hybm, P0 = dm['hyam'].values, dm['hybm'].values, float(dm['P0'].values)
  ic = np.where((np.abs(ds['lat'].values) <= lat_max) & (landfrac < 0.01))[0]
  d  = ds.isel(ncol=ic)
  act = d['zm_activity'].values > 0
  zp  = d['zm_prec'].values*86400e3
  ps  = d['ps'].values
  top = d['zm_cldtop_klev'].values.astype(int); lel = d['zm_lel_klev'].values.astype(int)
  ptop = (hyam[top]*P0 + hybm[top]*ps)/100.; plel = (hyam[lel]*P0 + hybm[lel]*ps)/100.
  cape = d['zm_cape'].values
  r = dict(ntime=d.sizes['time'])
  for lo, hi in pbins:
    m = act & (zp >= lo) & (zp < hi)
    r[(lo,hi)] = dict(n=int(m.sum()), cape=cape[m].mean(), ptop=ptop[m].mean(), plel=plel[m].mean(),
                      flow=(plel[m] >= 750).mean())
  return r
#---------------------------------------------------------------------------------------------------
ok_all = True
for suffix in sys.argv[1:]:
  pfrz = 'pfrz_T' if 'pfrz_T' in suffix else 'pfrz_F'
  ref, r = stats(pfrz), stats(suffix)
  print(f'\n=== {suffix}  vs capped {pfrz}   ({r["ntime"]} snapshots, days {t1:g}-{t2:g})')
  print(f'{"bin":>8s}{"case":>8s}{"n":>9s}{"cape":>8s}{"p_lel":>8s}{"p_top":>8s}{"lel>=750":>10s}')
  for b in pbins:
    for lab, x in [('capped', ref[b]), ('case', r[b])]:
      print(f'{b[0]:3d}-{b[1]:<4d}{lab:>8s}{x["n"]:9d}{x["cape"]:8.0f}{x["plel"]:8.0f}{x["ptop"]:8.0f}{x["flow"]:10.3f}')
  b = (4,16)
  healthy = (r[b]['flow'] < 0.15) and (r[b]['cape'] >= 0.7*ref[b]['cape'])
  deepen  = [ref[bb]['ptop'] - r[bb]['ptop'] for bb in pbins]
  verdict = 'PASS' if healthy else 'FAIL (LEL/CAPE collapse)'
  if healthy and max(deepen) < 10: verdict = 'PASS but NO-DEEPENING'
  print(f'cape ratio (4-16) {r[b]["cape"]/ref[b]["cape"]:.2f}   top deepening [hPa] 4-16: {deepen[0]:.0f}  16-64: {deepen[1]:.0f}')
  print(f'VERDICT {suffix}: {verdict}')
  ok_all = ok_all and healthy
sys.exit(0 if ok_all else 1)
