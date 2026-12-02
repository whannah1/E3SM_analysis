#---------------------------------------------------------------------------------------------------
# Is the ZM plume top capped by the CAPE parcel LEL? (plume freezing test, v5 LEL runs)
#   zm_cloud_properties starts the plume top at max(lel, limcnv+1) and only searches k >= lel-1,
#   so cldtop_klev - lel_klev is 0 (never lost buoyancy below the LEL => cap binds) or -1
#   (overshoot one level above the LEL), or > 0 (plume top below the LEL, cap not binding).
#   Compare the distribution of cldtop - lel between pfrz_F and pfrz_T, by zm_prec bin.
# data: 3-hourly instantaneous 2D output (output.3hr), 20S-20N ocean, active columns
# usage: micromamba run -n ux_env python calc.zm-dev.pfrz-lel.v1.py
#---------------------------------------------------------------------------------------------------
import glob, numpy as np, xarray as xr
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
pre = 'E3SM.2026-ZM-DEV-05.ne30pg2.LEL'
cases = [('F',f'{pre}.pfrz_F'), ('T',f'{pre}.pfrz_T')]
lat_max = 20
m2mmd = 86400.*1e3
t_skip = 5.                                   # skip the first 5 days [days]
pbins = np.array([0, 1, 4, 16, 64, 1e4])      # zm_prec bins [mm/d]
lf_file = 'E3SM.2026-ZM-DEV-05.ne30pg2.pfrz_F'
landfrac = np.nan_to_num(xr.open_dataset(f'{scratch}/{lf_file}/run/{lf_file}.elm.h0.0001-01.nc')['landfrac'].values.squeeze())
#---------------------------------------------------------------------------------------------------
res = {}
for lab, case in cases:
  fl = sorted(f for f in glob.glob(f'{scratch}/{case}/run/output.3hr.*.nc') if 'rhist' not in f)
  ds = xr.open_mfdataset(fl, combine='nested', concat_dim='time', decode_times=False,
                         data_vars='minimal', coords='minimal', compat='override')
  ds = ds.isel(time=np.where(ds['time'].values >= t_skip)[0])
  lat = ds['lat'].values
  ic  = np.where((np.abs(lat) <= lat_max) & (landfrac < 0.01))[0]
  d   = ds.isel(ncol=ic)
  act = d['zm_activity'].values > 0
  zp  = d['zm_prec'].values*m2mmd
  top = d['zm_cldtop_klev'].values.astype(int)
  lel = d['zm_lel_klev'].values.astype(int)
  # approximate level pressures from the hybrid coefficients
  # hybrid coefficients aren't in the 2D stream - take them from the monthly file
  with xr.open_dataset(sorted(glob.glob(f'{scratch}/{case}/run/output.1ma.*.nc'))[0], decode_times=False) as dm:
    hyam = dm['hyam'].values; hybm = dm['hybm'].values; P0 = float(dm['P0'].values)
  ps = d['ps'].values
  def plev(k): return (hyam[k]*P0 + hybm[k]*ps)/100.
  dk = (top - lel)[act]
  r = dict(ntime=d.sizes['time'], nact=act.sum(), act_frac=act.mean(), dk=dk,
           zp=zp[act], ptop=plev(top)[act], plel=plev(lel)[act])
  res[lab] = r
#---------------------------------------------------------------------------------------------------
def summ(dk):
  n = max(len(dk),1)
  return (dk <= -1).sum()/n, (dk == 0).sum()/n, (dk > 0).sum()/n, ((dk >= 1) & (dk <= 3)).sum()/n
print(f'\n20S-20N ocean, active ZM columns, 3-hourly instantaneous, days > {t_skip:g}')
print('dk = cldtop_klev - lel_klev:  <=-1: one level above LEL (overshoot cap)  0: at LEL (cap binds)  >0: below LEL')
for lab in ['F','T']:
  r = res[lab]
  print(f'pfrz_{lab}: {r["ntime"]} snapshots, active frac {r["act_frac"]:.3f}, '
        f'mean p_top {r["ptop"].mean():6.1f} hPa, mean p_lel {r["plel"].mean():6.1f} hPa, '
        f'dk min/max {r["dk"].min()}/{r["dk"].max()}')
print(f'\n{"zm_prec bin":>14s}{"case":>6s}{"n":>9s}{"dk<=-1":>8s}{"dk=0":>8s}{"dk>0":>8s}{"1-3":>7s}{"p_top":>8s}{"p_lel":>8s}')
for b in range(len(pbins)-1):
  for lab in ['F','T']:
    r = res[lab]; m = (r['zp'] >= pbins[b]) & (r['zp'] < pbins[b+1])
    if m.sum() == 0: continue
    a, z, p, n13 = summ(r['dk'][m])
    print(f'{pbins[b]:5.0f}-{pbins[b+1]:<6.0f}mm/d{lab:>6s}{m.sum():9d}{a:8.3f}{z:8.3f}{p:8.3f}{n13:7.3f}'
          f'{r["ptop"][m].mean():8.1f}{r["plel"][m].mean():8.1f}')
print('\nhistogram of dk (fraction), all active columns:')
ks = np.arange(-1, 16)
print('   dk  ' + ''.join(f'{k:6d}' for k in ks) + '   >15')
for lab in ['F','T']:
  dk = res[lab]['dk']; n = len(dk)
  print(f'pfrz_{lab}' + ''.join(f'{(dk==k).sum()/n:6.3f}' for k in ks) + f'{(dk>15).sum()/n:6.3f}')
