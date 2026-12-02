#---------------------------------------------------------------------------------------------------
# Is the ZM plume top capped by the CAPE parcel LEL? (plume freezing test, v5 LEL runs)
#   zm_cloud_properties starts the plume top at max(lel, limcnv+1) and only searches k >= lel-1,
#   so cldtop_klev - lel_klev is 0 (never lost buoyancy below the LEL => cap binds) or -1
#   (overshoot one level above the LEL), or > 0 (plume top below the LEL, cap not binding).
#   Compare the distribution of cldtop - lel between pfrz_F and pfrz_T, by zm_prec bin.
# v2: all LEL-tag cases - adds allow_plume_overshoot (ovs) and num_cin=2 (ncin) runs
#     dk < 0 is now possible with ovs (plume top above the LEL)
# data: 3-hourly instantaneous 2D output (output.3hr), 20S-20N ocean, active columns
# usage: micromamba run -n ux_env python calc.zm-dev.pfrz-lel.v1.py
#---------------------------------------------------------------------------------------------------
import glob, numpy as np, xarray as xr
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
pre = 'E3SM.2026-ZM-DEV-05.ne30pg2.LEL'
cases = [(s, f'{pre}.{s}') for s in ['pfrz_F','pfrz_T','pfrz_F.ovs_T','pfrz_T.ovs_T','pfrz_F.ncin_2','pfrz_T.ncin_2']]
cases = [(l,c) for l,c in cases if glob.glob(f'{scratch}/{c}/run/output.3hr.*.nc')]   # skip cases without output yet
lat_max = 20
m2mmd = 86400.*1e3
t_skip = 5.                                   # skip the first 5 days [days]
t_max  = 61.                                  # first 2 months only (2x2 cases are being extended to 5 yr)
pbins = np.array([0, 1, 4, 16, 64, 1e4])      # zm_prec bins [mm/d]
lf_file = 'E3SM.2026-ZM-DEV-05.ne30pg2.pfrz_F'
landfrac = np.nan_to_num(xr.open_dataset(f'{scratch}/{lf_file}/run/{lf_file}.elm.h0.0001-01.nc')['landfrac'].values.squeeze())
#---------------------------------------------------------------------------------------------------
res = {}
for lab, case in cases:
  fl = sorted(f for f in glob.glob(f'{scratch}/{case}/run/output.3hr.*.nc') if 'rhist' not in f)
  ds = xr.open_mfdataset(fl, combine='nested', concat_dim='time', decode_times=False,
                         data_vars='minimal', coords='minimal', compat='override')
  ds = ds.isel(time=np.where((ds['time'].values >= t_skip) & (ds['time'].values < t_max))[0])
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
labs = [c[0] for c in cases]
print(f'\n20S-20N ocean, active ZM columns, 3-hourly instantaneous, days > {t_skip:g}')
print('dk = cldtop_klev - lel_klev:  <0: plume top above LEL   0: at LEL (cap binds)   >0: below LEL')
print(f'{"case":>14s}{"nsnap":>7s}{"act":>7s}{"p_top":>8s}{"p_lel":>8s}{"dk min":>8s}')
for lab in labs:
  r = res[lab]
  print(f'{lab:>14s}{r["ntime"]:7d}{r["act_frac"]:7.3f}{r["ptop"].mean():8.1f}{r["plel"].mean():8.1f}{r["dk"].min():8d}')
print(f'\n{"zm_prec bin":>14s}{"case":>15s}{"n":>9s}{"dk<0":>7s}{"dk=0":>7s}{"dk>0":>7s}{"p_top":>8s}{"p_lel":>8s}{"ptop-plel":>10s}')
for b in range(len(pbins)-1):
  for lab in labs:
    r = res[lab]; m = (r['zp'] >= pbins[b]) & (r['zp'] < pbins[b+1])
    if m.sum() < 100: continue
    dk = r['dk'][m]; n = len(dk)
    print(f'{pbins[b]:5.0f}-{pbins[b+1]:<6.0f}mm/d{lab:>15s}{n:9d}{(dk<0).sum()/n:7.3f}{(dk==0).sum()/n:7.3f}{(dk>0).sum()/n:7.3f}'
          f'{r["ptop"][m].mean():8.1f}{r["plel"][m].mean():8.1f}{(r["ptop"][m]-r["plel"][m]).mean():10.1f}')
  print()
