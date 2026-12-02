#---------------------------------------------------------------------------------------------------
# Sanity check for the ZM convective microphysics port (zm::zm_microp, branch whannah/eamxx/zm-micro-test)
# against the default-ZM control, over the first 2-month segment (days 5-61)
#   3hr stream (instantaneous): 20S-20N ocean, active ZM columns, zm_prec 4-16 and 16-64 mm/d bins
#       -> n, zm_cape, plume top / LEL pressure, frac(p_lel >= 750 hPa)
#   1da stream (daily mean): 20S-20N ocean means
#       -> total / ZM precip, surface ice precip fraction, ZM activity, LWP, IWP, OLR
# usage: micromamba run -n ux_env python calc.zm-dev.micro-check.v1.py [case] [control]
#---------------------------------------------------------------------------------------------------
import sys, glob, numpy as np, xarray as xr
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
case_def = 'E3SM.2026-ZM-DEV-06.ne30pg2.MICRO.mp_T'
ctrl_def = 'E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_F'
case = sys.argv[1] if len(sys.argv) > 1 else case_def
ctrl = sys.argv[2] if len(sys.argv) > 2 else ctrl_def
lat_max, t1, t2 = 20, 5., 61.
pbins = [(4,16), (16,64)]
lf_case = 'E3SM.2026-ZM-DEV-05.ne30pg2.pfrz_F'
landfrac = np.nan_to_num(xr.open_dataset(f'{scratch}/{lf_case}/run/{lf_case}.elm.h0.0001-01.nc')['landfrac'].values.squeeze())
#---------------------------------------------------------------------------------------------------
def open_stream(c, stream):
  fl = sorted(f for f in glob.glob(f'{scratch}/{c}/run/{stream}.*.nc') if 'rhist' not in f)
  ds = xr.open_mfdataset(fl, combine='nested', concat_dim='time', decode_times=False,
                         data_vars='minimal', coords='minimal', compat='override')
  tt = ds['time'].values
  return ds.isel(time=np.where((tt >= t1) & (tt < t2))[0])
#---------------------------------------------------------------------------------------------------
def stats(c):
  ds = open_stream(c, 'output.3hr')
  with xr.open_dataset(sorted(glob.glob(f'{scratch}/{c}/run/output.1ma.*.nc'))[0], decode_times=False) as dm:
    hyam, hybm, P0 = dm['hyam'].values, dm['hybm'].values, float(dm['P0'].values)
  ic = np.where((np.abs(ds['lat'].values) <= lat_max) & (landfrac < 0.01))[0]
  d  = ds.isel(ncol=ic)
  act = d['zm_activity'].values > 0
  zp  = d['zm_prec'].values*86400e3
  ps  = d['ps'].values
  top = d['zm_cldtop_klev'].values.astype(int); lel = d['zm_lel_klev'].values.astype(int)
  ptop = (hyam[top]*P0 + hybm[top]*ps)/100.; plel = (hyam[lel]*P0 + hybm[lel]*ps)/100.
  cape = d['zm_cape'].values
  r = dict(ntime=d.sizes['time'], act=act.mean())
  for lo, hi in pbins:
    m = act & (zp >= lo) & (zp < hi)
    r[(lo,hi)] = dict(n=int(m.sum()), cape=cape[m].mean(), ptop=ptop[m].mean(), plel=plel[m].mean(),
                      flow=(plel[m] >= 750).mean())
  # daily means
  dd = open_stream(c, 'output.1da').isel(ncol=ic)
  s2d = 86400e3
  r['prect'] = float(dd['precip_total_surf_mass_flux'].mean())*s2d
  r['preci'] = float(dd['precip_ice_surf_mass_flux'].mean())*s2d
  r['zmprec'] = float(dd['zm_prec'].mean())*s2d
  r['zmact'] = float(dd['zm_activity'].mean())
  r['lwp'] = float(dd['LiqWaterPath'].mean())
  r['iwp'] = float(dd['IceWaterPath'].mean())
  r['olr'] = float(dd['LW_flux_up_at_model_top'].mean())
  return r
#---------------------------------------------------------------------------------------------------
rc, rx = stats(ctrl), stats(case)
print(f'\n=== {case}\n    vs {ctrl}   (days {t1:g}-{t2:g}, 20S-20N ocean)')
print(f'\n{"":24s}{"control":>12s}{"case":>12s}')
for key, lab, fmt in [('prect','total precip [mm/d]','.3f'), ('zmprec','ZM precip [mm/d]','.3f'),
                      ('preci','ice precip [mm/d]','.3f'), ('zmact','ZM active frac (daily)','.3f'),
                      ('lwp','LWP [kg/m2]','.4f'), ('iwp','IWP [kg/m2]','.4f'), ('olr','OLR [W/m2]','.1f')]:
  print(f'{lab:24s}{rc[key]:12{fmt}}{rx[key]:12{fmt}}')
print(f'{"3hr active frac":24s}{rc["act"]:12.3f}{rx["act"]:12.3f}')
print(f'\n{"bin":>8s}{"case":>9s}{"n":>9s}{"cape":>8s}{"p_lel":>8s}{"p_top":>8s}{"lel>=750":>10s}')
for b in pbins:
  for lab, x in [('control', rc[b]), ('case', rx[b])]:
    print(f'{b[0]:3d}-{b[1]:<4d}{lab:>9s}{x["n"]:9d}{x["cape"]:8.0f}{x["plel"]:8.0f}{x["ptop"]:8.0f}{x["flow"]:10.3f}')
