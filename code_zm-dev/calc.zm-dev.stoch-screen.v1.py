#---------------------------------------------------------------------------------------------------
# 1-month screening of the trigger-only stochastic CAPE threshold runs (2026-ZM-DEV-04 SCR cases)
# compare tropical (20S-20N) means of days 6-30 of month 1 with the v3 control started from the same IC
#---------------------------------------------------------------------------------------------------
import glob, numpy as np, xarray as xr
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
v3, v4  = 'E3SM.2026-ZM-DEV-03.ne30pg2.ftm_5e-5', 'E3SM.2026-ZM-DEV-04.ne30pg2'
cases = [('CTL rhc0 (v3)', f'{v3}.rhc0_T'),
         ('SCT 0-100 rhc0', f'{v4}.ftm_5e-5.rhc0_T.sct_T.sctmin_0.sctmax_100.scttau_21600')]
for d in sorted(glob.glob(f'{scratch}/{v4}.SCR.*')):
  c = d.split('/')[-1]
  mn, mx, tu = c.split('sctmin_')[1].split('.')[0], c.split('sctmax_')[1].split('.')[0], c.split('.tau_')[1].split('.')[0]
  lab = (f'max {mx} tau {tu}' if mn=='0' else f'DET {mx} tau {tu}')
  cases.append((lab, c))
lat_max, d1, d2 = 20, 5, 30
m2mmd = 86400.*1e3
print(f'20S-20N means, days {d1+1}-{d2} of month 1')
print(f'{"":16s}{"PRECT":>8s}{"ZMprec":>8s}{"ZMfrac":>8s}{"activ":>8s}{"CAPE":>8s}{"RESTOM":>8s}{"SWCF":>8s}{"std":>8s}{"p99.9":>8s}')
for lab, c in cases:
  fl = sorted(glob.glob(f'{scratch}/{c}/run/output.1da.AVERAGE.ndays_x1.0001-01-01-00000.nc'))
  if not fl: print(f'{lab:16s} missing'); continue
  ds = xr.open_dataset(fl[0], decode_times=False).isel(time=slice(d1, d2))
  lat, w = ds['lat'].values, ds['area'].values
  m = np.abs(lat) <= lat_max; w = w[m]
  def tm(x): return float((x.values[:, m].mean(0)*w).sum()/w.sum())
  pr  = ds['precip_total_surf_mass_flux']*m2mmd
  zmp = ds['zm_prec']*m2mmd
  rt  = ds['SW_flux_dn_at_model_top']-ds['SW_flux_up_at_model_top']-ds['LW_flux_up_at_model_top']
  sw  = ds['ShortwaveCloudForcing'] if 'ShortwaveCloudForcing' in ds else rt*np.nan
  p   = pr.values[:, m]
  std = float((p.std(0)*w).sum()/w.sum())
  ww  = np.broadcast_to(w, p.shape).ravel(); o = np.argsort(p, axis=None)
  cw  = np.cumsum(ww[o]); cw /= cw[-1]; p999 = float(np.interp(0.999, cw, p.ravel()[o]))
  print(f'{lab:16s}{tm(pr):8.3f}{tm(zmp):8.3f}{tm(zmp)/tm(pr):8.3f}{tm(ds["zm_activity"]):8.3f}'
        f'{(tm(ds["zm_cape"]) if "zm_cape" in ds else np.nan):8.1f}{tm(rt):8.1f}{tm(sw):8.1f}{std:8.2f}{p999:8.1f}')
