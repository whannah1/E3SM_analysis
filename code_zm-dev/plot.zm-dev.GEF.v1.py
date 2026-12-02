#---------------------------------------------------------------------------------------------------
# greenhouse enhancement factor (GEF) binned by daily precip anomaly
#   GEF = -OLR' / (Lv * P')   (daily anomalies from a smoothed seasonal cycle)
#   method follows publication_scripts/2026_scream_decadal/code/FXX-GEF-xy.py and Kim et al. (2015)
#   https://doi.org/10.1175/JCLI-D-14-00767.1 - same precip bins
# changes vs the original: native ne30pg2 model data (no remap), matplotlib instead of PyNGL,
#   anomalies relative to the first 3 harmonics of the day-of-year climatology (smoother with few
#   years of model data; applied to obs too for consistency), area weighting
#---------------------------------------------------------------------------------------------------
import os, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scratch  = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
obs_root = '/lustre/orion/cli115/world-shared/diagnostics/observations/Atm/time-series'
p3 = 'E3SM.2026-ZM-DEV-03.ne30pg2'
cases = [ # (label, case name or 'Obs', color, linestyle)
  ('NOAA/IMERG',     'Obs',                         'k',          '-'),
  ('CTL',            p3,                            'tab:gray',   '-'),
  ('ftm 5e-5',       f'{p3}.ftm_5e-5',              'tab:blue',   '-'),
  ('rhc0',           f'{p3}.rhc0_T',                'tab:orange', '-'),
  ('rhc0+tc0',       f'{p3}.rhc0_T.tc0_T',          'tab:orange', '--'),
  ('5e-5 rhc0',      f'{p3}.ftm_5e-5.rhc0_T',       'tab:green',  '-'),
  ('1e-4 rhc0',      f'{p3}.ftm_0.0001.rhc0_T',     'tab:red',    '-'),
  ('1e-4 rhc0+tc0',  f'{p3}.ftm_0.0001.rhc0_T.tc0_T','tab:red',   '--'),
]
lat1, lat2   = -30, 30
yr_skip, nyr = 1, 4          # model: skip spin-up year, then use nyr years
obs_yr1, obs_yr2 = 2001, 2010
nharm        = 3             # harmonics retained in the seasonal cycle
min_cnt      = 100
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.GEF.v1.png'
recalculate = False
#---------------------------------------------------------------------------------------------------
# precip bins - Kim et al. (2015), same as FXX-GEF-xy.py
nb = 51
bot, top = np.zeros(nb), np.zeros(nb)
top[0] = 0.09797; bot[0] = 10**(np.log10(top[0])-0.065)
for i in range(1, nb-1): bot[i] = top[i-1]; top[i] = 10**(0.065+np.log10(bot[i]))
top[nb-2] = 150; bot[nb-1] = 150; top[nb-1] = 1000
edges = np.append(bot, top[-1]); ctr = 0.5*(bot+top)
#---------------------------------------------------------------------------------------------------
def deseason(x, doy):
  # x (time, space): remove mean + first nharm harmonics of the annual cycle (least squares)
  w = 2*np.pi*doy/365.
  G = [np.ones_like(w)] + [f(k*w) for k in range(1, nharm+1) for f in (np.cos, np.sin)]
  G = np.stack(G, 1)
  coef, *_ = np.linalg.lstsq(G, x, rcond=None)
  return x - G @ coef
def bin_stats(pa, oa, w):
  # area-weighted bin means of precip and OLR anomalies, binned by precip anomaly
  ib = np.digitize(pa.ravel(), edges)-1
  ok = (ib >= 0) & (ib < nb) & np.isfinite(oa.ravel()) & np.isfinite(pa.ravel())
  ww = np.broadcast_to(w, pa.shape).ravel()[ok]; ib = ib[ok]
  sw = np.bincount(ib, weights=ww, minlength=nb)
  cnt = np.bincount(ib, minlength=nb)
  out = dict(cnt=cnt, pct=100*sw/np.broadcast_to(w, pa.shape).sum(),
             pcp=np.bincount(ib, weights=ww*pa.ravel()[ok], minlength=nb)/np.maximum(sw, 1e-30),
             olr=np.bincount(ib, weights=ww*oa.ravel()[ok], minlength=nb)/np.maximum(sw, 1e-30))
  return out
#---------------------------------------------------------------------------------------------------
def calc_model(case):
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.1da.AVERAGE.ndays_x1.*.nc'))
  d0 = xr.open_dataset(fl[0], decode_times=False)
  lat, area = d0['lat'].values, d0['area'].values
  ic = np.where((lat >= lat1) & (lat <= lat2))[0]
  P, O, T = [], [], []
  for f in fl:
    with xr.open_dataset(f, decode_times=False) as ds:
      P.append(ds['precip_total_surf_mass_flux'].isel(ncol=ic).values*86400e3)   # m/s -> mm/d
      O.append(ds['LW_flux_up_at_model_top'].isel(ncol=ic).values)
      T.append(ds['time'].values)
  P, O, T = np.concatenate(P), np.concatenate(O), np.concatenate(T)
  k = (T >= 365*yr_skip) & (T < 365*(yr_skip+nyr))
  P, O, T = P[k], O[k], T[k]
  doy = np.mod(np.floor(T), 365)
  return bin_stats(deseason(P, doy), deseason(O, doy), area[ic])
def calc_obs():
  dp = xr.open_dataset(f'{obs_root}/IMERG_Daily/PRECT_200101_202012.nc')
  do = xr.open_dataset(f'{obs_root}/NOAA-OLR_Daily/FLUT_198601_202112.nc')
  sel = lambda d: d.sel(time=slice(f'{obs_yr1}-01-01', f'{obs_yr2}-12-31'))
  dp, do = sel(dp), sel(do)
  dp = dp.sel(lat=slice(lat1, lat2)) if dp.lat[0] < dp.lat[-1] else dp.sel(lat=slice(lat2, lat1))
  do = do.sel(lat=slice(lat1, lat2)) if do.lat[0] < do.lat[-1] else do.sel(lat=slice(lat2, lat1))
  do = do.reindex(lat=dp.lat, method='nearest', tolerance=0.01)
  # keep days present in both, drop Feb 29
  t = np.intersect1d(dp.time.dt.floor('D').values, do.time.dt.floor('D').values)
  dp = dp.assign_coords(time=dp.time.dt.floor('D')).sel(time=t)
  do = do.assign_coords(time=do.time.dt.floor('D')).sel(time=t)
  keep = ~((dp.time.dt.month == 2) & (dp.time.dt.day == 29)).values
  P = dp['PRECT'].transpose('time','lat','lon').values[keep]
  O = do['FLUT'].transpose('time','lat','lon').values[keep]
  # units: file attributes disagree (m/s vs mm/hr) - decide from the magnitude of the tropical mean
  pm = np.nanmean(P)
  P = P*86400e3 if pm < 1e-5 else (P*24 if pm < 1 else P)
  doy = np.arange(P.shape[0]) % 365
  nt = P.shape[0]; P = P.reshape(nt, -1); O = O.reshape(nt, -1)
  w = np.broadcast_to(np.cos(np.deg2rad(dp.lat.values))[:,None], (dp.sizes['lat'], dp.sizes['lon'])).ravel()
  ok = np.all(np.isfinite(P), 0) & np.all(np.isfinite(O), 0)
  return bin_stats(deseason(P[:,ok], doy), deseason(O[:,ok], doy), w[ok])
#---------------------------------------------------------------------------------------------------
res = {}
for lab, case, *_ in cases:
  tag = f'obs.{obs_yr1}-{obs_yr2}' if case == 'Obs' else f'{case}.yr_{yr_skip+1}-{yr_skip+nyr}'
  tmp = f'{tmp_dir}/zm-dev.GEF.v1.{tag}.lat_{lat1}_{lat2}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab}', flush=True)
  res[lab] = calc_obs() if case == 'Obs' else calc_model(case)
  pickle.dump(res[lab], open(tmp,'wb'))
#---------------------------------------------------------------------------------------------------
rho, Lv = 1e3, 2.5104e6
fig, axs = plt.subplots(3, 1, figsize=(7, 11), sharex=True)
print(f'GEF {lat1}-{lat2} lat, weighted mean over P\' bins:  {"1-10 mm/d":>10s} {"10-50 mm/d":>11s}')
for lab, case, clr, ls in cases:
  r = res[lab]; m = (r['cnt'] >= min_cnt) & (r['pcp'] > 0)
  gef = np.where(m, -r['olr']/(r['pcp']/86400e3*rho*Lv), np.nan)
  axs[0].plot(ctr[m], gef[m], color=clr, ls=ls, lw=2, label=lab)
  axs[1].plot(ctr[m], r['olr'][m], color=clr, ls=ls, lw=2)
  axs[2].plot(ctr, np.where(r['cnt'] > 0, r['pct'], np.nan), color=clr, ls=ls, lw=2)
  def wm(a, b):
    k = m & (ctr >= a) & (ctr < b); return np.nansum(gef[k]*r['pct'][k])/np.nansum(r['pct'][k])
  print(f'  {lab:16s}  {wm(1,10):10.3f} {wm(10,50):11.3f}')
axs[0].set(xscale='log', yscale='log', ylim=(0.01, 4), ylabel='GEF', title=f'GEF vs daily precip anomaly ({lat1}-{lat2} lat)')
axs[1].set(ylim=(-150, 0), ylabel="OLR' [W/m2]")
axs[2].set(yscale='log', ylabel='frequency [%]', xlabel="precip anomaly [mm/day]", xlim=(0.1, 500))
axs[0].legend(fontsize=8, ncol=2)
for ax in axs: ax.grid(alpha=0.3, which='both')
fig.tight_layout(); fig.savefig(fig_file, dpi=130); print(fig_file)
