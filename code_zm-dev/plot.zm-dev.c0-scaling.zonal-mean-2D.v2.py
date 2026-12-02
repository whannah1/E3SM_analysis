#---------------------------------------------------------------------------------------------------
# c0 scaling write-up: latitude-height zonal means of ZM heating and condensate detrainment, years 1-5
#   detrainment from the monthly means; ZM heating from the time mean of the 121-hr instantaneous
#   output for every case (the older runs lack zm_T_mid_tend in the monthly output, so the same
#   source is used for all cases to keep the differences consistent)
#   columns: CTL (full field), then each test case minus CTL
#---------------------------------------------------------------------------------------------------
import os, sys, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zm_dev_c0_cases import cases, scratch, t1, t2, mon1, nmon
dlat, z_top = 2., 20.
var_opts = { # name : (scale factor, units, colormap, title, source)
  'zm_T_mid_tend': (86400.,     'K/d',    'RdBu_r',  'ZM heating',          '121hr'),
  'zm_detr_qc'   : (86400.*1e3, 'g/kg/d', 'viridis', 'ZM detrained liquid', '1ma'),
  'zm_detr_qi'   : (86400.*1e3, 'g/kg/d', 'viridis', 'ZM detrained ice',    '1ma'),
}
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.c0-scaling.zonal-mean-2D.v2.png'
recalculate = False
#---------------------------------------------------------------------------------------------------
lat_edges = np.arange(-90, 90+dlat, dlat); lat_c = 0.5*(lat_edges[1:]+lat_edges[:-1])
def zonal_mean(x, lat, area):
  ib = np.clip(np.digitize(lat, lat_edges)-1, 0, len(lat_c)-1)
  w  = np.bincount(ib, weights=area, minlength=len(lat_c))
  return np.stack([np.bincount(ib, weights=area*x[:,k], minlength=len(lat_c))/w for k in range(x.shape[1])], 1)
def time_mean_121hr(case, v):
  s, n = 0., 0
  for f in sorted(glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.nhours_x121.*.nc')):
    with xr.open_dataset(f, decode_times=False) as ds:
      it = np.where((ds['time'].values >= t1) & (ds['time'].values < t2))[0]
      if len(it): s = s + ds[v].isel(time=it).sum('time').values; n += len(it)
  return s/n
res = {}
for lab, case, _ in cases:
  tmp = f'{tmp_dir}/zm-dev.c0-scaling.zonal-mean-2D.v2.{case}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab:10s} {case}', flush=True)
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.1ma.AVERAGE.nmonths_x1.*.nc'))[mon1:mon1+nmon]
  ds = xr.open_mfdataset(fl, combine='by_coords', decode_times=False, data_vars='minimal', coords='minimal', compat='override')
  lat  = ds['lat'].values  if 'time' not in ds['lat'].dims  else ds['lat'].isel(time=0).values
  area = ds['area'].values if 'time' not in ds['area'].dims else ds['area'].isel(time=0).values
  r = dict(z=zonal_mean(ds['z_mid'].mean('time').values/1e3, lat, area), nmon=len(fl))
  for v, opt in var_opts.items():
    x = time_mean_121hr(case, v) if opt[4] == '121hr' else ds[v].mean('time').values
    r[v] = zonal_mean(x, lat, area)
  res[lab] = r; pickle.dump(r, open(tmp,'wb'))
for lab in res: print(f'{lab:10s} {res[lab]["nmon"]} months')
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]; ctl = labs[0]
fig, axs = plt.subplots(len(var_opts), len(labs), figsize=(4.6*len(labs), 3.2*len(var_opts)), squeeze=False)
Y = res[ctl]['z']; X = np.broadcast_to(lat_c[:,None], Y.shape); kz = Y <= z_top
for i, (v, (fac, units, cmap, ttl, src)) in enumerate(var_opts.items()):
  fld  = {l:res[l][v]*fac for l in labs}
  vmax = np.nanpercentile(np.abs(fld[ctl][kz]), 99.5)
  lev  = np.linspace(-vmax, vmax, 21) if cmap == 'RdBu_r' else np.linspace(0, vmax, 21)
  cf = axs[i,0].contourf(X, Y, fld[ctl], levels=lev, cmap=cmap, extend='both')
  plt.colorbar(cf, ax=axs[i,0], label=units); axs[i,0].set(title=f'{ctl}: {ttl}')
  dfs  = {l:fld[l]-fld[ctl] for l in labs[1:]}
  dmax = np.nanpercentile(np.abs(np.concatenate([d[kz] for d in dfs.values()])), 99.5) or 1
  for j, l in enumerate(labs[1:], 1):
    cf = axs[i,j].contourf(X, Y, dfs[l], levels=np.linspace(-dmax, dmax, 21), cmap='RdBu_r', extend='both')
    plt.colorbar(cf, ax=axs[i,j], label=units); axs[i,j].set(title=f'{l} - {ctl}: {ttl}')
for ax in axs.ravel(): ax.set(ylim=(0, z_top), xlim=(-60, 60), ylabel='height [km]')
for ax in axs[-1]: ax.set_xlabel('latitude')
fig.tight_layout(); fig.savefig(fig_file, dpi=120); print(fig_file)
