#---------------------------------------------------------------------------------------------------
# latitude-height zonal means of ZM tendencies from the monthly mean output
#   variables: zm_T_mid_tend, evap_ds_out, zm_detr_qc, zm_detr_qi
#   zm_T_mid_tend is not in the 1ma output of older runs => falls back to the time mean of the
#   121-hour instantaneous output over the same window (noted in the panel title)
#   columns: each case, plus (last - first) difference
#---------------------------------------------------------------------------------------------------
import os, glob, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
cases = [ # (label, case name) - c0 scaling write-up, all ftm 0
  ('CTL',      'E3SM.2026-ZM-DEV-03.ne30pg2'),
  ('rhc0',     'E3SM.2026-ZM-DEV-03.ne30pg2.rhc0_T'),
  ('rhc0+tc0', 'E3SM.2026-ZM-DEV-03.ne30pg2.rhc0_T.tc0_T'),
]
diffs = [('rhc0','CTL'), ('rhc0+tc0','rhc0')]   # difference columns (a - b)
mon1, nmon = 12, 48                    # first month index and number of months (years 2-5)
t1, t2     = 365., 5*365.              # same window for the 121-hr fallback [days]
dlat, z_top = 2., 20.
var_opts = { # name : (scale factor, units, colormap, symmetric)
  'zm_T_mid_tend': (86400.,     'K/d',    'RdBu_r', True),
  'evap_ds_out'  : (86400./1004.64, 'K/d', 'RdBu_r', True),   # dry static energy tendency [J/kg/s] / cp (evap + melt/freeze of ZM precip)
  'zm_detr_qc'   : (86400.*1e3, 'g/kg/d', 'viridis', False),
  'zm_detr_qi'   : (86400.*1e3, 'g/kg/d', 'viridis', False),
}
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.c0-scaling.zonal-mean-2D.v1.png'
#---------------------------------------------------------------------------------------------------
lat_edges = np.arange(-90, 90+dlat, dlat); lat_c = 0.5*(lat_edges[1:]+lat_edges[:-1])
def zonal_mean(x, lat, area):
  # x (ncol,lev) -> (nlat,lev), area weighted
  ib = np.clip(np.digitize(lat, lat_edges)-1, 0, len(lat_c)-1)
  w  = np.bincount(ib, weights=area, minlength=len(lat_c))
  return np.stack([np.bincount(ib, weights=area*x[:,k], minlength=len(lat_c))/w for k in range(x.shape[1])], 1)
def time_mean_121hr(case, v):
  s, n = 0., 0
  for f in sorted(glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.nhours_x121.*.nc')):
    with xr.open_dataset(f, decode_times=False) as ds:
      it = np.where((ds['time'].values >= t1) & (ds['time'].values < t2))[0]
      if len(it): s = s + ds[v].isel(time=it).sum('time').values; n += len(it)
  return s/n, n
res = {}
for lab, case in cases:
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.1ma.AVERAGE.nmonths_x1.*.nc'))[mon1:mon1+nmon]
  ds = xr.open_mfdataset(fl, combine='by_coords', decode_times=False, data_vars='minimal', coords='minimal', compat='override')
  lat  = ds['lat'].values if 'time' not in ds['lat'].dims else ds['lat'].isel(time=0).values
  area = ds['area'].values if 'time' not in ds['area'].dims else ds['area'].isel(time=0).values
  r = dict(z=zonal_mean(ds['z_mid'].mean('time').values/1e3, lat, area), src={})
  for v in var_opts:
    if v in ds:
      x = ds[v].mean('time').values; r['src'][v] = f'1ma x{len(fl)}'
    else:
      x, n = time_mean_121hr(case, v); r['src'][v] = f'121hr inst x{n}'
    r[v] = zonal_mean(x, lat, area)
  res[lab] = r; print(f'{lab:18s} {len(fl)} months, sources: {r["src"]}')
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]
nl = len(labs); ncol = nl + len(diffs)
fig, axs = plt.subplots(len(var_opts), ncol, figsize=(4.6*ncol, 3.2*len(var_opts)), squeeze=False)
Y = res[labs[0]]['z']; X = np.broadcast_to(lat_c[:,None], Y.shape)
for i, (v, (fac, units, cmap, sym)) in enumerate(var_opts.items()):
  fld  = [res[l][v]*fac for l in labs]
  vmax = np.nanpercentile(np.abs(np.concatenate([f[Y <= z_top] for f in fld])), 99.5)
  lev  = np.linspace(-vmax, vmax, 21) if sym else np.linspace(0, vmax, 21)
  for j, lab in enumerate(labs):
    cf = axs[i,j].contourf(X, res[lab]['z'], fld[j], levels=lev, cmap=cmap, extend='both')
    plt.colorbar(cf, ax=axs[i,j], label=units)
    axs[i,j].set(ylim=(0, z_top), xlim=(-60, 60), title=f'{lab}\n{v} ({res[lab]["src"][v]})', ylabel='height [km]')
  dfs  = [fld[labs.index(a)]-fld[labs.index(b)] for a, b in diffs]
  dmax = np.nanpercentile(np.abs(np.concatenate([d[Y <= z_top] for d in dfs])), 99.5) or 1
  for m, (a, b) in enumerate(diffs):
    ax = axs[i,nl+m]
    cf = ax.contourf(X, Y, dfs[m], levels=np.linspace(-dmax, dmax, 21), cmap='RdBu_r', extend='both')
    plt.colorbar(cf, ax=ax, label=units)
    ax.set(ylim=(0, z_top), xlim=(-60, 60), title=f'{a} - {b}\n{v}', ylabel='height [km]')
for ax in axs[-1]: ax.set_xlabel('latitude')
fig.tight_layout(); fig.savefig(fig_file, dpi=120); print(fig_file)
