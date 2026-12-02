#---------------------------------------------------------------------------------------------------
# c0 scaling write-up: maps of time-mean precipitation, liquid water path and ice water path, years 1-5
#   columns: CTL (full field), then each test case minus CTL (global-mean difference in the title)
#   native ne30pg2 columns, triangulated; coastlines from the ELM land fraction
#---------------------------------------------------------------------------------------------------
import os, sys, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.tri as mtri
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zm_dev_c0_cases import cases, scratch, mon1, nmon
var_opts = { # name : (scale factor, units, title, colormap, levels for CTL, diff colormap)
  'precip_total_surf_mass_flux': (86400.*1e3, 'mm/d', 'precipitation',    'viridis', [0,.5,1,2,3,4,6,8,10,13,16,20], 'BrBG'),
  'LiqWaterPath'               : (1e3,        'g/m2', 'liquid water path','Blues',   np.arange(0,240,20),           'BrBG'),
  'IceWaterPath'               : (1e3,        'g/m2', 'ice water path',   'Purples', np.arange(0,260,20),           'BrBG'),
}
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.c0-scaling.maps.v1.png'
recalculate = False
#---------------------------------------------------------------------------------------------------
res = {}
for lab, case, _ in cases:
  tmp = f'{tmp_dir}/zm-dev.c0-scaling.maps.v1.{case}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab:10s} {case}', flush=True)
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.1ma.AVERAGE.nmonths_x1.*.nc'))[mon1:mon1+nmon]
  ds = xr.open_mfdataset(fl, combine='by_coords', decode_times=False, data_vars='minimal', coords='minimal', compat='override')
  g  = lambda n: ds[n].values if 'time' not in ds[n].dims else ds[n].isel(time=0).values
  r  = dict(lat=g('lat'), lon=g('lon'), area=g('area'), nmon=len(fl))
  for v in var_opts: r[v] = ds[v].mean('time').values
  res[lab] = r; pickle.dump(r, open(tmp,'wb'))
for lab in res: print(f'{lab:10s} {res[lab]["nmon"]} months')
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]; ctl = labs[0]; r0 = res[ctl]
lat, lon, area = r0['lat'], np.where(r0['lon'] > 180, r0['lon']-360, r0['lon']), r0['area']
tri = mtri.Triangulation(lon, lat)
x = lon[tri.triangles]; tri.set_mask(x.max(1)-x.min(1) > 90)      # drop triangles across the date line
landfrac = np.nan_to_num(xr.open_dataset(sorted(glob.glob(
  f'{scratch}/E3SM.2026-ZM-DEV-03.ne30pg2/run/*.elm.h0.0001-01.nc'))[0])['landfrac'].values)
gm = lambda f: (f*area).sum()/area.sum()
fig, axs = plt.subplots(len(var_opts), len(labs), figsize=(5.2*len(labs), 2.9*len(var_opts)), squeeze=False)
for i, (v, (fac, units, ttl, cmap, lev, dcmap)) in enumerate(var_opts.items()):
  fld = {l:res[l][v]*fac for l in labs}
  cf = axs[i,0].tricontourf(tri, fld[ctl], levels=lev, cmap=cmap, extend='max')
  plt.colorbar(cf, ax=axs[i,0], label=units, shrink=0.85)
  axs[i,0].set_title(f'{ctl}: {ttl} (mean {gm(fld[ctl]):.3g})', fontsize=9)
  dfs  = {l:fld[l]-fld[ctl] for l in labs[1:]}
  dmax = np.nanpercentile(np.abs(np.concatenate(list(dfs.values()))), 99)
  for j, l in enumerate(labs[1:], 1):
    cf = axs[i,j].tricontourf(tri, dfs[l], levels=np.linspace(-dmax, dmax, 21), cmap=dcmap, extend='both')
    plt.colorbar(cf, ax=axs[i,j], label=units, shrink=0.85)
    axs[i,j].set_title(f'{l} - {ctl}: {ttl} ({gm(dfs[l]):+.2g})', fontsize=9)
for ax in axs.ravel():
  ax.tricontour(tri, landfrac, levels=[0.5], colors='k', linewidths=0.4)
  ax.set(xlim=(-180, 180), ylim=(-90, 90), aspect='equal', xticks=range(-180,181,60), yticks=range(-90,91,30))
  ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(fig_file, dpi=130); print(fig_file)
