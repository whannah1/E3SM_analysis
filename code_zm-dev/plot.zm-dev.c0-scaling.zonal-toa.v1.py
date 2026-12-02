#---------------------------------------------------------------------------------------------------
# c0 scaling write-up: zonal-mean net TOA radiation, years 1-5
#   panels: net TOA (RESTOM), net shortwave (SW down - SW up), net longwave (-OLR)
#   top row: zonal means for each case; bottom row: each case minus CTL
#---------------------------------------------------------------------------------------------------
import os, sys, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zm_dev_c0_cases import cases, scratch, mon1, nmon
dlat = 2.
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.c0-scaling.zonal-toa.v1.png'
recalculate = False
fields = { # title : function of the dataset
  'net TOA (RESTOM)' : lambda d: d['SW_flux_dn_at_model_top']-d['SW_flux_up_at_model_top']-d['LW_flux_up_at_model_top'],
  'net TOA shortwave': lambda d: d['SW_flux_dn_at_model_top']-d['SW_flux_up_at_model_top'],
  'net TOA longwave' : lambda d: -d['LW_flux_up_at_model_top'],
}
#---------------------------------------------------------------------------------------------------
lat_edges = np.arange(-90, 90+dlat, dlat); lat_c = 0.5*(lat_edges[1:]+lat_edges[:-1])
res = {}
for lab, case, _ in cases:
  tmp = f'{tmp_dir}/zm-dev.c0-scaling.zonal-toa.v1.{case}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab:10s} {case}', flush=True)
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.1ma.AVERAGE.nmonths_x1.*.nc'))[mon1:mon1+nmon]
  ds = xr.open_mfdataset(fl, combine='by_coords', decode_times=False, data_vars='minimal', coords='minimal', compat='override')
  g  = lambda n: ds[n].values if 'time' not in ds[n].dims else ds[n].isel(time=0).values
  lat, area = g('lat'), g('area')
  ib = np.clip(np.digitize(lat, lat_edges)-1, 0, len(lat_c)-1); w = np.bincount(ib, weights=area, minlength=len(lat_c))
  r = dict(nmon=len(fl))
  for k, f in fields.items():
    x = f(ds).mean('time').values
    r[k] = np.bincount(ib, weights=area*x, minlength=len(lat_c))/w
    r[k+' gm'] = (x*area).sum()/area.sum()
  res[lab] = r; pickle.dump(r, open(tmp,'wb'))
for lab in res: print(f'{lab:10s} {res[lab]["nmon"]} months  '+'  '.join(f'{k}: {res[lab][k+" gm"]:.2f}' for k in fields))
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]; ctl = labs[0]; clr = {c[0]:c[2] for c in cases}
xs = np.sin(np.deg2rad(lat_c))                       # area-weighted latitude axis
fig, axs = plt.subplots(2, len(fields), figsize=(5*len(fields), 7.5), sharex=True)
for j, k in enumerate(fields):
  for l in labs:
    axs[0,j].plot(xs, res[l][k], color=clr[l], lw=1.5, label=f'{l} ({res[l][k+" gm"]:.2f})')
    if l != ctl:
      axs[1,j].plot(xs, res[l][k]-res[ctl][k], color=clr[l], lw=1.5,
                    label=f'{l} - {ctl} ({res[l][k+" gm"]-res[ctl][k+" gm"]:+.2f})')
  axs[1,j].axhline(0, color='k', lw=.5)
  axs[0,j].set(title=k, ylabel='W/m2'); axs[1,j].set(title=f'{k}: difference from {ctl}', ylabel='W/m2')
  for ax in axs[:,j]: ax.legend(fontsize=7); ax.grid(alpha=.3)
lt = [-60,-30,-15,0,15,30,60]
for ax in axs[1]: ax.set_xticks(np.sin(np.deg2rad(lt))); ax.set_xticklabels([str(t) for t in lt]); ax.set_xlabel('latitude')
fig.tight_layout(); fig.savefig(fig_file, dpi=130); print(fig_file)
