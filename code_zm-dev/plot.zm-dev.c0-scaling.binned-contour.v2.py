#---------------------------------------------------------------------------------------------------
# c0 scaling write-up: height vs zm_prec contours of ZM heating and condensate detrainment,
# binned by instantaneous zm_prec (121-hr instantaneous output, 20S-20N ocean, years 1-5)
#   columns: CTL (full field), then each test case minus CTL
#   top row: zm_prec bin frequency (CTL) and its change
#---------------------------------------------------------------------------------------------------
import os, sys, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zm_dev_c0_cases import cases, scratch, t1, t2
lat_max  = 20
bins     = np.logspace(0, np.log10(64), 13)    # zm_prec bin edges [mm/d]
min_cnt  = 50
z_top    = 18.
# all four fields are composited (cache shared with binned-contour.v1), only these are plotted
comp_vars = ['zm_T_mid_tend','evap_ds_out','zm_detr_qc','zm_detr_qi']
var_opts = { # name : (scale factor, units, colormap, title)
  'zm_T_mid_tend': (86400.,     'K/d',    'RdBu_r',  'ZM heating'),
  'zm_detr_qc'   : (86400.*1e3, 'g/kg/d', 'viridis', 'ZM detrained liquid'),
  'zm_detr_qi'   : (86400.*1e3, 'g/kg/d', 'viridis', 'ZM detrained ice'),
}
m2mmd    = 86400.*1e3
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.c0-scaling.binned-contour.v2.png'
recalculate = False
#---------------------------------------------------------------------------------------------------
landfrac = np.nan_to_num(xr.open_dataset(sorted(glob.glob(
  f'{scratch}/E3SM.2026-ZM-DEV-03.ne30pg2/run/*.elm.h0.0001-01.nc'))[0])['landfrac'].values)
def composite(case):
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.nhours_x121.*.nc'))
  nb, out = len(bins)-1, None
  for f in fl:
    with xr.open_dataset(f, decode_times=False) as ds:
      it = np.where((ds['time'].values >= t1) & (ds['time'].values < t2))[0]
      if len(it) == 0: continue
      if out is None:
        ic = np.where((np.abs(ds['lat'].values) <= lat_max) & (landfrac < 0.01))[0]
        nl = ds.sizes['lev']
        out = dict(n=np.zeros(nb), z=np.zeros(nl), nz=0, ntot=0, nsnap=0, **{v:np.zeros((nb,nl)) for v in comp_vars})
      d  = ds.isel(time=it, ncol=ic)
      zp = d['zm_prec'].values*m2mmd
      ib = np.digitize(zp, bins)-1
      out['z'] += d['z_mid'].values.reshape(-1, out['z'].size).sum(0)/1e3; out['nz'] += zp.size
      out['ntot'] += zp.size; out['nsnap'] += len(it)
      data = {v:d[v].values for v in comp_vars}
      for b in range(nb):
        m = ib == b
        if not m.any(): continue
        out['n'][b] += m.sum()
        for v in comp_vars: out[v][b] += data[v][m].sum(0)
  for v in comp_vars: out[v] /= np.maximum(out['n'], 1)[:,None]
  out['z'] /= out['nz']
  return out
res = {}
for lab, case, _ in cases:
  tmp = f'{tmp_dir}/zm-dev.binned-contour.v1.{case}.t_{t1:g}-{t2:g}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab:10s} {case}', flush=True)
  res[lab] = composite(case); pickle.dump(res[lab], open(tmp,'wb'))
for lab in res: print(f'{lab:10s} snapshots {res[lab]["nsnap"]}, samples {res[lab]["ntot"]}')
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]; ctl = labs[0]
nrow, ncol = len(var_opts)+1, len(labs)
fig, axs = plt.subplots(nrow, ncol, figsize=(4.2*ncol, 3.2*nrow), squeeze=False)
bc = np.sqrt(bins[1:]*bins[:-1]); z = res[ctl]['z']; kz = z <= z_top
xt = [1, 2, 4, 8, 16, 32, 64]
frq = {l:100*res[l]['n']/res[l]['ntot'] for l in labs}
axs[0,0].bar(bc, frq[ctl], width=np.diff(bins), color='0.6', edgecolor='k')
axs[0,0].set(title=f'{ctl}: zm_prec frequency', ylabel='% of samples')
for j, l in enumerate(labs[1:], 1):
  axs[0,j].bar(bc, frq[l]-frq[ctl], width=np.diff(bins), color='0.6', edgecolor='k'); axs[0,j].axhline(0, color='k', lw=.5)
  axs[0,j].set(title=f'{l} - {ctl}: zm_prec frequency', ylabel='% of samples')
for i, (v, (fac, units, cmap, ttl)) in enumerate(var_opts.items(), 1):
  fld = {}
  for l in labs:
    x = res[l][v]*fac; x[res[l]['n'] < min_cnt] = np.nan; fld[l] = x[:, kz].T
  vmax = np.nanpercentile(np.abs(fld[ctl]), 99)
  lev  = np.linspace(-vmax, vmax, 21) if cmap == 'RdBu_r' else np.linspace(0, vmax, 21)
  cf = axs[i,0].contourf(bc, z[kz], fld[ctl], levels=lev, cmap=cmap, extend='both')
  plt.colorbar(cf, ax=axs[i,0], label=units); axs[i,0].set(title=f'{ctl}: {ttl}', ylabel='height [km]')
  dfs  = {l:fld[l]-fld[ctl] for l in labs[1:]}
  dmax = np.nanpercentile(np.abs(np.concatenate([d.ravel() for d in dfs.values()])), 99) or 1
  for j, l in enumerate(labs[1:], 1):
    cf = axs[i,j].contourf(bc, z[kz], dfs[l], levels=np.linspace(-dmax, dmax, 21), cmap='RdBu_r', extend='both')
    plt.colorbar(cf, ax=axs[i,j], label=units); axs[i,j].set(title=f'{l} - {ctl}: {ttl}', ylabel='height [km]')
for ax in axs.ravel():
  ax.set_xscale('log'); ax.set_xticks(xt); ax.set_xticklabels([str(x) for x in xt]); ax.minorticks_off()
  ax.set_xlabel('zm_prec [mm/d]')
fig.tight_layout(); fig.savefig(fig_file, dpi=120); print(fig_file)
