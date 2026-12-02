#---------------------------------------------------------------------------------------------------
# height vs zm_prec contour plots of ZM tendencies binned by instantaneous zm_prec
#   variables: zm_T_mid_tend, evap_ds_out, zm_detr_qc, zm_detr_qi
#   data: 121-hour instantaneous output (staggered times of day), 20S-20N ocean
#   columns: each case, plus (last - first) difference
# composites are on model levels (ocean only => levels are ~ fixed height) and plotted
# against the all-sample mean z_mid
#---------------------------------------------------------------------------------------------------
import os, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
cases = [ # (label, case name) - c0 scaling write-up, all ftm 0
  ('CTL',      'E3SM.2026-ZM-DEV-03.ne30pg2'),
  ('rhc0',     'E3SM.2026-ZM-DEV-03.ne30pg2.rhc0_T'),
  ('rhc0+tc0', 'E3SM.2026-ZM-DEV-03.ne30pg2.rhc0_T.tc0_T'),
]
diffs = [('rhc0','CTL'), ('rhc0+tc0','rhc0')]   # difference columns (a - b)
t1, t2   = 365., 5*365.              # time window [days since start] (years 2-5)
lat_max  = 20
bins     = np.logspace(0, np.log10(64), 13)    # zm_prec bin edges [mm/d]
min_cnt  = 50                        # mask bins with fewer samples
z_top    = 18.                       # [km]
var_opts = { # name : (scale factor, units, colormap, symmetric)
  'zm_T_mid_tend': (86400.,     'K/d',    'RdBu_r', True),
  'evap_ds_out'  : (86400./1004.64, 'K/d', 'RdBu_r', True),   # dry static energy tendency [J/kg/s] / cp (evap + melt/freeze of ZM precip)
  'zm_detr_qc'   : (86400.*1e3, 'g/kg/d', 'viridis', False),
  'zm_detr_qi'   : (86400.*1e3, 'g/kg/d', 'viridis', False),
}
m2mmd    = 86400.*1e3
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.c0-scaling.binned-contour.v1.png'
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
        out = dict(n=np.zeros(nb), z=np.zeros(nl), nz=0, ntot=0, nsnap=0,
                   **{v:np.zeros((nb,nl)) for v in var_opts})
      d  = ds.isel(time=it, ncol=ic)
      zp = d['zm_prec'].values*m2mmd
      ib = np.digitize(zp, bins)-1
      out['z'] += d['z_mid'].values.reshape(-1, out['z'].size).sum(0)/1e3; out['nz'] += zp.size
      out['ntot'] += zp.size; out['nsnap'] += len(it)
      data = {v:d[v].values for v in var_opts}
      for b in range(nb):
        m = ib == b
        if not m.any(): continue
        out['n'][b] += m.sum()
        for v in var_opts: out[v][b] += data[v][m].sum(0)
  for v in var_opts: out[v] /= np.maximum(out['n'], 1)[:,None]
  out['z'] /= out['nz']
  return out
#---------------------------------------------------------------------------------------------------
res = {}
for lab, case in cases:
  tmp = f'{tmp_dir}/zm-dev.binned-contour.v1.{case}.t_{t1:g}-{t2:g}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab:18s} {case}', flush=True)
  res[lab] = composite(case); pickle.dump(res[lab], open(tmp,'wb'))
for lab in res: print(f'{lab:18s} snapshots {res[lab]["nsnap"]}, samples {res[lab]["ntot"]}')
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]
nl = len(labs); ncol = nl + len(diffs)
fig, axs = plt.subplots(len(var_opts)+1, ncol, figsize=(4.2*ncol, 3.2*(len(var_opts)+1)), squeeze=False)
bc   = np.sqrt(bins[1:]*bins[:-1])
z    = res[labs[0]]['z']
kz   = z <= z_top
# top row: frequency of each zm_prec bin
for j, lab in enumerate(labs):
  axs[0,j].bar(bc, 100*res[lab]['n']/res[lab]['ntot'], width=np.diff(bins), align='center', color='0.6', edgecolor='k')
  axs[0,j].set(xscale='log', title=f'{lab}', ylabel='% of samples', xlabel='zm_prec [mm/d]')
for m, (a, b) in enumerate(diffs):
  r0, r1, ax = res[b], res[a], axs[0,nl+m]
  ax.bar(bc, 100*(r1['n']/r1['ntot']-r0['n']/r0['ntot']), width=np.diff(bins), color='0.6', edgecolor='k')
  ax.axhline(0, color='k', lw=.5)
  ax.set(xscale='log', title=f'{a} - {b}', ylabel='% of samples', xlabel='zm_prec [mm/d]')
for i, (v, (fac, units, cmap, sym)) in enumerate(var_opts.items()):
  fld = []
  for lab in labs:
    x = res[lab][v]*fac; x[res[lab]['n'] < min_cnt] = np.nan; fld.append(x[:, kz].T)
  vmax = np.nanpercentile(np.abs(np.concatenate([f.ravel() for f in fld])), 99)
  lev  = np.linspace(-vmax, vmax, 21) if sym else np.linspace(0, vmax, 21)
  for j, lab in enumerate(labs):
    cf = axs[i+1,j].contourf(bc, z[kz], fld[j], levels=lev, cmap=cmap, extend='both')
    plt.colorbar(cf, ax=axs[i+1,j], label=units)
    axs[i+1,j].set(xscale='log', title=f'{v}', ylabel='height [km]', xlabel='zm_prec [mm/d]')
  dfs  = [fld[labs.index(a)]-fld[labs.index(b)] for a, b in diffs]
  dmax = np.nanpercentile(np.abs(np.concatenate([d.ravel() for d in dfs])), 99) or 1
  for m, (a, b) in enumerate(diffs):
    ax = axs[i+1,nl+m]
    cf = ax.contourf(bc, z[kz], dfs[m], levels=np.linspace(-dmax, dmax, 21), cmap='RdBu_r', extend='both')
    plt.colorbar(cf, ax=ax, label=units)
    ax.set(xscale='log', title=f'{v}: {a} - {b}', ylabel='height [km]', xlabel='zm_prec [mm/d]')
xt = [1, 2, 4, 8, 16, 32, 64]
for ax in axs.ravel():
  ax.set_xticks(xt); ax.set_xticklabels([str(x) for x in xt]); ax.minorticks_off()
fig.tight_layout(); fig.savefig(fig_file, dpi=120); print(fig_file)
