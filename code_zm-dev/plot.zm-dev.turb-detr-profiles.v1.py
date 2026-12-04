#---------------------------------------------------------------------------------------------------
# DEV-08: does turbulent detrainment (frac_turb_detr) shift the profiles of ZM heating / moistening,
# updraft mass flux and detrainment?  Tropical ocean (20S-20N), 121-hour instantaneous output.
#   columns 1-3: composites over ZM-active points binned by instantaneous zm_prec
#   column  4  : unconditional mean over all tropical-ocean points (= climatological ZM profile)
#   fig 1 (.abs.png) : profiles for every case
#   fig 2 (.diff.png): case - control
# Composites are on model levels (ocean only => ps ~ const) and plotted against the mean p_mid.
# Runs use unmodified master: turbulent detrainment is not output separately (total zm_detr_up only).
#---------------------------------------------------------------------------------------------------
import os, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
v8 = 'E3SM.2026-ZM-DEV-08.ne30pg2'
cases = [('control',        f'{v8}'),
         ('ftd=1e-5',       f'{v8}.ftd_1e-5'),
         ('ftd=5e-5',       f'{v8}.ftd_5e-5'),
         ('ftd=1e-4',       f'{v8}.ftd_0.0001'),
         ('fte=ftd=1e-4',   f'{v8}.fte_0.0001.ftd_0.0001')]
clr = {'control':'C0','ftd=1e-5':'C1','ftd=5e-5':'C2','ftd=1e-4':'C3','fte=ftd=1e-4':'C4'}   # same order/colors as cldtop-vs-prc.v2
lat_max  = 20
t1       = 60.                                   # skip spin-up [days since start]
bins     = [(2,8), (8,32), (32,1e4)]             # zm_prec bins [mm/d]
m2mmd    = 86400.*1e3
s2d      = 86400.
# (name, label, scale, list of fields summed)
vars_out = [('heat', 'ZM heating [K/d]',              s2d,     ['zm_T_mid_tend']),
#            ('moist','ZM moistening [g/kg/d]',        s2d*1e3, ['zm_qv_tend']),   # dropped from plot
#            ('mflx', 'updraft mass flux [kg/m2/s]',   1.,      ['zm_mflx_up']),   # dropped from plot
            ('detr', 'updraft detr. total [1/d]',     s2d,     ['zm_detr_up']),
            ('dcnd', 'detrained qc+qi [g/kg/d]',      s2d*1e3, ['zm_detr_qc','zm_detr_qi'])]
tmp_dir  = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_head = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.turb-detr-profiles.v1'
recalculate = False
#---------------------------------------------------------------------------------------------------
def get_landfrac(case):
  f = sorted(glob.glob(f'{scratch}/{case}/run/{case}.elm.h0.*.nc'))[0]
  return np.nan_to_num(xr.open_dataset(f)['landfrac'].values.squeeze())

def composite(case, landfrac):
  fl = [f for f in sorted(glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.nhours_x121.*.nc')) if 'rhist' not in f]
  nb = len(bins)+1                                       # last "bin" = all points
  out = None
  for f in fl:
    with xr.open_dataset(f, decode_times=False) as ds:
      it = np.where(ds['time'].values >= t1)[0]
      if len(it)==0: continue
      if out is None:
        ic = np.where((np.abs(ds['lat'].values) <= lat_max) & (landfrac < 0.01))[0]
        nl = ds.sizes['lev']
        out = dict(n=np.zeros(nb), p=np.zeros((nb,nl)), **{v[0]:np.zeros((nb,nl)) for v in vars_out})
      d = ds.isel(time=it, ncol=ic)
      prec = d['zm_prec'].values*m2mmd                   # [t,c]
      p    = d['p_mid'].transpose('time','ncol','lev').values
      fld  = {}
      for name,_,scale,flds in vars_out:
        x = 0.
        for fn in flds:
          x = x + (d[fn].transpose('time','ncol','lev').values if fn in d else 0.)
        fld[name] = np.broadcast_to(np.asarray(x)*scale, p.shape) if np.ndim(x)==0 else x*scale
    masks = [(prec>=lo)&(prec<hi) for lo,hi in bins] + [np.ones_like(prec,dtype=bool)]
    for b,m in enumerate(masks):
      out['n'][b] += m.sum()
      out['p'][b] += p[m].sum(axis=0)
      for name in fld: out[name][b] += fld[name][m].sum(axis=0)
  for b in range(nb):
    if out['n'][b]>0:
      for k in out:
        if k!='n': out[k][b] /= out['n'][b]
  return out
#---------------------------------------------------------------------------------------------------
os.makedirs(tmp_dir, exist_ok=True)
landfrac = get_landfrac(cases[0][1])
data = {}
for lab,case in cases:
  tf = f'{tmp_dir}/turb-detr-profiles.v1.{case}.pkl'
  if recalculate or not os.path.exists(tf):
    if not glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.*.nc'): print(f'skip {lab}: no output'); continue
    data[lab] = composite(case, landfrac); pickle.dump(data[lab], open(tf,'wb'))
  else:
    data[lab] = pickle.load(open(tf,'rb'))
  print(f'{lab:>14}  n per bin: {data[lab]["n"].astype(int)}')
#---------------------------------------------------------------------------------------------------
col_titles = [f'{lo:g}-{hi:g} mm/d' if hi<1e3 else f'>{lo:g} mm/d' for lo,hi in bins] + ['all points (mean)']
nr, nc = len(vars_out), len(bins)+1
for kind in ['abs','diff']:
  fig, axs = plt.subplots(nr, nc, figsize=(3.2*nc, 2.9*nr), sharey=True)
  for r,(name,vlab,_,_) in enumerate(vars_out):
    for c in range(nc):
      ax = axs[r,c]
      for lab in data:
        if kind=='diff' and lab=='control': continue
        if kind=='diff' and 'control' not in data: continue
        y = data[lab]['p'][c]/1e2
        x = data[lab][name][c] - (data['control'][name][c] if kind=='diff' else 0.)
        k = y < 990.                      # drop the lowest level (surface-layer spike in heating/moistening)
        ax.plot(x[k], y[k], color=clr[lab], lw=1.5, label=lab)
      ax.axvline(0, color='gray', lw=0.5)
      ax.set_ylim(1000, 100)
      if r==0:    ax.set_title(col_titles[c], fontsize=10)
      if c==0:    ax.set_ylabel('p [hPa]')
      if c==nc-1: ax.text(1.03, 0.5, vlab+(' (diff)' if kind=='diff' else ''), transform=ax.transAxes, rotation=270, va='center', fontsize=9)
  axs[0,0].legend(fontsize=7, loc='upper right')
  fig.tight_layout()
  fig.savefig(f'{fig_head}.{kind}.png', dpi=120); plt.close(fig)
  print(f'wrote {fig_head}.{kind}.png')
#---------------------------------------------------------------------------------------------------
