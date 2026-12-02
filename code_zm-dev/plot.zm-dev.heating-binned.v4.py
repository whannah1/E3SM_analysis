#---------------------------------------------------------------------------------------------------
# ZM heating profiles (zm_T_mid_tend) binned by instantaneous zm_prec, tropical ocean (20S-20N)
# v4: 2-month LEL-tag runs - plume freezing (pfrz) x plume overshoot (ovs), plus num_cin=2 when available
#     4th column: heating difference (test - control) per bin [K/day]
# data: 121-hour instantaneous output (staggered times of day), days 5-60 (~11 snapshots per case => noisy)
# composites are on model levels (ocean only => ps ~ const, so levels ~ fixed pressure),
# and plotted against the composite-mean p_mid
#---------------------------------------------------------------------------------------------------
import os, glob, pickle, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
p5 = 'E3SM.2026-ZM-DEV-05.ne30pg2'
cases = [(s, f'{p5}.LEL.{s}') for s in ['pfrz_F','pfrz_T','pfrz_F.ovs_T','pfrz_T.ovs_T','pfrz_F.ncin_2','pfrz_T.ncin_2']]
cases = [(l,c) for l,c in cases if glob.glob(f'{scratch}/{c}/run/output.121hr.*.nc')]   # skip cases without output
pairs = [('pfrz_F','pfrz_T'), ('pfrz_F','pfrz_F.ovs_T'), ('pfrz_F.ovs_T','pfrz_T.ovs_T'),
         ('pfrz_F','pfrz_F.ncin_2'), ('pfrz_F.ncin_2','pfrz_T.ncin_2')]
pairs = [p for p in pairs if all(l in [c[0] for c in cases] for l in p)]
lat_max   = 20
t1, t2    = 5., 61.                  # skip spin-up, 2-month runs [days since start]
bins      = np.array([1, 2, 4, 8, 16, 32, 64, 128, 512])   # zm_prec bin edges [mm/d]
m2mmd     = 86400.*1e3
tmp_dir   = os.getenv('HOME')+'/E3SM_analysis/data_temp'
fig_file  = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.heating-binned.v4.png'
txt_file  = fig_file.replace('.png','.txt')
recalculate = False   # set True after cases get new output
#---------------------------------------------------------------------------------------------------
landfrac = np.nan_to_num(xr.open_dataset(glob.glob(f'{scratch}/{p5}.pfrz_F/run/{p5}.pfrz_F.elm.h0.0001-01.nc')[0])['landfrac'].values.squeeze())
def composite(case):
  fl = sorted(glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.nhours_x121.*.nc'))
  nb = len(bins)-1
  out = None
  for f in fl:
    with xr.open_dataset(f, decode_times=False) as ds:
      t = ds['time'].values; it = np.where((t >= t1) & (t < t2))[0]
      if len(it) == 0: continue
      if out is None:
        lat = ds['lat'].values
        ic  = np.where((np.abs(lat) <= lat_max) & (landfrac < 0.01))[0]
        nl  = ds.sizes['lev']
        out = dict(n=np.zeros(nb), Q=np.zeros((nb,nl)), p=np.zeros((nb,nl)), dp=np.zeros((nb,nl)),
                   pr=np.zeros(nb), nsnap=0, ncol_all=0)
      d  = ds.isel(time=it, ncol=ic)
      zp = d['zm_prec'].values*m2mmd                     # (t,c)
      Q  = d['zm_T_mid_tend'].values*86400.              # K/day (t,c,k)
      p  = d['p_mid'].values/100.                        # hPa
      dp = d['pseudo_density'].values/100.
      out['nsnap'] += len(it); out['ncol_all'] += zp.size
      ib = np.digitize(zp, bins)-1
      for b in range(nb):
        m = ib == b
        if not m.any(): continue
        out['n'][b]  += m.sum();  out['pr'][b] += zp[m].sum()
        out['Q'][b]  += Q[m].sum(0); out['p'][b] += p[m].sum(0); out['dp'][b] += dp[m].sum(0)
  for k in ['Q','p','dp']: out[k] /= np.maximum(out['n'],1)[:,None]
  out['pr'] /= np.maximum(out['n'],1)
  return out
#---------------------------------------------------------------------------------------------------
res = {}
for lab, s in cases:
  case = s
  tmp = f'{tmp_dir}/zm-dev.heating-binned.v4.{case}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); continue
  print(f'computing {lab:14s} {case}', flush=True)
  res[lab] = composite(case); pickle.dump(res[lab], open(tmp,'wb'))
#---------------------------------------------------------------------------------------------------
# shape metrics from composite profiles
#   centroid: heating-weighted mean pressure of the positive heating
#   ratio   : integral of Q over 100-500 hPa / integral over 500-1000 hPa
#   Qcol    : column-integrated heating [W/m2] (cp/g * sum Q dp) - compare with L*zm_prec
cp, g, Lv = 1004.64, 9.80616, 2.501e6
def metrics(r, b):
  Q, p, dp = r['Q'][b], r['p'][b], r['dp'][b]
  Qp = np.maximum(Q, 0)
  cen = (Qp*p*dp).sum()/max((Qp*dp).sum(), 1e-12)
  up  = (Q*dp)[(p >= 100) & (p < 500)].sum(); lo = (Q*dp)[(p >= 500) & (p <= 1000)].sum()
  qcol = cp/g*(Q/86400.*dp*100).sum()
  return cen, up/lo if lo > 0 else np.nan, qcol
labs = [c[0] for c in cases]
lines = [f'ZM heating (zm_T_mid_tend) binned by instantaneous zm_prec, 20S-20N ocean, 121-hr instantaneous, days 5-60',
         'per bin: count fraction [%] | heating centroid [hPa] | upper/lower ratio (100-500 / 500-1000 hPa) | column heating / (Lv*zm_prec)']
for lab in labs:
  r = res[lab]; lines.append(f'{lab}   (snapshots {r["nsnap"]}, ocean columns per snapshot {r["ncol_all"]//max(r["nsnap"],1)})')
  for b in range(len(bins)-1):
    if r['n'][b] < 100: continue
    cen, rat, qcol = metrics(r, b)
    lines.append(f'   {bins[b]:4.0f}-{bins[b+1]:<4.0f} mm/d  {100*r["n"][b]/r["ncol_all"]:6.2f}%   cen {cen:6.1f}   ratio {rat:5.2f}'
                 f'   Qcol/LP {qcol/(Lv*r["pr"][b]/86400.):5.2f}')
# precip-weighted all-bin composite
lines.append('\nAll raining columns (zm_prec >= 1 mm/d), heating composite weighted by occurrence:')
lines.append(f'{"":16s}{"cen [hPa]":>10s}{"ratio":>8s}{"freq [%]":>10s}{"mean zm_prec":>14s}')
allm = {}
for lab in labs:
  r = res[lab]; n = r['n']
  Q  = (r['Q']*n[:,None]).sum(0)/n.sum(); p = (r['p']*n[:,None]).sum(0)/n.sum(); dp = (r['dp']*n[:,None]).sum(0)/n.sum()
  allm[lab] = dict(Q=Q, p=p)
  rr = dict(Q=Q[None], p=p[None], dp=dp[None])
  cen, rat, _ = metrics(rr, 0)
  lines.append(f'{lab:16s}{cen:10.1f}{rat:8.2f}{100*n.sum()/r["ncol_all"]:10.2f}{(r["pr"]*n).sum()/n.sum():14.2f}')
txt = '\n'.join(lines); print(txt); open(txt_file,'w').write(txt+'\n')
#---------------------------------------------------------------------------------------------------
# figure: row per pair; columns = normalized profiles for selected bins, centroid vs bin, ratio vs bin
show_bins = [2, 3, 4]   # 4-8, 8-16, 16-32 mm/d (higher bins too sparse)
bc = np.sqrt(bins[1:]*bins[:-1])
fig, axs = plt.subplots(len(pairs), 4, figsize=(17, 3.6*len(pairs)), squeeze=False)
clr_b = ['tab:blue','tab:orange','tab:red']
for i, (a, b) in enumerate(pairs):
  ax = axs[i,0]
  for j, kb in enumerate(show_bins):
    for lab, ls in [(a,'-'),(b,'--')]:
      r = res[lab]; Q = r['Q'][kb]; dp = r['dp'][kb]
      ax.plot(Q/np.abs((Q*dp).sum())*dp.sum(), r['p'][kb], color=clr_b[j], ls=ls,
              label=f'{bins[kb]}-{bins[kb+1]} mm/d' if ls=='-' else None)
  ax.axvline(0, color='k', lw=.5); ax.set(ylim=(1000,100), xlabel='Q / column mean Q', ylabel='hPa',
                                          title=f'(solid) {a}  vs  (dashed) {b}')
  ax.legend(fontsize=8)
  for lab, ls in [(a,'-'),(b,'--')]:
    r = res[lab]; ok = r['n'] >= 100
    mt = np.array([metrics(r, k)[:2] if ok[k] else (np.nan, np.nan) for k in range(len(bc))])
    axs[i,1].plot(bc, mt[:,0], 'k', ls=ls, marker='o', label=lab)
    axs[i,2].plot(bc, mt[:,1], 'k', ls=ls, marker='o', label=lab)
  axs[i,1].set(xscale='log', xlabel='zm_prec [mm/d]', ylabel='heating centroid [hPa]'); axs[i,1].invert_yaxis(); axs[i,1].legend(fontsize=8)
  axs[i,2].set(xscale='log', xlabel='zm_prec [mm/d]', ylabel='Q(100-500) / Q(500-1000)'); axs[i,2].legend(fontsize=8)
  ax = axs[i,3]
  for j, kb in enumerate(show_bins):
    ax.plot(res[b]['Q'][kb]-res[a]['Q'][kb], res[a]['p'][kb], color=clr_b[j], label=f'{bins[kb]}-{bins[kb+1]} mm/d')
  ax.axvline(0, color='k', lw=.5); ax.set(ylim=(1000,100), xlabel='Q difference [K/day]', ylabel='hPa', title=f'{b} - {a}')
  ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(fig_file, dpi=130); print(fig_file)
