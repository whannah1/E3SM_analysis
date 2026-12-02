#---------------------------------------------------------------------------------------------------
# latitude-height zonal mean of the total ZM heating tendency (zm_T_mid_tend), monthly mean output
# v2: 2-month LEL-tag runs - plume freezing (pfrz) x plume overshoot (ovs), plus num_cin=2 when available
#   top row   : each case (shared color scale)
#   bottom row: differences listed in diff_pairs (shared color scale)
#---------------------------------------------------------------------------------------------------
import os, glob, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
pre = 'E3SM.2026-ZM-DEV-05.ne30pg2.LEL'
cases = [(s, f'{pre}.{s}') for s in ['pfrz_F','pfrz_T','pfrz_F.ovs_T','pfrz_T.ovs_T','pfrz_F.ncin_2','pfrz_T.ncin_2']]
cases = [(l,c) for l,c in cases if glob.glob(f'{scratch}/{c}/run/output.1ma.*.nc')]   # skip cases without output
diff_pairs = [('pfrz_T','pfrz_F'), ('pfrz_F.ovs_T','pfrz_F'), ('pfrz_T.ovs_T','pfrz_F.ovs_T'),
              ('pfrz_F.ncin_2','pfrz_F'), ('pfrz_T.ncin_2','pfrz_F.ncin_2')]
diff_pairs = [p for p in diff_pairs if all(l in [c[0] for c in cases] for l in p)]
var, fac, units = 'zm_T_mid_tend', 86400., 'K/day'
dlat, z_top, lat_lim = 2., 18., 40.
fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.zonal-mean-2D.v2.png'
#---------------------------------------------------------------------------------------------------
lat_edges = np.arange(-90, 90+dlat, dlat); lat_c = 0.5*(lat_edges[1:]+lat_edges[:-1])
def zonal_mean(x, lat, area):
  # x (ncol,lev) -> (nlat,lev), area weighted
  ib = np.clip(np.digitize(lat, lat_edges)-1, 0, len(lat_c)-1)
  w  = np.bincount(ib, weights=area, minlength=len(lat_c))
  return np.stack([np.bincount(ib, weights=area*x[:,k], minlength=len(lat_c))/w for k in range(x.shape[1])], 1)
res, nmon = {}, {}
for lab, case in cases:
  fl = sorted(f for f in glob.glob(f'{scratch}/{case}/run/output.1ma.*.nc') if 'rhist' not in f)[:2]   # first 2 months (2x2 cases extended to 5 yr)
  ds = xr.open_mfdataset(fl, combine='nested', concat_dim='time', decode_times=False,
                         data_vars='minimal', coords='minimal', compat='override')
  lat, area = ds['lat'].values, ds['area'].values
  res[lab] = dict(z=zonal_mean(ds['z_mid'].mean('time').values/1e3, lat, area),
                  q=zonal_mean(ds[var].mean('time').values, lat, area)*fac)
  nmon[lab] = len(fl); print(f'{lab:16s} {len(fl)} months')
#---------------------------------------------------------------------------------------------------
labs = [c[0] for c in cases]
ncol = max(len(labs), len(diff_pairs))
fig, axs = plt.subplots(2, ncol, figsize=(4.2*ncol, 8), squeeze=False, gridspec_kw=dict(hspace=0.45, wspace=0.3))
Z = res[labs[0]]['z']; X = np.broadcast_to(lat_c[:,None], Z.shape)
inwin = (np.abs(X) <= lat_lim) & (Z <= z_top) & (Z >= 1.)   # color limits ignore the near-surface cooling spike
vmax = np.nanpercentile(np.abs(np.concatenate([res[l]['q'][inwin] for l in labs])), 99.5)
lev = np.linspace(-vmax, vmax, 23)
for j, lab in enumerate(labs):
  ax = axs[0,j]
  cf = ax.contourf(X, res[lab]['z'], res[lab]['q'], levels=lev, cmap='RdBu_r', extend='both')
  ax.set(ylim=(0, z_top), xlim=(-lat_lim, lat_lim), title=f'{lab}  ({nmon[lab]} mo)', ylabel='height [km]')
fig.colorbar(cf, ax=axs[0,:len(labs)].tolist(), label=f'{var} [{units}]', shrink=0.9)
if diff_pairs:
  dfs  = [res[a]['q']-res[b]['q'] for a,b in diff_pairs]
  dmax = np.nanpercentile(np.abs(np.concatenate([d[inwin] for d in dfs])), 99.5)
  dlev = np.linspace(-dmax, dmax, 21)
  for j, ((a,b), d) in enumerate(zip(diff_pairs, dfs)):
    ax = axs[1,j]
    cf = ax.contourf(X, Z, d, levels=dlev, cmap='RdBu_r', extend='both')
    ax.contour(X, Z, res[b]['q'], levels=[0.5, 1, 2], colors='k', linewidths=0.6)   # reference case field
    ax.set(ylim=(0, z_top), xlim=(-lat_lim, lat_lim), title=f'{a}\n- {b}', ylabel='height [km]')
  fig.colorbar(cf, ax=axs[1,:len(diff_pairs)].tolist(), label=f'difference [{units}]', shrink=0.9)
for ax in axs.flat:
  if not ax.has_data(): ax.set_visible(False)
for ax in axs[-1]: ax.set_xlabel('latitude')
fig.suptitle(f'zonal mean ZM heating ({var}), monthly means, all longitudes '
             f'(black contours in diffs: 0.5, 1, 2 K/day of the reference case)', fontsize=10)
fig.savefig(fig_file, dpi=120, bbox_inches='tight'); print(fig_file)
