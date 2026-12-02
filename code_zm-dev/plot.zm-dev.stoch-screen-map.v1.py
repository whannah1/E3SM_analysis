#---------------------------------------------------------------------------------------------------
# spatial distribution of precip (days 6-30 of month 1) for the chosen trigger-only stochastic
# screening case (sctmax=400, tau=1800) vs the v3 rhc0 control; SCT 0-100 shown as a reference
#---------------------------------------------------------------------------------------------------
import numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
v3, v4  = 'E3SM.2026-ZM-DEV-03.ne30pg2.ftm_5e-5', 'E3SM.2026-ZM-DEV-04.ne30pg2'
cases = [('CTL rhc0 (v3)',    f'{v3}.rhc0_T'),
         ('SCT 0-100',        f'{v4}.ftm_5e-5.rhc0_T.sct_T.sctmin_0.sctmax_100.scttau_21600'),
         ('max 400 tau 1800', f'{v4}.SCR.ftm_5e-5.rhc0_T.tau_1800.sct_T.sctmin_0.sctmax_400.scttau_21600.sctc_F')]
fig_file = '/ccs/home/hannah6/E3SM_analysis/figs_zm-dev/zm-dev.stoch-screen-map.v1.png'
d1, d2, m2mmd = 5, 30, 86400.*1e3
dat = {}
for lab, c in cases:
  ds = xr.open_dataset(f'{scratch}/{c}/run/output.1da.AVERAGE.ndays_x1.0001-01-01-00000.nc',
                       decode_times=False).isel(time=slice(d1, d2))
  dat[lab] = dict(pr=(ds['precip_total_surf_mass_flux']*m2mmd).mean('time').values,
                  zm=(ds['zm_prec']*m2mmd).mean('time').values)
  lat, lon, area = ds['lat'].values, ds['lon'].values, ds['area'].values
lon = np.where(lon > 180, lon-360, lon)
ctl = dat['CTL rhc0 (v3)']
def stats(a, b, m):
  w = area[m]; da = a[m]-(a[m]*w).sum()/w.sum(); db = b[m]-(b[m]*w).sum()/w.sum()
  r = (da*db*w).sum()/np.sqrt((da**2*w).sum()*(db**2*w).sum())
  rmse = np.sqrt(((a[m]-b[m])**2*w).sum()/w.sum())
  return r, rmse
trop, glob_ = np.abs(lat) <= 30, np.ones_like(lat, bool)
print(f'{"":18s}{"r glob":>8s}{"rmse glob":>10s}{"r 30S-30N":>10s}{"rmse 30S-30N":>13s}{"ZMfrac r":>10s}')
for lab in list(dat)[1:]:
  rg, eg = stats(dat[lab]['pr'], ctl['pr'], glob_); rt, et = stats(dat[lab]['pr'], ctl['pr'], trop)
  fz = lambda d: d['zm']/np.maximum(d['pr'], 0.1)
  rz, _ = stats(fz(dat[lab]), fz(ctl), trop)
  print(f'{lab:18s}{rg:8.3f}{eg:10.2f}{rt:10.3f}{et:13.2f}{rz:10.3f}')
#---------------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(15, 10)); levs = [0,.5,1,2,4,6,8,10,13,16,20,25]
dlev = np.array([-8,-6,-4,-2,-1,1,2,4,6,8])
kw = dict(s=1.5, marker='s', linewidths=0)
for i, lab in enumerate(dat):
  ax = fig.add_subplot(3, 3, 1+3*i)
  sc = ax.scatter(lon, lat, c=dat[lab]['pr'], cmap='viridis', norm=matplotlib.colors.BoundaryNorm(levs, 256), **kw)
  ax.set(title=f'{lab}: PRECT [mm/d]', ylim=(-60, 60)); plt.colorbar(sc, ax=ax, shrink=.8)
  ax = fig.add_subplot(3, 3, 2+3*i)
  f = dat[lab]['zm']/np.maximum(dat[lab]['pr'], 0.1)
  sc = ax.scatter(lon, lat, c=f, cmap='magma_r', vmin=0, vmax=1, **kw)
  ax.set(title=f'{lab}: ZM / total precip', ylim=(-60, 60)); plt.colorbar(sc, ax=ax, shrink=.8)
  if i > 0:
    ax = fig.add_subplot(3, 3, 3+3*i)
    sc = ax.scatter(lon, lat, c=dat[lab]['pr']-ctl['pr'], cmap='BrBG',
                    norm=matplotlib.colors.BoundaryNorm(dlev, 256, extend='both'), **kw)
    ax.set(title=f'{lab} - CTL: PRECT [mm/d]', ylim=(-60, 60)); plt.colorbar(sc, ax=ax, shrink=.8)
# zonal mean
ax = fig.add_subplot(3, 3, 3); bins = np.arange(-90, 91, 3); bc = .5*(bins[1:]+bins[:-1])
idx = np.digitize(lat, bins)-1
for lab, c in zip(dat, ['k', 'tab:blue', 'tab:red']):
  zmn = [np.average(dat[lab]['pr'][idx == k], weights=area[idx == k]) for k in range(len(bc))]
  ax.plot(bc, zmn, color=c, label=lab)
ax.set(xlim=(-60, 60), title='zonal mean PRECT [mm/d]', xlabel='lat'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(fig_file, dpi=130); print(fig_file)
