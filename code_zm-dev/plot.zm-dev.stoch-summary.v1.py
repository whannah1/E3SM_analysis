#---------------------------------------------------------------------------------------------------
# Summary of the v4 ZM stochastic convection runs (2026-ZM-DEV-04) vs. the v3 controls
#   1) mean state (global / tropical, years 2-5) from the monthly output
#   2) drift: annual global means for each year
#   3) tropical daily precip statistics (std, extremes, dry-day frequency)
# writes a text table and a figure
#---------------------------------------------------------------------------------------------------
import os, glob, numpy as np, xarray as xr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
#---------------------------------------------------------------------------------------------------
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
sct     = 'sct_T.sctmin_0.sctmax_100.scttau_21600'
v3, v4  = 'E3SM.2026-ZM-DEV-03.ne30pg2.ftm_5e-5', 'E3SM.2026-ZM-DEV-04.ne30pg2.ftm_5e-5'
cases = [ # (label, case name)
  ('CTL',          f'{v3}'),
  ('SMB',          f'{v4}.rhc0_F.smb_T'),
  ('SCT',          f'{v4}.rhc0_F.{sct}'),
  ('SMB+SCT',      f'{v4}.rhc0_F.smb_T.{sct}'),
  ('CTL rhc0',     f'{v3}.rhc0_T'),
  ('SMB rhc0',     f'{v4}.rhc0_T.smb_T'),
  ('SCT rhc0',     f'{v4}.rhc0_T.{sct}'),
  ('SMB+SCT rhc0', f'{v4}.rhc0_T.smb_T.{sct}'),
]
yr_skip   = 1        # years of spin-up excluded from climatologies
trop_lat  = 15       # tropical band for the daily precip statistics
fig_file  = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.stoch-summary.v1.png'
txt_file  = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.stoch-summary.v1.txt'
tmp_dir   = os.getenv('HOME')+'/E3SM_analysis/data_temp'
recalculate = False
#---------------------------------------------------------------------------------------------------
kgm2s_to_mmd = 86400.            # precip mass flux [kg/m2/s] -> mm/day (water density 1000)
mps_to_mmd   = 86400.*1e3        # precip in m/s -> mm/day
def precip_mmd(ds):
  x = ds['precip_total_surf_mass_flux']
  return x*(mps_to_mmd if float(x.mean())<1e-5 else kgm2s_to_mmd)
mon_vars = { # name : (function of dataset, units)
  'PRECT [mm/d]'  : lambda ds: precip_mmd(ds),
  'ZM frac'       : None,  # computed from PRECT and zm_prec below
  'ZM activity'   : lambda ds: ds['zm_activity'],
  'ZM CAPE [J/kg]': lambda ds: ds['zm_cape'],
  'PW [mm]'       : lambda ds: ds['VapWaterPath'],
  'LWP [g/m2]'    : lambda ds: ds['LiqWaterPath']*1e3,
  'IWP [g/m2]'    : lambda ds: ds['IceWaterPath']*1e3,
  'OLR [W/m2]'    : lambda ds: ds['LW_flux_up_at_model_top'],
  'SWCF [W/m2]'   : lambda ds: ds['ShortwaveCloudForcing'],
  'LWCF [W/m2]'   : lambda ds: ds['LongwaveCloudForcing'],
  'RESTOM [W/m2]' : lambda ds: ds['SW_flux_dn_at_model_top']-ds['SW_flux_up_at_model_top']-ds['LW_flux_up_at_model_top'],
  'T2m [K]'       : lambda ds: ds['T_2m'],
}
#---------------------------------------------------------------------------------------------------
def files(case, htype):
  return sorted(glob.glob(f'{scratch}/{case}/run/output.{htype}.*.nc'))
def wavg(x, w): return float((x*w).sum()/w.sum())
#---------------------------------------------------------------------------------------------------
def monthly_stats(case):
  fl = files(case, '1ma.AVERAGE.nmonths_x1')
  ds = xr.open_mfdataset(fl, combine='by_coords', decode_times=False, data_vars='minimal',
                         coords='minimal', compat='override')
  area, lat = ds['area'].isel(time=0) if 'time' in ds['area'].dims else ds['area'], ds['lat']
  if 'time' in lat.dims: lat = lat.isel(time=0)
  area, lat = area.values, lat.values
  trop = np.abs(lat)<=20
  nt = ds.sizes['time']; t0 = 12*yr_skip
  out = {'nmon':nt}
  prect = precip_mmd(ds).values
  zmp   = ds['zm_prec'].values*(mps_to_mmd if float(ds['zm_prec'].mean())<1e-5 else kgm2s_to_mmd)
  for k,f in mon_vars.items():
    if k=='ZM frac':
      g  = (prect[t0:].mean(0)*area).sum(); gz = (zmp[t0:].mean(0)*area).sum()
      tt = (prect[t0:].mean(0)*area*trop).sum(); tz = (zmp[t0:].mean(0)*area*trop).sum()
      out[k] = (gz/g, tz/tt); continue
    x = f(ds).values
    clim = x[t0:].mean(0)
    out[k] = (wavg(clim,area), wavg(clim[trop],area[trop]))
    if k in ['PRECT [mm/d]','RESTOM [W/m2]','PW [mm]','T2m [K]']:
      out['annual '+k] = [wavg(x[12*y:12*y+12].mean(0),area) for y in range(nt//12)]
  return out
#---------------------------------------------------------------------------------------------------
def daily_stats(case):
  fl = files(case, '1da.AVERAGE.ndays_x1')
  d0 = xr.open_dataset(fl[0], decode_times=False)
  lat, area = d0['lat'].values, d0['area'].values
  idx = np.where(np.abs(lat)<=trop_lat)[0]
  pr = []
  for f in fl:
    with xr.open_dataset(f, decode_times=False) as ds:
      pr.append(precip_mmd(ds).isel(ncol=idx).values)
  pr = np.concatenate(pr, 0)[365*yr_skip:]
  w  = area[idx]
  std_t   = pr.std(0)                                  # temporal std at each column
  anom    = pr - pr.mean(0)
  # sub-monthly variability: remove a 31-day running mean
  k = 31; ker = np.ones(k)/k
  lowf = np.apply_along_axis(lambda s: np.convolve(s, ker, mode='same'), 0, pr)
  hf   = (pr - lowf)[k:-k]
  wfull = np.broadcast_to(w, pr.shape)
  # area-weighted percentiles over all tropical points and days
  def wpct(x, ww, q):
    o = np.argsort(x, axis=None); xs = x.ravel()[o]; cw = np.cumsum(ww.ravel()[o]); cw /= cw[-1]
    return [float(np.interp(qq/100., cw, xs)) for qq in q]
  p99, p999 = wpct(pr, wfull, [99, 99.9])
  out = {
    'trop PRECT [mm/d]'  : wavg(pr.mean(0), w),
    'daily std [mm/d]'   : wavg(std_t, w),
    'sub-mon std [mm/d]' : wavg(hf.std(0), w),
    'p99 [mm/d]'         : p99,
    'p99.9 [mm/d]'       : p999,
    'dry days <1mm [%]'  : 100*wavg((pr<1).mean(0), w),
    'lag1 autocorr'      : wavg((anom[1:]*anom[:-1]).mean(0)/np.maximum(anom.var(0),1e-12), w),
  }
  # histogram of daily precip (log bins) for the figure
  bins = np.logspace(-1, np.log10(500), 41)
  h, _ = np.histogram(pr, bins=bins, weights=wfull)
  out['hist'] = (bins, h/wfull.sum())
  return out
#---------------------------------------------------------------------------------------------------
import pickle
res = {}
for lab, case in cases:
  tmp = f'{tmp_dir}/zm-dev.stoch-summary.v1.{case}.pkl'
  if os.path.exists(tmp) and not recalculate:
    res[lab] = pickle.load(open(tmp,'rb')); print(f'loaded   {lab}'); continue
  print(f'computing {lab:14s} {case}', flush=True)
  r = monthly_stats(case); r.update(daily_stats(case))
  pickle.dump(r, open(tmp,'wb')); res[lab] = r
#---------------------------------------------------------------------------------------------------
# text table
labs = [c[0] for c in cases]
lines = []
hdr = f'{"":20s}' + ''.join(f'{l:>14s}' for l in labs)
lines.append(f'Climatology years {yr_skip+1}-5. Mean-state entries are "global / 20S-20N".')
lines.append(hdr)
for k in mon_vars:
  lines.append(f'{k:20s}' + ''.join(f'{res[l][k][0]:7.3g}/{res[l][k][1]:<6.3g}' for l in labs))
lines.append('')
lines.append(f'Daily precip, {trop_lat}S-{trop_lat}N, years {yr_skip+1}-5')
lines.append(hdr)
for k in ['trop PRECT [mm/d]','daily std [mm/d]','sub-mon std [mm/d]','p99 [mm/d]','p99.9 [mm/d]','dry days <1mm [%]','lag1 autocorr']:
  lines.append(f'{k:20s}' + ''.join(f'{res[l][k]:14.4g}' for l in labs))
lines.append('')
lines.append('Annual global means by year (drift check)')
for k in ['PRECT [mm/d]','RESTOM [W/m2]','PW [mm]','T2m [K]']:
  lines.append(k)
  for l in labs: lines.append(f'  {l:16s}' + ' '.join(f'{v:8.4g}' for v in res[l]['annual '+k]))
txt = '\n'.join(lines); print(txt); open(txt_file,'w').write(txt+'\n')
#---------------------------------------------------------------------------------------------------
# figure: (a) daily precip PDF, (b) daily std & p99 relative to control, (c) annual precip, (d) annual RESTOM
clr = ['k','tab:blue','tab:orange','tab:green']
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
for i,l in enumerate(labs):
  c, ls = clr[i%4], ('-' if i<4 else '--')
  b, h = res[l]['hist']; bc = np.sqrt(b[1:]*b[:-1])
  axs[0,0].plot(bc, h, color=c, ls=ls, label=l)
  yrs = np.arange(1, len(res[l]['annual PRECT [mm/d]'])+1)
  axs[1,0].plot(yrs, res[l]['annual PRECT [mm/d]'], color=c, ls=ls, marker='o', ms=3)
  axs[1,1].plot(yrs, res[l]['annual RESTOM [W/m2]'], color=c, ls=ls, marker='o', ms=3)
axs[0,0].set(xscale='log', yscale='log', xlabel='daily precip [mm/d]', ylabel='area-weighted frequency',
             title=f'(a) daily precip PDF, {trop_lat}S-{trop_lat}N'); axs[0,0].legend(fontsize=7, ncol=2)
mets = ['daily std [mm/d]','sub-mon std [mm/d]','p99 [mm/d]','p99.9 [mm/d]']
x = np.arange(len(mets)); wbar = 0.8/len(labs)
for i,l in enumerate(labs):
  base = res['CTL rhc0' if i>=4 else 'CTL']
  rel = [100*(res[l][m]/base[m]-1) for m in mets]
  axs[0,1].bar(x+(i-len(labs)/2+0.5)*wbar, rel, wbar, color=clr[i%4], hatch=('//' if i>=4 else None),
               edgecolor='w' if i<4 else 'k', label=l)
axs[0,1].axhline(0, color='k', lw=0.5)
axs[0,1].set_xticks(x); axs[0,1].set_xticklabels([m.split(' [')[0] for m in mets])
axs[0,1].set(ylabel='% change vs matching control', title='(b) tropical daily precip variability')
axs[1,0].set(xlabel='year', ylabel='mm/d', title='(c) global mean precip')
axs[1,1].set(xlabel='year', ylabel='W/m2', title='(d) global mean net TOA flux')
fig.tight_layout(); fig.savefig(fig_file, dpi=150); print(f'\n{fig_file}')
