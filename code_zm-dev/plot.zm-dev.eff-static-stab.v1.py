#---------------------------------------------------------------------------------------------------
# Effective static stability (O'Gorman 2011, JAS 68, 75-90) for the ZM plume-freezing runs vs ERA5
#
#   S_eff(p) = S_d(p) - lambda * S_m(p)
#     S_d    = -(T/theta) dtheta/dp           = kappa*T/p - dT/dp            (dry static stability)
#     S_m    = -(T/theta) dtheta/dp |theta_e* = kappa*T/p - dT/dp|moist      (along the moist adiabat
#                                                                            through the local T,p)
#     lambda = sum( w'^2 ; w' < 0 ) / sum( w'^2 )    (up-down asymmetry of omega at 500 hPa)
#   lambda = 0.5 for symmetric omega; larger = narrow strong updrafts and broad weak subsidence.
#   S_eff is the stability a moist eddy "feels": latent heating removes the stability only in the
#   ascending part. For equatorial waves, lower S_eff -> lower equivalent depth / slower phase speed.
#
# choices made here (all in the settings block):
#   - omega' = daily-mean omega500 minus each point's mean + 3 seasonal harmonics
#   - lambda from zonal+time sums in latitude bins (O'Gorman's statistic); also a per-point map
#   - S_d, S_m from the zonal-mean, time-mean temperature profile in each latitude bin
#   - ERA5 daily omega remapped 0.25 deg -> ne30pg2 (conservative, existing map file) before lambda
#   - pseudo-adiabatic S_m (liquid only, no condensate heat capacity)
#
# figures: figs_zm-dev/eff-static-stab.v1.lines.png  (lambda(lat), tropical profiles, S_eff/S_d(lat))
#          figs_zm-dev/eff-static-stab.v1.lambda-map.png
# usage:   micromamba run -n ux_env python plot.zm-dev.eff-static-stab.v1.py
#---------------------------------------------------------------------------------------------------
import os, glob, numpy as np, xarray as xr, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
#---------------------------------------------------------------------------------------------------
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
era5_ta = '/lustre/orion/cli115/world-shared/diagnostics/observations/Atm/time-series/ERA5/ta_197901_201912.nc'
era5_w  = '/lustre/orion/cli115/proj-shared/hannah6/obs_data/ERA5/daily/ERA5.omega500.daily.*.nc'
era5_yr = (2001, 2010)
era5_map = '/lustre/orion/cli115/proj-shared/hannah6/files_map/map_721x1440_to_ne30pg2_traave.nc'
fig_dir = os.path.expanduser('~/E3SM_analysis/figs_zm-dev')
cache_dir = os.path.expanduser('~/E3SM_analysis/data_zm-dev')

# case, label, color, linestyle  (color = freezing on/off, linestyle = LEL cap vs overshoot 0.75)
cases = [
  ('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_F',                   'LEL pfrz_F',        '#2a78d6', '-'),
  ('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_T',                   'LEL pfrz_T',        '#eb6834', '-'),
  ('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_F.ovs_T.ovsf_0.75',   'ovsf 0.75 pfrz_F',  '#2a78d6', '--'),
  ('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_T.ovs_T.ovsf_0.75',   'ovsf 0.75 pfrz_T',  '#eb6834', '--'),
  # ('E3SM.2026-ZM-DEV-06.ne30pg2.MICRO.mp_T',                 'MICRO',             '#1baf7a', '-'),
]
skip_first_year = True        # spin-up
lat_max  = 30
dlat     = 2.0                # latitude bin width for zonal statistics
trop_lat = 10                 # tropical band for the profile panel
lt_p     = (850e2, 400e2)     # pressure range for the S_eff/S_d latitude panel
n_harm   = 3                  # seasonal harmonics removed from omega
plev = np.array([1000,975,950,925,900,875,850,825,800,775,750,700,650,600,550,500,450,400,
                 350,300,250,225,200,175,150,125,100],dtype=float)*1e2   # ERA5 levels [Pa]
recompute = False
kw_lat   = 15                 # Kelvin analysis band
kw_dlon, kw_dlat = 2.5, 2.5   # regular grid that ne30pg2 omega' is box-averaged to before the Kelvin filter
#---------------------------------------------------------------------------------------------------
Rd, Rv, cp, Lv, P0 = 287.04, 461.5, 1004.64, 2.501e6, 1e5
kappa, eps = Rd/cp, Rd/Rv
lat_edges = np.arange(-lat_max, lat_max+dlat/2, dlat)
lat_ctr   = 0.5*(lat_edges[1:] + lat_edges[:-1])
nbin      = len(lat_ctr)
#---------------------------------------------------------------------------------------------------
def esat(T):                                       # Bolton (1980) saturation vapor pressure over water [Pa]
  return 611.2*np.exp(17.67*(T-273.15)/(T-29.65))
def stabilities(T, p):
  """S_d, S_m [K/Pa] on the plev axis (last axis) from temperature T(..., plev)"""
  dTdp = np.gradient(T, p, axis=-1)
  rs   = eps*esat(T)/(p - esat(T))
  dTdp_m = (Rd*T + Lv*rs) / (p*(cp + Lv**2*rs*eps/(Rd*T**2)))   # pseudo-adiabatic dT/dp
  Sd = kappa*T/p - dTdp
  Sm = kappa*T/p - dTdp_m
  return Sd, Sm
def remove_seasonal(w, tday):
  """remove mean + n_harm annual harmonics at each point; w(time, npts)"""
  ph = 2*np.pi*tday/365.25
  X  = np.column_stack([np.ones_like(ph)] + [f(k*ph) for k in range(1,n_harm+1) for f in (np.cos,np.sin)])
  coef, *_ = np.linalg.lstsq(X, w, rcond=None)
  return w - X @ coef
def lam_stats(wp, lat):
  """zonal+time lambda per latitude bin, and per-point lambda; wp(time, npts) = omega anomaly"""
  w2  = wp**2
  up2 = np.where(wp < 0, w2, 0.)
  s_all, s_up = w2.sum(0), up2.sum(0)
  ib = np.digitize(lat, lat_edges) - 1
  lam_bin = np.full(nbin, np.nan)
  for b in range(nbin):
    m = ib == b
    if m.any(): lam_bin[b] = s_up[m].sum()/s_all[m].sum()
  return lam_bin, s_up/s_all
def bin_mean(x, lat):
  """mean over points in each latitude bin; x(npts, ...)"""
  ib = np.digitize(lat, lat_edges) - 1
  return np.stack([np.nanmean(x[ib == b], axis=0) for b in range(nbin)])
def to_grid(wp, lat, lon):
  """box-average omega'(time, npts) to a regular kw_dlat x kw_dlon grid in |lat| <= kw_lat"""
  ye, xe = np.arange(-kw_lat, kw_lat+1e-6, kw_dlat), np.arange(0, 360+1e-6, kw_dlon)
  m  = np.abs(lat) < kw_lat
  iy, ix = np.digitize(lat[m], ye)-1, np.digitize(lon[m] % 360, xe)-1
  cell = iy*(len(xe)-1) + ix; ncell = (len(ye)-1)*(len(xe)-1)
  cnt = np.bincount(cell, minlength=ncell).astype(float)
  out = np.stack([np.bincount(cell, weights=w, minlength=ncell) for w in wp[:, m]]) / cnt
  return out.reshape(wp.shape[0], len(ye)-1, len(xe)-1)
def kelvin_filter(x, kmin=1, kmax=14, pmin=2.5, pmax=30., hmin=8., hmax=90.):
  """Wheeler-Kiladis (1999) Kelvin window; x(time [daily], lat, lon), periodic in lon"""
  g, a = 9.81, 6.371e6
  nt, nx = x.shape[0], x.shape[-1]
  NU, K = np.meshgrid(np.fft.fftfreq(nt, d=1.), np.fft.fftfreq(nx, d=1./nx), indexing='ij')
  kk, ff = np.abs(K), np.abs(NU)
  fc = lambda h: kk*np.sqrt(g*h)*86400/(2*np.pi*a)
  m = (NU*K < 0) & (kk >= kmin) & (kk <= kmax) & (ff >= 1/pmax) & (ff <= 1/pmin) & (ff >= fc(hmin)) & (ff <= fc(hmax))
  return np.real(np.fft.ifft2(np.fft.fft2(x, axes=(0,-1))*m[:,None,:], axes=(0,-1)))
def lam_grid(w):
  """lambda per latitude row of a gridded omega'(time, lat, lon)"""
  w2 = w**2
  return np.where(w < 0, w2, 0.).sum((0,2)) / w2.sum((0,2))
#---------------------------------------------------------------------------------------------------
def interp_cols(T, pm, plev):
  """interpolate T(ncol, lev) from p_mid(ncol, lev) to plev, in log p; NaN below the surface"""
  lp, out = np.log(plev), np.full((T.shape[0], len(plev)), np.nan)
  for i in range(T.shape[0]):
    out[i] = np.interp(lp, np.log(pm[i]), T[i], left=np.nan, right=np.nan)
  return out
def model_data(case):
  run = f'{scratch}/{case}/run'
  # monthly 3D temperature -> time-mean profile per column on plev
  fm = sorted(f for f in glob.glob(f'{run}/output.1ma.AVERAGE.*.nc') if 'rhist' not in f)
  if skip_first_year: fm = [f for f in fm if '.0001-' not in f]
  T = pm = None
  for f in fm:
    with xr.open_dataset(f, decode_times=False) as ds:
      t, p = ds['T_mid'].values[0], ds['p_mid'].values[0]
      lat, lon = ds['lat'].values, ds['lon'].values
    T, pm = (t, p) if T is None else (T + t, pm + p)
  T, pm = T/len(fm), pm/len(fm)
  Tp = interp_cols(T, pm, plev)
  # daily omega500
  fd = sorted(f for f in glob.glob(f'{run}/output.1da.AVERAGE.*.nc') if 'rhist' not in f)
  ds = xr.open_mfdataset(fd, combine='nested', concat_dim='time', decode_times=False,
                         data_vars='minimal', coords='minimal', compat='override')
  tday = ds['time'].values
  keep = tday >= (365. if skip_first_year else 0.)
  ilat = np.where(np.abs(lat) <= lat_max)[0]
  w = ds['omega_at_500hPa'].isel(time=np.where(keep)[0], ncol=ilat).values.astype(np.float64)
  w = np.where(np.abs(w) > 1e30, np.nan, w)
  ok = np.isfinite(w).all(0)
  wp = remove_seasonal(w[:, ok], tday[keep])
  lam_bin, lam_pt = lam_stats(wp, lat[ilat][ok])
  return dict(lam_bin=lam_bin, lam_pt=lam_pt, lat_pt=lat[ilat][ok], lon_pt=lon[ilat][ok],
              wgrid=to_grid(wp, lat[ilat][ok], lon[ilat][ok]).astype(np.float32),
              T_bin=bin_mean(Tp, lat), ndays=int(keep.sum()), nmon=len(fm))
#---------------------------------------------------------------------------------------------------
def era5_data():
  # temperature: monthly ERA5 (E3SM diags time series), zonal + time mean
  def era5_T():
    with xr.open_dataset(era5_ta) as ds:
      ds = ds.sortby('lat').sel(time=slice(f'{era5_yr[0]}-01-01', f'{era5_yr[1]}-12-31'),
                                lat=slice(-lat_max-dlat, lat_max+dlat), plev=plev)
      Tz = ds['ta'].mean(('time','lon')).load()
    return dict(T_bin=bin_mean(Tz.values.T, Tz['lat'].values))   # (nbin, plev)
  T_bin = cached('ERA5_T', era5_T)['T_bin']
  # daily omega500, coarsened to 1 deg
  fl = sorted(glob.glob(era5_w))
  fl = [f for f in fl if era5_yr[0] <= int(f.split('.')[-2]) <= era5_yr[1]]
  dlog = os.path.expanduser('~/E3SM_analysis/code_zm-dev/get_era5.omega500.daily.log')
  if os.path.isfile(dlog):                                 # only use files the downloader finished
    done = open(dlog).read()
    fl = [f for f in fl if f'done: {f}' in done or f'exists: {f}' in done]
  if not fl: return dict(T_bin=T_bin, lam_bin=np.full(nbin,np.nan), lam_pt=None, nyr=0)
  # remap 0.25 deg (regional band) -> ne30pg2 with the global map file; normalize by valid source weight
  import scipy.sparse as sp
  with xr.open_dataset(era5_map) as m:
    S, row, col = m['S'].values, m['row'].values-1, m['col'].values-1
    lat_b, lon_b = m['yc_b'].values, m['xc_b'].values
    nlon, nlat = m['src_grid_dims'].values                 # src is (lat=721 N->S, lon=1440 from 0E)
  ws, tt = [], []
  for f in fl:
    try: d = xr.open_dataset(f)
    except OSError: print(f'  skipping unreadable (still downloading?): {f}'); continue
    with d:
      v = [n for n in d.data_vars if n in ('w','vertical_velocity')][0]
      tdim = [n for n in d[v].dims if 'time' in n][0]
      da = d[v].squeeze(drop=True)
      da = da.assign_coords(longitude=da['longitude'] % 360).sortby('longitude').sortby('latitude', ascending=False)
      la, lo = da['latitude'].values, da['longitude'].values
      j0 = int(round((90. - la[0])/0.25))                  # global row of first band row
      assert np.allclose(lo, np.arange(nlon)*0.25) and len(la) == da.sizes['latitude']
      x = da.values.reshape(da.sizes[tdim], -1).astype(np.float64)    # (time, band points)
      tt.append((da[tdim].values - np.datetime64(f'{era5_yr[0]}-01-01')) / np.timedelta64(1,'D'))
    if not ws:   # build band-restricted sparse map once
      c0, c1 = j0*nlon, (j0 + len(la))*nlon
      k = (col >= c0) & (col < c1)
      M = sp.csr_matrix((S[k], (row[k], col[k]-c0)), shape=(len(lat_b), c1-c0))
      cover = M @ np.ones(c1-c0)
      ok_b = (cover > 0.999) & (np.abs(lat_b) <= lat_max)  # destination cells fully inside the band
    valid = np.isfinite(x)
    num = (M @ np.where(valid, x, 0.).T).T
    den = (M @ valid.T.astype(float)).T
    ws.append((num/np.where(den > 0, den, np.nan))[:, ok_b])
  if not ws: return dict(T_bin=T_bin, lam_bin=np.full(nbin,np.nan), lam_pt=None, nyr=0)
  w  = np.concatenate(ws); tday = np.concatenate(tt)
  okc = np.isfinite(w).all(0)
  wp = remove_seasonal(w[:, okc], tday)
  lat_b, lon_b = lat_b[ok_b][okc], lon_b[ok_b][okc]
  lam_bin, lam_pt = lam_stats(wp, lat_b)
  return dict(T_bin=T_bin, lam_bin=lam_bin, lam_pt=lam_pt, lat_pt=lat_b, lon_pt=lon_b, nyr=len(ws),
              wgrid=to_grid(wp, lat_b, lon_b).astype(np.float32))
#---------------------------------------------------------------------------------------------------
def cached(name, fn):
  os.makedirs(cache_dir, exist_ok=True)
  f = f'{cache_dir}/eff-static-stab.v1.{name}.npz'
  if os.path.isfile(f) and not recompute:
    r = {k: (v if v.shape else v.item()) for k, v in np.load(f, allow_pickle=True).items()}
    if 'wgrid' in r or 'T_bin' in r and len(r) == 1: return r
  print(f'  computing {name} ...', flush=True)
  r = fn()
  if r.get('nyr', 1) == 0: return r          # don't cache incomplete obs
  np.savez(f, **{k: (v if v is not None else np.array(None)) for k, v in r.items()})
  return r
#---------------------------------------------------------------------------------------------------
def derived(r):
  Sd, Sm = stabilities(r['T_bin'], plev)                     # (nbin, plev)
  r['Sd'], r['Sm'] = Sd, Sm
  r['Seff'] = Sd - r['lam_bin'][:,None]*Sm
  it = np.abs(lat_ctr) <= trop_lat
  wt = np.cos(np.deg2rad(lat_ctr[it]))[:,None]
  for k in ('Sd','Sm','Seff'):
    r[k+'_trop'] = np.nansum(r[k][it]*wt, 0)/np.sum(np.isfinite(r[k][it])*wt, 0)
  ip = (plev <= lt_p[0]) & (plev >= lt_p[1])
  r['ratio_lat'] = np.nanmean(r['Seff'][:,ip], 1)/np.nanmean(r['Sd'][:,ip], 1)
  r['lam_trop'] = np.nansum(r['lam_bin'][it]*wt[:,0])/np.sum(wt[:,0])
  return r
#---------------------------------------------------------------------------------------------------
res = {}
dlog = os.path.expanduser('~/E3SM_analysis/code_zm-dev/get_era5.omega500.daily.log')
nyr_done = open(dlog).read().count('done: ') if os.path.isfile(dlog) else 0
obs = derived(cached(f'ERA5_ne30pg2_{nyr_done}yr', era5_data))
for case, lab, *_ in cases:
  res[case] = derived(cached(case, lambda c=case: model_data(c)))
#---------------------------------------------------------------------------------------------------
# summary table
ip = (plev <= lt_p[0]) & (plev >= lt_p[1])
print(f'\n{trop_lat}S-{trop_lat}N   lambda   S_d   S_eff  [K/100hPa, {lt_p[0]/1e2:.0f}-{lt_p[1]/1e2:.0f} hPa mean]   S_eff/S_d')
for lab, r in [('ERA5', obs)] + [(c[1], res[c[0]]) for c in cases]:
  sd, se = np.nanmean(r['Sd_trop'][ip])*1e4, np.nanmean(r['Seff_trop'][ip])*1e4
  print(f'{lab:20s}{r["lam_trop"]:7.3f}{sd:7.2f}{se:7.2f}{se/sd:10.3f}')
#---------------------------------------------------------------------------------------------------
os.makedirs(fig_dir, exist_ok=True)
ink, ink2, grid = '#0b0b0b', '#52514e', '#e4e3df'
series = [('ERA5', obs, ink, '-', 2.5)] + [(lab, res[c], col, ls, 2.0) for c, lab, col, ls in cases]
fig, axs = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
# (a) lambda vs latitude
ax = axs[0]
for lab, r, col, ls, lw in series:
  ax.plot(lat_ctr, r['lam_bin'], color=col, ls=ls, lw=lw, label=lab)
ax.axhline(0.5, color=ink2, lw=1, ls=':')
ax.set_xlabel('latitude'); ax.set_ylabel(r'$\lambda$  (up-weighted fraction of $\omega^{\prime 2}$ at 500 hPa)')
ax.set_title(r'(a) asymmetry parameter $\lambda$', loc='left')
# (b) tropical profiles
ax = axs[1]
for lab, r, col, ls, lw in series:
  ax.plot(r['Seff_trop']*1e4, plev/1e2, color=col, ls=ls, lw=lw)
  ax.plot(r['Sd_trop']*1e4, plev/1e2, color=col, ls=ls, lw=0.8, alpha=0.6)
ax.set_ylim(1000, 150); ax.set_xlim(0, 8)
ax.set_xlabel('static stability [K / 100 hPa]'); ax.set_ylabel('pressure [hPa]')
ax.set_title(f'(b) {trop_lat}S-{trop_lat}N:  thick $S_{{eff}}$,  thin $S_d$', loc='left')
# (c) S_eff/S_d vs latitude
ax = axs[2]
for lab, r, col, ls, lw in series:
  ax.plot(lat_ctr, r['ratio_lat'], color=col, ls=ls, lw=lw)
ax.set_xlabel('latitude'); ax.set_ylabel(r'$S_{eff}\,/\,S_d$')
ax.set_title(f'(c) $S_{{eff}}/S_d$,  {lt_p[0]/1e2:.0f}-{lt_p[1]/1e2:.0f} hPa', loc='left')
for ax in axs:
  ax.grid(color=grid, lw=0.8); ax.tick_params(colors=ink2)
  for s in ('top','right'): ax.spines[s].set_visible(False)
axs[0].legend(frameon=False, fontsize=9)
note = f'ERA5 {era5_yr[0]}-{era5_yr[1]} ({obs["nyr"]} yr of daily $\\omega$)' if obs['nyr'] else 'ERA5 daily $\\omega$ not yet available'
fig.suptitle(f"Effective static stability (O'Gorman 2011)   -   {note}", x=0.01, ha='left', color=ink)
f1 = f'{fig_dir}/eff-static-stab.v1.lines.png'
fig.savefig(f1, dpi=150); plt.close(fig); print(f'\n{f1}')
#---------------------------------------------------------------------------------------------------
# per-point lambda maps
maps = ([('ERA5', obs)] if obs['lam_pt'] is not None else []) + [(c[1], res[c[0]]) for c in cases]
fig, axs = plt.subplots(len(maps), 1, figsize=(11, 2.3*len(maps)), constrained_layout=True, squeeze=False)
lev = np.arange(0.5, 0.86, 0.025)
for ax, (lab, r) in zip(axs[:,0], maps):
  cf = ax.tricontourf(r['lon_pt'], r['lat_pt'], r['lam_pt'], levels=lev, cmap='Blues', extend='both')
  ax.set_xlim(0, 360); ax.set_ylim(-lat_max, lat_max); ax.set_aspect('equal')
  ax.set_title(f'{lab}:  local $\\lambda$ (500 hPa)', loc='left', fontsize=10)
fig.colorbar(cf, ax=axs[:,0], shrink=0.6, label=r'$\lambda$')
f2 = f'{fig_dir}/eff-static-stab.v1.lambda-map.png'
fig.savefig(f2, dpi=120); plt.close(fig); print(f2)
#---------------------------------------------------------------------------------------------------
# Kelvin-filtered version: lambda from Kelvin-filtered omega' (WK99 window), S_eff with that lambda
kw_lat_ctr = np.arange(-kw_lat, kw_lat, kw_dlat) + kw_dlat/2
def kelvin_stats(r):
  wk = kelvin_filter(r['wgrid'].astype(np.float64))
  r['lamK'] = lam_grid(wk)
  r['lam_raw_grid'] = lam_grid(r['wgrid'].astype(np.float64))
  r['kw_var_frac'] = (wk**2).mean((0,2)) / (r['wgrid'].astype(np.float64)**2).mean((0,2))
  it = np.abs(kw_lat_ctr) <= trop_lat
  r['lamK_trop'] = r['lamK'][it].mean()
  r['SeffK_trop'] = r['Sd_trop'] - r['lamK_trop']*r['Sm_trop']
  return r
print(f'\nKelvin-filtered, {trop_lat}S-{trop_lat}N:  lambda_K  (unfiltered on same grid)  KW var frac   S_effK/S_d')
for lab, r in [('ERA5', obs)] + [(c[1], res[c[0]]) for c in cases]:
  kelvin_stats(r)
  it = np.abs(kw_lat_ctr) <= trop_lat
  rat = np.nanmean(r['SeffK_trop'][ip])/np.nanmean(r['Sd_trop'][ip])
  print(f'{lab:20s}{r["lamK_trop"]:9.3f}{r["lam_raw_grid"][it].mean():14.3f}{r["kw_var_frac"][it].mean():16.3f}{rat:13.3f}')
fig, axs = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
for lab, r, col, ls, lw in series:
  axs[0].plot(kw_lat_ctr, r['lamK'], color=col, ls=ls, lw=lw, label=lab)
  axs[1].plot(kw_lat_ctr, r['kw_var_frac'], color=col, ls=ls, lw=lw)
  axs[2].plot(r['SeffK_trop']*1e4, plev/1e2, color=col, ls=ls, lw=lw)
  axs[2].plot(r['Seff_trop']*1e4, plev/1e2, color=col, ls=ls, lw=0.8, alpha=0.6)
axs[0].axhline(0.5, color=ink2, lw=1, ls=':')
axs[0].set_title(r'(a) $\lambda$ from Kelvin-filtered $\omega^\prime_{500}$', loc='left')
axs[0].set_xlabel('latitude'); axs[0].set_ylabel(r'$\lambda_K$')
axs[1].set_title(r'(b) Kelvin fraction of $\omega^{\prime 2}_{500}$', loc='left')
axs[1].set_xlabel('latitude'); axs[1].set_ylabel('variance fraction')
axs[2].set_title(f'(c) {trop_lat}S-{trop_lat}N: thick $S_{{eff}}(\\lambda_K)$, thin $S_{{eff}}(\\lambda)$', loc='left')
axs[2].set_ylim(1000, 150); axs[2].set_xlim(0, 8)
axs[2].set_xlabel('static stability [K / 100 hPa]'); axs[2].set_ylabel('pressure [hPa]')
for ax in axs:
  ax.grid(color=grid, lw=0.8); ax.tick_params(colors=ink2)
  for sp_ in ('top','right'): ax.spines[sp_].set_visible(False)
axs[0].legend(frameon=False, fontsize=9)
fig.suptitle(f"Kelvin-filtered asymmetry (WK99 window: k=1-14, 2.5-30 d, h=8-90 m; {kw_dlon} deg grid)   -   {note}",
             x=0.01, ha='left', color=ink)
f3 = f'{fig_dir}/eff-static-stab.v1.kelvin.png'
fig.savefig(f3, dpi=150); plt.close(fig); print(f3)
