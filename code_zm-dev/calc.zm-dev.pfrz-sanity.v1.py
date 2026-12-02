#---------------------------------------------------------------------------------------------------
# Sanity checks for the ZM plume freezing test (v5): pfrz_T vs pfrz_F, 6-month ne30pg2
#   1. tropical-ocean (20S-20N) means of 2D fields, monthly output (months 1-6) and days 1-5 (daily)
#   2. heating profiles binned by temperature (active-ZM columns, 121-hr instantaneous):
#        zm_T_mid_tend (total ZM heating incl. evap, MCSP, detrained-ice fusion) and evap_ds_out/cp
#   3. column energy budget per active column: cp/g*int(zm_T_mid_tend) vs Lv*zm_prec, Lf*zm_snow
# usage: micromamba run -n ux_env python calc.zm-dev.pfrz-sanity.v1.py
#---------------------------------------------------------------------------------------------------
import glob, numpy as np, xarray as xr
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
pre = 'E3SM.2026-ZM-DEV-05.ne30pg2'
cases = [('F',f'{pre}.pfrz_F'), ('T',f'{pre}.pfrz_T')]
lat_max = 20
cp, g, Lv, Lf, rhow = 1004.64, 9.80616, 2.501e6, 3.337e5, 1000.
m2mmd = 86400.*1e3
landfrac = np.nan_to_num(xr.open_dataset(f'{scratch}/{pre}.pfrz_F/run/{pre}.pfrz_F.elm.h0.0001-01.nc')['landfrac'].values.squeeze())
def rd(case, stream): return sorted(glob.glob(f'{scratch}/{case}/run/output.{stream}.*.nc'))
def opn(fl): return xr.open_mfdataset([f for f in fl if 'rhist' not in f], combine='nested', concat_dim='time', decode_times=False, data_vars='minimal', coords='minimal', compat='override')
#---------------------------------------------------------------------------------------------------
def p_int_from_mid(pm, ps):
  # approximate interface pressures from p_mid (top=0, bottom=ps); last dim = lev
  pi = np.concatenate([np.zeros(pm.shape[:-1]+(1,)), 0.5*(pm[...,1:]+pm[...,:-1]), ps[...,None]], axis=-1)
  return np.diff(pi, axis=-1)
#---------------------------------------------------------------------------------------------------
res = {}
for lab, case in cases:
  r = {}
  # ---- monthly means
  ds = opn(rd(case,'1ma'))
  lat, area = ds['lat'].values, ds['area'].values
  ic = np.where((np.abs(lat) <= lat_max) & (landfrac < 0.01))[0]
  w  = area[ic]/area[ic].sum(); wg = area/area.sum()
  d  = ds.isel(ncol=ic)
  def tm(v, s=1.): return float((d[v].mean('time').values*w).sum()*s)
  r['zm_prec mm/d']   = tm('zm_prec', m2mmd)
  r['tot prec mm/d']  = tm('precip_total_surf_mass_flux', m2mmd)   # m/s -> mm/d
  r['zm frac']        = r['zm_prec mm/d']/r['tot prec mm/d']
  r['zm_snow mm/d']   = tm('zm_snow', m2mmd)
  r['zm_activity']    = tm('zm_activity')
  r['zm_cape J/kg']   = tm('zm_cape')
  r['zm_depth hPa']   = tm('zm_depth', 1e-2)
  r['IWP g/m2']       = tm('IceWaterPath', 1e3)
  r['LWP g/m2']       = tm('LiqWaterPath', 1e3)
  r['LWCF W/m2']      = tm('LongwaveCloudForcing')
  r['SWCF W/m2']      = tm('ShortwaveCloudForcing')
  ps = d['ps'].mean('time').values; pm = d['p_mid'].mean('time').values
  dp = p_int_from_mid(pm, ps)
  for v, s, k in [('zm_detr_qi',m2mmd,'col detr_qi mm/d'),('zm_detr_qc',m2mmd,'col detr_qc mm/d')]:
    r[k] = float(((d[v].mean('time').values*dp/g).sum(-1)*w).sum()*s/1e3*1e3) # kg/m2/s*86400 = mm/d
    r[k] = float(((d[v].mean('time').values*dp/g).sum(-1)*w).sum()*86400.)
  r['col zm heat W/m2']   = float(((d['zm_T_mid_tend'].mean('time').values*cp*dp/g).sum(-1)*w).sum())
  r['col evap_ds W/m2']   = float(((d['evap_ds_out'].mean('time').values*dp/g).sum(-1)*w).sum())
  r['Lv*zm_prec W/m2']    = r['zm_prec mm/d']/86400.*Lv
  # global RESTOM
  dg = ds
  net = (dg['SW_flux_dn_at_model_top']-dg['SW_flux_up_at_model_top']-dg['LW_flux_up_at_model_top']).mean('time').values
  r['RESTOM glb W/m2'] = float((net*wg).sum())
  r['tot prec glb mm/d'] = float((dg['precip_total_surf_mass_flux'].mean('time').values*wg).sum()*m2mmd)
  # tropical-ocean mean profiles (monthly) for heating vs T
  r['prof_T']  = (d['T_mid'].mean('time').values*w[:,None]).sum(0)
  r['prof_p']  = (pm*w[:,None]).sum(0)/100.
  r['prof_Q']  = (d['zm_T_mid_tend'].mean('time').values*w[:,None]).sum(0)*86400.
  r['prof_E']  = (d['evap_ds_out'].mean('time').values*w[:,None]).sum(0)*86400./cp
  r['prof_di'] = (d['zm_detr_qi'].mean('time').values*w[:,None]).sum(0)*86400.*1e3
  r['prof_dc'] = (d['zm_detr_qc'].mean('time').values*w[:,None]).sum(0)*86400.*1e3
  # ---- days 1-5 (daily means)
  dd = opn(rd(case,'1da')).isel(time=slice(0,5), ncol=ic)
  r['d5'] = {v: (dd[v].values*w).sum(-1)*s for v,s in [('zm_prec',m2mmd),('zm_activity',1),('zm_cape',1),('zm_cldtop_klev',1)]}
  # ---- active-column composites from 121-hr instantaneous output
  di = opn(rd(case,'121hr')).isel(ncol=ic)
  zp = di['zm_prec'].values*m2mmd; act = zp > 1.     # (t,c) active & raining >1 mm/d
  T  = di['T_mid'].values; Q = di['zm_T_mid_tend'].values; E = di['evap_ds_out'].values/cp
  dpi= di['pseudo_density'].values; pmi = di['p_mid'].values
  ktop = di['zm_cldtop_klev'].values
  Tb = np.arange(190, 305, 5.)
  def tbin(X):
    Ta, Xa = T[act], X[act]
    out = np.full(len(Tb)-1, np.nan)
    ib = np.digitize(Ta, Tb)-1
    for b in range(len(Tb)-1):
      m = ib == b
      if m.sum() > 50: out[b] = Xa[m].mean()
    return out
  r['tb_Q'] = tbin(Q)*86400.; r['tb_E'] = tbin(E)*86400.
  r['n_act'] = int(act.sum()); r['n_all'] = act.size
  colQ = (Q*cp*dpi/g).sum(-1)[act]; colE = (E*cp*dpi/g).sum(-1)[act]
  LP = (di['zm_prec'].values*rhow*Lv)[act]; LS = (di['zm_snow'].values*rhow*Lf)[act]
  r['act colQ/LvP'] = colQ.sum()/LP.sum()
  r['act colE/LvP'] = colE.sum()/LP.sum()
  r['act LfS/LvP']  = LS.sum()/LP.sum()
  r['act zm_prec']  = zp[act].mean()
  kk = np.clip(ktop[act].astype(int), 0, pmi.shape[-1]-1)
  r['act ptop hPa'] = np.take_along_axis(pmi[act], kk[:,None], -1).mean()/100.
  Ttop = np.take_along_axis(T[act], kk[:,None], -1).squeeze()
  r['act frac Ttop<233'] = (Ttop < 233.15).mean()
  # cloud-top pressure at fixed zm_prec bins
  pt = np.take_along_axis(pmi[act], kk[:,None], -1).squeeze()/100.
  pb = np.array([1,4,16,64,512]); ib = np.digitize(zp[act], pb)-1
  r['ptop_bins'] = [pt[ib==b].mean() if (ib==b).sum()>0 else np.nan for b in range(len(pb)-1)]
  r['n_bins']    = [(ib==b).sum() for b in range(len(pb)-1)]
  res[lab] = r
#---------------------------------------------------------------------------------------------------
F, T = res['F'], res['T']
print('\n=== 20S-20N ocean, months 1-6 (monthly means) ===')
print(f'{"":22s}{"pfrz_F":>12s}{"pfrz_T":>12s}{"T-F":>12s}{"%":>8s}')
for k in F:
  if isinstance(F[k], (float, int, np.floating)) and not k.startswith('act') and k not in ('n_act','n_all'):
    dv = T[k]-F[k]; pc = 100*dv/F[k] if F[k] != 0 else np.nan
    print(f'{k:22s}{F[k]:12.4g}{T[k]:12.4g}{dv:12.4g}{pc:8.1f}')
print('\n=== active columns (zm_prec > 1 mm/d), 121-hr instantaneous ===')
for k in ['n_act','act zm_prec','act ptop hPa','act frac Ttop<233','act colQ/LvP','act colE/LvP','act LfS/LvP']:
  print(f'{k:22s}{F[k]:12.4g}{T[k]:12.4g}{T[k]-F[k]:12.4g}')
print('cloud-top p [hPa] at fixed zm_prec bins [1-4, 4-16, 16-64, >64 mm/d] (n):')
for lab in ['F','T']:
  print(f'  pfrz_{lab}: '+'  '.join(f'{p:6.1f} ({n})' for p,n in zip(res[lab]['ptop_bins'],res[lab]['n_bins'])))
print('\n=== days 1-5 (daily means, 20S-20N ocean) ===')
for v in F['d5']:
  print(f'{v:16s} F: '+' '.join(f'{x:8.3g}' for x in F['d5'][v]))
  print(f'{"":16s} T: '+' '.join(f'{x:8.3g}' for x in T['d5'][v]))
print('\n=== active-column heating binned by T [K/day] (zm_T_mid_tend | evap_ds_out/cp) ===')
Tb = np.arange(190, 305, 5.)
print(f'{"T bin":>10s}{"Q_F":>9s}{"Q_T":>9s}{"dQ":>9s}{"E_F":>9s}{"E_T":>9s}{"dE":>9s}')
for b in range(len(Tb)-1):
  if np.isnan(F['tb_Q'][b]) and np.isnan(T['tb_Q'][b]): continue
  print(f'{Tb[b]:5.0f}-{Tb[b+1]:3.0f}{F["tb_Q"][b]:9.3f}{T["tb_Q"][b]:9.3f}{T["tb_Q"][b]-F["tb_Q"][b]:9.3f}'
        f'{F["tb_E"][b]:9.3f}{T["tb_E"][b]:9.3f}{T["tb_E"][b]-F["tb_E"][b]:9.3f}')
print('\n=== monthly-mean tropical-ocean profiles ===')
print(f'{"p hPa":>7s}{"T K":>7s}{"Q_F":>8s}{"Q_T":>8s}{"dQ":>8s}{"E_F":>8s}{"E_T":>8s}{"dqi_F":>8s}{"dqi_T":>8s}  [K/d, g/kg/d]')
for k in range(len(F['prof_p'])):
  if F['prof_p'][k] < 80: continue
  if k % 3: continue
  print(f'{F["prof_p"][k]:7.0f}{F["prof_T"][k]:7.1f}{F["prof_Q"][k]:8.3f}{T["prof_Q"][k]:8.3f}{T["prof_Q"][k]-F["prof_Q"][k]:8.3f}'
        f'{F["prof_E"][k]:8.3f}{T["prof_E"][k]:8.3f}{F["prof_di"][k]:8.3f}{T["prof_di"][k]:8.3f}')
