#---------------------------------------------------------------------------------------------------
# enhanced c0 aloft test (c0_t_cold_fac=2): monthly mean state, months 1-6, vs the control
#---------------------------------------------------------------------------------------------------
import glob, numpy as np, xarray as xr
S = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
cases = [('5e-5 rhc0',        'E3SM.2026-ZM-DEV-03.ne30pg2.ftm_5e-5.rhc0_T'),
         ('5e-5 rhc0+tc0 x2', 'E3SM.2026-ZM-DEV-04.ne30pg2.C0T.ftm_5e-5.rhc0_T.tc0_T.c0tc_2')]
m2mmd = 86400.*1e3
V = {'PRECT':lambda d:d['precip_total_surf_mass_flux']*m2mmd, 'ZMprec':lambda d:d['zm_prec']*m2mmd,
     'activ':lambda d:d['zm_activity'], 'IWP':lambda d:d['IceWaterPath']*1e3, 'LWP':lambda d:d['LiqWaterPath']*1e3,
     'OLR':lambda d:d['LW_flux_up_at_model_top'], 'SWCF':lambda d:d['ShortwaveCloudForcing'],
     'LWCF':lambda d:d['LongwaveCloudForcing'],
     'RESTOM':lambda d:d['SW_flux_dn_at_model_top']-d['SW_flux_up_at_model_top']-d['LW_flux_up_at_model_top']}
print('months 1-6 means, global / 20S-20N')
print(f'{"":18s}'+''.join(f'{k:>14s}' for k in list(V)[:2])+f'{"ZMfrac":>14s}'+''.join(f'{k:>14s}' for k in list(V)[2:]))
for lab, c in cases:
  fl = sorted(glob.glob(f'{S}/{c}/run/output.1ma.AVERAGE.nmonths_x1.*.nc'))[:6]
  ds = xr.open_mfdataset(fl, combine='by_coords', decode_times=False, data_vars='minimal', coords='minimal', compat='override')
  a = ds['area'].values if 'time' not in ds['area'].dims else ds['area'].isel(time=0).values
  lat = ds['lat'].values if 'time' not in ds['lat'].dims else ds['lat'].isel(time=0).values
  t = np.abs(lat) <= 20
  def gm(x, m=None):
    x = x.mean('time').values; m = np.ones_like(a, bool) if m is None else m
    return (x[m]*a[m]).sum()/a[m].sum()
  r = {k:(gm(f(ds)), gm(f(ds), t)) for k,f in V.items()}
  r['ZMfrac'] = (r['ZMprec'][0]/r['PRECT'][0], r['ZMprec'][1]/r['PRECT'][1])
  order = ['PRECT','ZMprec','ZMfrac','activ','IWP','LWP','OLR','SWCF','LWCF','RESTOM']
  print(f'{lab:18s}'+''.join(f'{r[k][0]:7.3g}/{r[k][1]:<6.3g}' for k in order), f'(n={len(fl)})')
