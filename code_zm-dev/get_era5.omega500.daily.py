#---------------------------------------------------------------------------------------------------
# download ERA5 daily-mean omega at 500 hPa (30S-30N) for the effective static stability analysis
# usage: micromamba run -n hiccup_env python get_era5.omega500.daily.py
#---------------------------------------------------------------------------------------------------
import os, cdsapi
odir = '/lustre/orion/cli115/proj-shared/hannah6/obs_data/ERA5/daily'
yrs  = range(2001, 2011)
c = cdsapi.Client()
for yr in yrs:
  ofile = f'{odir}/ERA5.omega500.daily.{yr}.nc'
  if os.path.isfile(ofile): print(f'exists: {ofile}'); continue
  c.retrieve('derived-era5-pressure-levels-daily-statistics', {
      'product_type'   : 'reanalysis',
      'variable'       : ['vertical_velocity'],
      'year'           : str(yr),
      'month'          : [f'{m:02d}' for m in range(1,13)],
      'day'            : [f'{d:02d}' for d in range(1,32)],
      'pressure_level' : ['500'],
      'daily_statistic': 'daily_mean',
      'time_zone'      : 'utc+00:00',
      'frequency'      : '6_hourly',
      'area'           : [30, -180, -30, 180],
  }, ofile)
  print(f'done: {ofile}', flush=True)
