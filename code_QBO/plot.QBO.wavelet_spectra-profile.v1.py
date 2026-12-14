import os, subprocess as sp, numpy as np, xarray as xr, copy, string, dask, glob, cmocean
import pywt
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm
import hapy; host = hapy.get_host()
#-------------------------------------------------------------------------------
# based on E3SM diagnostics package:
# https://github.com/E3SM-Project/e3sm_diags/blob/main/e3sm_diags/driver/qbo_driver.py
#-------------------------------------------------------------------------------
case_name,case,case_dir,case_sub,case_grid,clr,dsh,mrk = [],[],[],[],[],[],[],[]
case_opts_list = []
def add_case(case_in,n=None,p=None,s=None,g=None,d=0,c='black',m=0,**kwargs):
   global name,case,case_dir,case_sub,clr,dsh,mrk
   if n is None:
      tmp_name = ''
   else:
      tmp_name = n
   case.append(case_in); case_name.append(tmp_name)
   case_dir.append(p); case_sub.append(s); case_grid.append(g)
   dsh.append(d) ; clr.append(c) ; mrk.append(m)
   case_opts = {}
   for k, val in kwargs.items(): case_opts[k] = val
   case_opts_list.append(case_opts)
#-------------------------------------------------------------------------------
var = []
var_str = []
def add_var(var_name,n=None):
   if n is None: n = var_name
   var_str.append(n); var.append(var_name)
#-------------------------------------------------------------------------------
if host=='nersc': obs_root = '/global/cfs/cdirs/e3sm/diagnostics/observations/Atm/time-series'
if host=='lcrc' : obs_root = '/lcrc/soft/climate/e3sm_diags_data/obs_for_e3sm_diags/time-series'
if host=='olcf' : obs_root = '/lustre/orion/cli115/world-shared/diagnostics/observations/Atm/time-series'
if host=='alcf' : obs_root = '/lus/flare/projects/E3SMinput/diagnostics/observations/Atm/time-series'
#-------------------------------------------------------------------------------
if host=='alcf':

   add_case('ERA5', n='ERA5',yr1=1980,yr2=2019,recalculate=False)

   ### QBO tuning
   kwargs={'yr1':1,'yr2':5,'p':'/lus/flare/projects/E3SM_Dec/whannah/scratch/bundles/E3SM.2026-v4-QBO-TUNE-00.ne256/cases','s':'run'}
   # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_000.EF_0.35.CF_10.HD_0.5.HM_2.5',   n='',**kwargs)
   # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_001.EF_0.15.CF_18.HD_0.45.HM_2.5',  n='',**kwargs)
   # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_002.EF_0.16.CF_19.HD_0.35.HM_2.4',  n='',**kwargs)
   # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_003.EF_0.3.CF_14.HD_0.9.HM_4.2',    n='',**kwargs)
   # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_004.EF_0.24.CF_15.HD_0.72.HM_4.3',  n='',**kwargs)
   # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_006.EF_0.56.CF_15.HD_0.38.HM_3.5',  n='',**kwargs)
   # # # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_005.EF_0.1.CF_20.HD_0.6.HM_1.9',    n='',**kwargs)
   # # # add_case('E3SM.2026-v4-QBO-TUNE-00.ne256.F2010xx-ZM-CICE.member_007.EF_0.08.CF_20.HD_0.8.HM_1.7',   n='',**kwargs)

   kwargs={'yr1':1,'yr2':5,'p':'/lus/flare/projects/E3SM_Dec/whannah/scratch/bundles/E3SM.2026-v4-QBO-TUNE-01.ne256/cases','s':'run'}
   # add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_000.EF_0.2.CF_18.HD_1.HM_4.rft_2.tss_15',n='',**kwargs)  # failed
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_001.EF_0.2.CF_25.HD_1.HM_4.rft_2.tss_15',n='',**kwargs)  # running
   # add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_002.EF_0.25.CF_18.HD_1.HM_4.rft_2.tss_15',n='',**kwargs)  # failed
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_003.EF_0.25.CF_25.HD_1.HM_4.rft_2.tss_15',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_004.EF_0.2.CF_18.HD_1.HM_4.rft_5.tss_15',n='',**kwargs)  # running
   # add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_005.EF_0.2.CF_25.HD_1.HM_4.rft_5.tss_15',n='',**kwargs)  # failed
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_006.EF_0.25.CF_18.HD_1.HM_4.rft_5.tss_15',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_007.EF_0.25.CF_25.HD_1.HM_4.rft_5.tss_15',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_008.EF_0.2.CF_18.HD_1.HM_4.rft_2.tss_8',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_009.EF_0.2.CF_25.HD_1.HM_4.rft_2.tss_8',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_010.EF_0.25.CF_18.HD_1.HM_4.rft_2.tss_8',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_011.EF_0.25.CF_25.HD_1.HM_4.rft_2.tss_8',n='',**kwargs)  # running
   # add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_012.EF_0.2.CF_18.HD_1.HM_4.rft_5.tss_8',n='',**kwargs)  # failed
   # add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_013.EF_0.2.CF_25.HD_1.HM_4.rft_5.tss_8',n='',**kwargs)  # failed
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_014.EF_0.25.CF_18.HD_1.HM_4.rft_5.tss_8',n='',**kwargs)  # running
   add_case('E3SM.2026-v4-QBO-TUNE-01.ne256.F2010xx-BETA-CICE-SPBC.member_015.EF_0.25.CF_25.HD_1.HM_4.rft_5.tss_8',n='',**kwargs)  # running
   htype = 'output.1ma.AVERAGE.nmonths_x1'
   recalculate = True
#-------------------------------------------------------------------------------
if host=='olcf':

   add_case('ERA5', n='ERA5',yr1=1980,yr2=2019,recalculate=False)

   # v4 baseline
   scrip_file = '/lustre/orion/cli115/proj-shared/hannah6/files_grid/ne30pg2_scrip.nc'
   kwargs={ 'yr1':2010,'yr2':2014,'scrip_file':scrip_file,
            'p':'/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch','s':'archive/atm/hist' }
   add_case('E3SM.2026-v4-baseline-00.ne256pg2.20261105',n='20261105 baseline',**kwargs)
   htype = 'output.1ma_ne30pg2.AVERAGE.nmonths_x1'
   # recalculate = True
    
#-------------------------------------------------------------------------------
if host=='nersc':

   # add_case('ERA5', n='ERA5')

   # add_case('20180716.DECKv1b_A3.ne30_oEC.edison', n='E3SMv1 AMIP', p='/pscratch/sd/w/whannah/e3sm_scratch/',s='archive/atm/hist')
   # add_case('v2.LR.amip_0101',                     n='E3SMv2 AMIP', p='/global/cfs/cdirs/e3smdata/simulations/',s='archive/atm/hist')
   # add_case('v3.LR.amip_0101',                     n='E3SMv3 AMIP', p='/global/cfs/cdirs/m3312/whannah/e3smv3_amip',s='archive/atm/hist')

   ### 2025 HR tests
   # add_case('ERA5', n='ERA5')
   # add_case('E3SM.2025-v3HR-QBO-00.beres_old.gweff_0.1.cfrac_2.5.hdpth_0.5', n='v3HR default', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   # add_case('E3SM.2025-v3HR-QBO-00.beres_new.gweff_0.1.cfrac_2.5.hdpth_1',   n='v3HR alt', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   # add_case('E3SM.2025-v3HR-QBO-00.beres_off',                               n='v3HR Beres-off', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')


   ### 2025 SL tests
   # add_case('ERA5', n='ERA5')
   # add_case('E3SM.2025-SCIDAC-SL-test-00.ne30pg2_r05_IcoswISC30E3r5.F2010.SL_0', n='SL_0', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   # add_case('E3SM.2025-SCIDAC-SL-test-00.ne30pg2_r05_IcoswISC30E3r5.F2010.SL_1', n='SL_1', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')

   # add_case('ERA5', n='ERA5')
   # add_case('v3.LR.amip_0101', n='E3SMv3 AMIP', p='/global/cfs/cdirs/m3312/whannah/e3smv3_amip',s='archive/atm/hist')
   # add_case('E3SM.2023-SCIDAC.ne30pg2_EC30to60E2r2.F20TR-MMF1.L72',n='MMF L72',p='/global/cfs/cdirs/m4310/wandiyu/E3SM',s='archive/atm/hist')


   ### 2025 NCT w/ deep atmos branch
   # add_case('ERA5', n='ERA5')
   # add_case('E3SM.2025-SCIDAC-NCT-test-00.ne30pg2_r05_IcoswISC30E3r5.F20TR.NHS_off.NCT_off', n='E3SM control', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   # add_case('E3SM.2025-SCIDAC-NCT-test-00.ne30pg2_r05_IcoswISC30E3r5.F20TR.NHS_on.NCT_off',  n='E3SM NHS',     p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   # add_case('E3SM.2025-SCIDAC-NCT-test-00.ne30pg2_r05_IcoswISC30E3r5.F20TR.NHS_on.NCT_on',   n='E3SM NHS+NCT', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')


   # add_case('ERA5', n='ERA5')
   # add_case('v3.LR.amip_0101.QBObenchmark.20241008',n='v3LR AMIP', d=0,c='red',p='/global/cfs/cdirs/m4310/data/sims',s='archive/atm/hist')
   # add_case('20250612.v3HR.QBO-ndk.F20TR.fgfc_2E-14.tsps_1.c17-jun4.alvarez-cpu',n='fgfc=2E-14 tsps=1', p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='remap_ne30pg2')
   # add_case('20250620.v3HR.F20TR.test5.qbo2.linoz_psc_t195.od_ls3.so4_sz65.lght_no325_tom_sponge3.alvarez-cpu',n='v3HR AMIP 20250620',p='/global/cfs/cdirs/e3sm/ndk/tmpdata/',s='run')

   # add_case('ERA5', n='ERA5')
   # add_case('v3.LR.amip_0101',       n='E3SM v3LR AMIP',    p='/lcrc/group/e3sm2/ac.wlin/E3SMv3/AMIP',s='archive/atm/hist')
   # add_case('v3.LR.historical_0051', n='E3SM v3LR coupled', p='/lcrc/group/e3sm2/ac.wlin/E3SMv3',     s='archive/atm/hist')

   ### 2025 scidac multi-fidelity tests
   add_case('E3SM.2025-MF-test-00.ne30pg2.F20TR.NN_32',n='ne30',c='black',p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   add_case('E3SM.2025-MF-test-00.ne26pg2.F20TR.NN_24',n='ne26',c='red',p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   add_case('E3SM.2025-MF-test-00.ne22pg2.F20TR.NN_18',n='ne22',c='green',p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')
   add_case('E3SM.2025-MF-test-00.ne18pg2.F20TR.NN_12',n='ne18',c='blue',p='/pscratch/sd/w/whannah/e3sm_scratch/pm-cpu',s='run')

#-------------------------------------------------------------------------------
var = []

add_var('U',n='')
# add_var('BUTGWSPEC',n='Convective GWD')
# add_var('utendepfd',n='EP Flux Divergence') # u-wind tendency due to TEM EP flux divergence
# add_var('T')
# add_var('O3')


#-------------------------------------------------------------------------------

if 'recalculate' not in locals(): recalculate = True

# pow_spec_lev = 20.
pow_spec_lev = np.array([   1.,    2.,    3.,    5.,    7.,   10.,   20.,   30.,   50.,   70.,  100. ])
# pow_spec_lev = np.array([   1.,    2.,    3.,    5.,    7.,   10.,   20.,   30.,   50.,   70.,  100., 200., 300., 400. ])
num_lev = len(pow_spec_lev)

fig_file = 'figs_QBO/QBO.wavelet_spectra-profile.v1.png'
# tmp_file_head     = 'data_temp/QBO.wavelet_spectra-profile.v1'
# tmp_file_head     = 'data_temp/QBO.wavelet_profile.v1.alt_h0'
tmp_file_head = 'data_temp/QBO.wavelet_profile.v1.alt_period' # use finer period axis (0.1 month period interval)

lat1,lat2 = -5,5

# yr1,yr2=1980,2019
# yr1,yr2=1985,1989
# yr1,yr2=1985,1994
# yr1,yr2=1985,2004
# yr1,yr2=2000,2019
# yr1,yr2=1985,2014

# htype = 'h0'

longest_period = 5*12
period = np.arange(1, longest_period + 1)
num_period = len(period)


plot_diff   = False
print_stats = True
use_common_label_bar = True

num_plot_col = 1
# num_plot_col = len(case)

# x-axis tick marks (period [months]) - the value in X_tm_bold is emphasized
X_tm_val  = np.array([12,24,28,36,48,60])
X_tm_bold = [28]
# y-axis tick marks (pressure [mb])
Y_tm_val  = [1,5,10,50,100]

# reference lines for dominant periods [months] and pressure levels [mb]
ref_period_list = [30,26]
ref_plev_list   = [20]

#---------------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------
def get_psd_from_wavelet_pywt(data):
   deg = 6
   period = np.arange(1, longest_period + 1)
   widths = deg / ( 2 * np.pi / period )
   [cfs, freq] = pywt.cwt(data, scales=widths, wavelet='cmor1.5-1.0')
   psd = np.mean( np.square( np.abs(cfs) ), axis=1)
   period = 1 / freq
   return (period, psd)
#---------------------------------------------------------------------------------------------------
def get_tmp_file(case,var,yr1,yr2):
   return f'{tmp_file_head}.{case}.{var}.{yr1}-{yr2}.nc'
#---------------------------------------------------------------------------------------------------
def mask_data(ds,data,lat_name='lat',lon_name='lon'):
   global lat1,lat2

   if 'ncol' in data.dims:
      tmp_data = np.ones([len(ds['ncol'])],dtype=bool)
      tmp_dims,tmp_coords = ('ncol'),{'ncol':data['ncol']}
   else:
      tmp_data = np.ones([len(ds[lat_name]),len(ds[lon_name])],dtype=bool)
      tmp_dims,tmp_coords = (lat_name,lon_name),{lat_name:ds[lat_name],lon_name:ds[lon_name]}
   mask = xr.DataArray( tmp_data, coords=tmp_coords, dims=tmp_dims )
   mask = mask & (ds[lat_name]>= lat1) & (ds[lat_name]<= lat2)
   data = data.where( mask.compute(), drop=True)
   return data
#---------------------------------------------------------------------------------------------------
def get_clev(vname):
   if vname=='U'        : return np.arange(6,54+6,6)
   # if vname=='U'        : return np.arange(1,30+1,1)
   # if vname=='T'        : return np.arange(0.4,5.2+0.4,0.4)
   if vname=='T'        : return np.arange(0.5,6.0+0.5,0.5)
   if vname=='O3'       : return np.arange(1,9+1,1)*1e-1
   if vname=='BUTGWSPEC': return np.arange(0.03,0.3+0.03,0.03)
   if vname=='utendepfd': return np.arange(0.03,0.3+0.03,0.03)
   return None
#---------------------------------------------------------------------------------------------------
num_var,num_case = len(var),len(case)

# storage for plotting
plot_data, plot_period, plot_clev, plot_cmap, plot_title, plot_is_diff = [],[],[],[],[],[]

for v in range(num_var):
   hapy.print_line()
   print(f'  var: {hapy.tclr.MAGENTA}{var[v]}{hapy.tclr.END}')
   tvar = var[v]
   area_name = 'area'
   #----------------------------------------------------------------------------
   # read the data
   wav_power_list, wav_period_list = [],[]
   for c in range(num_case):
      yr1_loc,yr2_loc = None,None
      if 'yr1' in globals(): yr1_loc = yr1
      if 'yr2' in globals(): yr2_loc = yr2
      case_opts = case_opts_list[c]
      if case_opts.get('yr1') is not None: yr1_loc = case_opts.get('yr1')
      if case_opts.get('yr2') is not None: yr2_loc = case_opts.get('yr2')
      #-------------------------------------------------------------------------
      tmp_file = get_tmp_file(case[c],var[v],yr1_loc,yr2_loc)
      print(f'    case: {hapy.tclr.GREEN}{case[c]}{hapy.tclr.END}  =>  {tmp_file}')
      recalculate_loc = None
      if 'recalculate' in globals(): recalculate_loc = recalculate
      if case_opts.get('recalculate') is not None: recalculate_loc = case_opts.get('recalculate')
      if recalculate_loc is None: raise ValueError('recalculate_loc cannot be None')
      if recalculate_loc:

         if case[c]=='ERA5':

            lat_name,lon_name = 'lat','lon'
            xy_dims = (lon_name,lat_name)
            if var[v]=='T' : obs_var = 'ta'
            if var[v]=='U' : obs_var = 'ua'
            if var[v]=='O3': obs_var = 'tro3'
            input_file_name = f'{obs_root}/ERA5/{obs_var}_197901_201912.nc'
            ds = xr.open_dataset( input_file_name )

            ds = ds.isel(time=slice( (12*(yr1_loc-1979)),(12*(yr2_loc+1-1979)), ))

            area = hapy.calculate_area_from_latlon(ds['lon'].values,ds['lat'].values,ds['lon_bnds'].values,ds['lat_bnds'].values)
            area = xr.DataArray( area, coords=[ds['lat'],ds['lon']] )
            data = ds[obs_var]
            data = data.rename({'plev':'lev'})
            data['lev'] = data['lev']/1e2
            data = data.sel(lev=pow_spec_lev)

            data = mask_data(ds,data)
            area = mask_data(ds,area)
            data_avg = ( (data*area).sum(dim=xy_dims) / area.sum(dim=xy_dims) )

         else:
            if var[v] in ['utendepfd']:
               tmp_sub = 'tem'
               tmp_htype = 'h0-tem'
            else:
               tmp_sub = case_sub[c]
               # tmp_htype = 'h0'
               # comp = 'eam'
            #-------------------------------------------------------------------
            file_path = f'{case_dir[c]}/{case[c]}/{tmp_sub}/*{htype}*'
            # file_path = f'{case_dir[c]}/{case[c]}/{tmp_sub}/*.{comp}.{tmp_htype}.*'
            file_list = sorted(glob.glob(file_path))
            #-------------------------------------------------------------------
            # subset files that fall within [yr1:yr2]
            file_list_all = file_list ; file_list = []
            for f in range(len(file_list_all)):
               ds = xr.open_dataset( file_list_all[f] )
               fyr1 = int(ds['time.year'].values[0])
               fyr2 = int(ds['time.year'].values[-1])
               if (fyr1>=yr1_loc and fyr2<=yr2_loc) or (fyr2>=yr1_loc and fyr2<=yr2_loc):
                  file_list.append(file_list_all[f])
            #-------------------------------------------------------------------
            ds = xr.open_mfdataset( file_list )
            ds = ds.where( ds['time.year']>=yr1_loc, drop=True)
            ds = ds.where( ds['time.year']<=yr2_loc, drop=True)
            #-------------------------------------------------------------------
            if var[v] in ['utendepfd']:
               data = ds[var[v]]
               data = data.where((data.lat>=lat1) & (data.lat<=lat2),drop=True)
               data = data.sel(lev=pow_spec_lev)
               data_avg = data.mean(dim=('lat'))
            else:
               ps_var = None
               if 'ps' in ds: ps_var = 'ps'
               if 'PS' in ds: ps_var = 'PS'
               # vinth2p_simple expects target levels in Pa
               data = hapy.vinth2p_simple( ds[tvar], ds['hyam'], ds['hybm'], pow_spec_lev*1e2, ds[ps_var],
                                           interp_type='log', extrapolate=True)
               data = data.rename({'plev':'lev'})
               data['lev'] = pow_spec_lev
               data = mask_data(ds,data)
               area = mask_data(ds,ds[area_name])
               data_avg = ( (data*area).sum(dim='ncol') / area.sum(dim='ncol') )
            #-------------------------------------------------------------------
            # adjust units
            if var[v]=='O3'       : data_avg = data_avg*1e6    # mol/mol => ppmv
            if var[v]=='BUTGWSPEC': data_avg = data_avg*86400. # m/s/s => m/s/day
            if var[v]=='utendepfd': data_avg = data_avg*86400. # m/s/s => m/s/day
         #----------------------------------------------------------------------
         if print_stats:
            hapy.print_stat(data_avg,name=f'{case_name[c]:40} {var[v]}',stat='nax',indent='    ',compact=True,fmt='e')
         #----------------------------------------------------------------------
         # convert to anomalies
         data_avg = data_avg - data_avg.mean(dim='time')
         # detrend in time
         fit = xr.polyval(data_avg['time'], data_avg.polyfit(dim='time', deg=1).polyfit_coefficients)
         data_avg = data_avg - fit
         #----------------------------------------------------------------------
         wavelet_spec = np.full([num_lev,num_period],np.nan)
         for k in range(num_lev):
            ( period, wavelet_spec[k,:] ) = get_psd_from_wavelet_pywt(data_avg.isel(lev=k).values)
         #----------------------------------------------------------------------
         ds_out = xr.Dataset( coords=data_avg.coords )
         ds_out['period']       = xr.DataArray(period,      coords={'period':period})
         ds_out['wavelet_spec'] = xr.DataArray(wavelet_spec,coords={'lev':pow_spec_lev,'period':period,})
         ds_out.to_netcdf(path=tmp_file,mode='w')
      else:
         tmp_ds = xr.open_dataset( tmp_file, use_cftime=True  )
         period       = tmp_ds['period'].values
         wavelet_spec = tmp_ds['wavelet_spec'].values
      #-------------------------------------------------------------------------
      wav_power_list.append( np.sqrt(wavelet_spec) )
      wav_period_list.append( period )

   #----------------------------------------------------------------------------
   clev = get_clev(var[v])
   if clev is None:
      data_min = np.min([np.nanmin(d) for d in wav_power_list])
      data_max = np.max([np.nanmax(d) for d in wav_power_list])
      clev = mticker.MaxNLocator(nbins=11).tick_values(data_min,data_max)

   if plot_diff:
      diff_list = [ wav_power_list[c] - wav_power_list[0] for c in range(1,num_case) ]
      diff_max = np.nanmax([np.nanmax(np.abs(d)) for d in diff_list])
      diff_clev = mticker.MaxNLocator(nbins=20, symmetric=True).tick_values(-diff_max,diff_max)

   for c in range(num_case):
      if plot_diff and c>0:
         plot_data.append( wav_power_list[c] - wav_power_list[0] )
         plot_clev.append( diff_clev )
         plot_cmap.append( cmocean.cm.diff )
         plot_is_diff.append( True )
      else:
         plot_data.append( wav_power_list[c] )
         plot_clev.append( clev )
         plot_cmap.append( cmocean.cm.balance )
         plot_is_diff.append( False )
      plot_period.append( wav_period_list[c] )
      plot_title.append( case_name[c] )

#---------------------------------------------------------------------------------------------------
# Create plot
#---------------------------------------------------------------------------------------------------
num_plot = len(plot_data)
nrows = int(np.ceil(num_plot/float(num_plot_col)))
ncols = num_plot_col

fig, axes = plt.subplots( nrows, ncols, figsize=(7*ncols, 3.2*nrows), squeeze=False, layout='constrained' )
axes_flat = axes.flatten()

cf_main = None
for ip in range(num_plot):
   ax = axes_flat[ip]

   cmap = plot_cmap[ip]
   norm = BoundaryNorm(plot_clev[ip], ncolors=cmap.N, extend='both')
   cf = ax.contourf( plot_period[ip], pow_spec_lev, plot_data[ip],
                     levels=plot_clev[ip], cmap=cmap, norm=norm, extend='both' )
   if not plot_is_diff[ip] and cf_main is None: cf_main = cf

   #----------------------------------------------------------------------------
   # add lines for dominant periods
   for f in ref_period_list:
      ax.axvline(f, color='gray', linestyle='--', linewidth=1.2)
   for p in ref_plev_list:
      ax.axhline(p, color='gray', linestyle='--', linewidth=1.2)

   #----------------------------------------------------------------------------
   # axes
   ax.set_yscale('log')
   ax.set_ylim(100,1) # reversed pressure axis
   ax.set_yticks(Y_tm_val)
   ax.set_yticklabels([str(y) for y in Y_tm_val])
   ax.set_ylabel('Pressure [mb]')
   ax.yaxis.set_minor_formatter(mticker.NullFormatter())

   ax.set_xlim(np.min(plot_period[ip]), np.max(plot_period[ip]))
   # ax.set_xlim(right=24) # temporarily limit axis to check high freq signals
   ax.set_xticks(X_tm_val)
   ax.set_xticklabels([str(x) for x in X_tm_val])
   for lbl,x in zip(ax.get_xticklabels(),X_tm_val):
      if x in X_tm_bold:
         lbl.set_fontweight('bold')
         lbl.set_fontsize(lbl.get_fontsize()*1.1)
   ax.set_xlabel('Period [months]')

   ax.set_title(plot_title[ip], loc='left', fontsize=10)

   if plot_is_diff[ip] or not use_common_label_bar:
      cb = fig.colorbar(cf, ax=ax, orientation='vertical', pad=0.02, fraction=0.04)
      cb.ax.tick_params(labelsize=8)

# hide unused axes
for idx in range(num_plot, len(axes_flat)):
   axes_flat[idx].set_visible(False)


if use_common_label_bar and cf_main is not None:
   cbar = fig.colorbar(cf_main, ax=axes_flat[:num_plot].tolist(), orientation='horizontal',
                       aspect=40, shrink=0.8)
   cbar.ax.tick_params(labelsize=8)
   # cbar.set_label(f'{yr1_loc}-{yr2_loc} Wavelet Power Spectrum', fontsize=10)
   cbar.set_label(f'Wavelet Power Spectrum', fontsize=10)

fig.savefig(fig_file, dpi=200, bbox_inches='tight')
plt.close(fig)

print(f'\n{fig_file}\n')
#---------------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------
