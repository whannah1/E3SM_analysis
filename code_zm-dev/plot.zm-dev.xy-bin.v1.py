import os, glob, xarray as xr, numpy as np, cmocean
import matplotlib.pyplot as plt, matplotlib.colors as mcolors
import hapy
host = hapy.get_host()
#-------------------------------------------------------------------------------
class Stop(Exception): pass
#-------------------------------------------------------------------------------
case,case_opts_list = [],[]
def add_case(case_in,**kwargs):
    case.append(case_in)
    case_opts = {}
    for k, val in kwargs.items(): case_opts[k] = val
    case_opts_list.append(case_opts)
#---------------------------------------------------------------------------------------------------
var,var_opts_list = [],[]
def add_var(**kwargs):
    # var.append(var_name)
    var_opts = {}
    for k, val in kwargs.items(): var_opts[k] = val
    # if 'str' not in var_opts: var_opts['str'] = var_name
    var_opts_list.append(var_opts)
#-------------------------------------------------------------------------------
if host=='olcf':

    # ### ZM F90 vs C++ comparison
    # tmp_path,tmp_sub = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch','run'
    # # scrip_file = os.getenv('HOME')+f'/E3SM/data_grid/ne30pg2_scrip.nc'
    # scrip_file = os.getenv('HOME')+f'/E3SM/data_grid/ne4pg2_scrip.nc'
    # # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne4pg2.NN_1.zm_rad_0', n='no zm_rad', clr='red', ls='solid', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne4pg2.NN_1.zm_rad_1', n='w/ zm_rad', clr='blue', ls='solid', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne30pg2.NN_4.zm_rad_0',          n='ctrl',      clr='black',   p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne30pg2.NN_4.zm_rad_1',          n='w/ zm_rad', clr='red',     p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne30pg2.NN_4.zm_rad_0.c0_0.001', n='c0=1.0e-3', clr='blue',    p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne30pg2.NN_4.zm_rad_0.c0_0.0001',n='c0=0.1e-3', clr='cyan',    p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne30pg2.NN_4.zm_rad_0.c0_0',     n='c0=0.0',    clr='green',   p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case('E3SM.2026-ZM-ICW-00.F2010xx-ZM.ne30pg2.NN_4.zm_rad_0.alt_zm_call_1',n='alt-ZM-order', clr='magenta', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # htype,first_file,num_files = 'output.daily.AVERAGE.nhours_x24',0,None
    # # htype,first_file,num_files = 'output.monthly.AVERAGE.nmonths_x1',0,12
    # lat1,lat2 = -30,30

    # # ZM baseline simulations
    # tmp_path,tmp_sub = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch','archive/atm/hist'
    # scrip_file = os.getenv('HOME')+f'/E3SM/data_grid/ne30pg2_scrip.nc'
    # # add_case('E3SM.2026-ZM-BASE-00.ne256pg2.NN_128.F2010-SCREAMv1',          n='ne256 noZM', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-BASE-00.ne256pg2.NN_128.F2010xx-ZM-CICE',         n='ne256 w/ZM', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-BASE-00.ne256pg2.NN_128.F2010xx-ZM-CICE.L128v3.6',n='ne256 w/ZM L128v3.6', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # prefix = 'E3SM.2026-ZM-BASE-01.ne256pg2.NN_256.F2010xx-ZM-CICE.COSP'
    # add_case(f'{prefix}',                            clr='red',     n='ne256+ZM', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case(f'{prefix}.L128v3.6',                   clr='green',   n='ne256+ZM+L128v4', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case(f'{prefix}.L128v3.6.phys_order_swap_1', clr='blue',    n='ne256+ZM+L128v4+swap', p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # htype,first_file,num_files = 'output.1da.AVERAGE.nhours_x24',0,73*5 # 5 years - make sure year 1 files are not present
    # htype,first_file,num_files = 'output.1da.AVERAGE.nhours_x24',73*3,73*1 # 1 year
    # lat1,lat2 = -30,30


    # # v4 baseline
    # tmp_path,tmp_sub = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch','run'
    # scrip_file = '/lustre/orion/cli115/proj-shared/hannah6/files_grid/ne30pg2_scrip.nc'
    # obs_root = '/lustre/orion/cli115/proj-shared/hannah6/obs_data/ERA5/diag_data_remap_ne30pg2'
    # add_case('E3SM.2026-v4-baseline-00.ne256pg2.20261105',n='20261105 baseline',p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # htype,first_file,num_files = 'output.1da_ne30pg2.AVERAGE',None,None
    # lat1,lat2 = -30,30

    # tmp_path,tmp_sub = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch','run'
    # scrip_file = '/lustre/orion/cli115/proj-shared/hannah6/files_grid/ne30pg2_scrip.nc'
    # add_case('E3SM.2026-ZM-DEV-03.ne30pg2',                         n='ctrl',                   p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.ftm_0.0001',              n='ftm_0.0001',             p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.ftm_0.0001.rhc0_T',       n='ftm_0.0001.rhc0_T',      p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.ftm_0.0001.rhc0_T.tc0_T', n='ftm_0.0001.rhc0_T.tc0_T',p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.ftm_1e-5',                n='ftm_1e-5',               p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.ftm_1e-5.rhc0_T',         n='ftm_1e-5.rhc0_T',        p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.ftm_1e-5.rhc0_T.tc0_T',   n='ftm_1e-5.rhc0_T.tc0_T',  p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.rhc0_T',                  n='rhc0_T',                 p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # add_case('E3SM.2026-ZM-DEV-03.ne30pg2.rhc0_T.tc0_T',            n='rhc0_T.tc0_T',           p=tmp_path,s=tmp_sub,scrip_file=scrip_file)
    # # htype = 'output.1da.AVERAGE.ndays_x'
    # htype = 'output.121hr.INSTANT.nhours_x121'
    # lat1,lat2 = -30,30

    tmp_path,tmp_sub = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch','run'
    scrip_file = '/lustre/orion/cli115/proj-shared/hannah6/files_grid/ne30pg2_scrip.nc'
    kwargs = {'p':tmp_path,'s':tmp_sub,'scrip_file':scrip_file}
    add_case('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_F',       n='pfrz_F.ovs_F',**kwargs)
    add_case('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_T',       n='pfrz_T.ovs_F',**kwargs)
    add_case('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_F.ovs_T', n='pfrz_F.ovs_T',**kwargs)
    add_case('E3SM.2026-ZM-DEV-05.ne30pg2.LEL.pfrz_T.ovs_T', n='pfrz_T.ovs_T',**kwargs)
    # htype,first_file,num_files = 'output.1ma.AVERAGE.nmonths_x1',None,12*5
    htype = 'output.121hr.INSTANT.nhours_x121'
    lat1,lat2 = -30,30


#-------------------------------------------------------------------------------
if host=='nersc':
    scratch_cpu = '/pscratch/sd/w/whannah/scream_scratch/pm-cpu'
    scratch_gpu = '/pscratch/sd/w/whannah/scream_scratch/pm-gpu'
    add_case('DP.2026-CTAL-GATE-01.arch_GPU.NN_04.ne67.lx_600km.dt_75.enable_zm_1',        n='dx= 3 km zm-ctl',clr='red',    ls='solid', p=scratch_gpu,s='run')
    htype = 'output.2D.1hr.INSTANT.nhours_x1'
    first_file,num_files = 20,None

#---------------------------------------------------------------------------------------------------

# add_var(x_var='VapWaterPath', y_var='precip_total_surf_mass_flux', str='precip vs VWP', \
#         htype=htype, xbin_min=20,xbin_max=64,use_log=False)

# add_var(x_var='precip_total_surf_mass_flux', y_var='LW_flux_up_at_model_top', str='OLR vs precip_total', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='zm_prec', y_var='LW_flux_up_at_model_top', str='OLR vs zm_prec', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='zm_prec', y_var='SW_flux_up_at_model_top', str='TOA SW up vs zm_prec', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)


add_var(x_var='zm_prec', y_var='zm_cape', str='zm_cape up vs zm_prec', \
        htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

add_var(x_var='zm_prec', y_var='zm_lel_klev', str='zm_lel_klev up vs zm_prec', \
        htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)


# add_var(x_var='precip_total_surf_mass_flux', y_var='wind_speed_10m', str='wspd_10m vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='precip_total_surf_mass_flux', y_var='ps', str='psfc vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='precip_total_surf_mass_flux', y_var='surf_sens_flux', str='SHF vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='precip_total_surf_mass_flux', y_var='LiqWaterPath', str='LWP vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)
# add_var(x_var='precip_total_surf_mass_flux', y_var='IceWaterPath', str='IWP vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='precip_total_surf_mass_flux', y_var='RainWaterPath', str='RWP vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='precip_total_surf_mass_flux', y_var='zm_activity', str='zm_activity vs precip', \
#     htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='VapWaterPath', y_var='zm_activity', str='zm_activity vs VWP', \
#         htype=htype, xbin_min=20,xbin_max=64,use_log=False)
# add_var(x_var='LiqWaterPath', y_var='zm_activity', str='zm_activity vs LWP', \
#     htype=htype, xbin_min=0.01,xbin_max=8,use_log=True)

# add_var(x_var='precip_total_surf_mass_flux', y_var='zm_prec', str='zm_prec (fraction) vs precip', \
#     htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='LiqWaterPath', y_var='wind_speed_10m', str='wspd_10m vs LWP', \
#         htype=htype, xbin_min=0.01,xbin_max=8,use_log=True)
# add_var(x_var='IceWaterPath', y_var='wind_speed_10m', str='wspd_10m vs IWP', \
#         htype=htype, xbin_min=0.01,xbin_max=8,use_log=True)

# add_var(x_var='ps', y_var='VapWaterPath', str='VWP vs ps', \
#         htype=htype, xbin_min=1007e2,xbin_max=1013e2,use_log=False)
# add_var(x_var='ps', y_var='LiqWaterPath', str='LWP vs ps', \
#         htype=htype, xbin_min=1007e2,xbin_max=1013e2,use_log=False)
# add_var(x_var='ps', y_var='RainWaterPath', str='RWP vs ps', \
#         htype=htype, xbin_min=1007e2,xbin_max=1013e2,use_log=False)
# add_var(x_var='ps', y_var='IceWaterPath', str='IWP vs ps', \
#         htype=htype, xbin_min=1007e2,xbin_max=1013e2,use_log=False)
# add_var(x_var='ps', y_var='omega', str='omega vs ps', \
#         htype=htype, xbin_min=1007e2,xbin_max=1013e2,use_log=False)

# add_var(x_var='omega', y_var='ps', str='ps vs min(omega)', \
#         htype=htype, xbin_min=-40,xbin_max=4,use_log=False)

# add_var(x_var='precip_total_surf_mass_flux', y_var='omega', str='omega vs precip', \
#         htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='zm_c0_sat_frac', y_var='zm_prec', str='zm_prec vs zm_c0_sat_frac', \
#     htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='zm_c0_rh_fac', y_var='zm_prec', str='zm_prec vs zm_c0_rh_fac', \
#     htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

# add_var(x_var='zm_c0_eff', y_var='zm_prec', str='zm_prec vs zm_c0_eff', \
#     htype=htype, xbin_min=0.1,xbin_max=1000,use_log=True)

#---------------------------------------------------------------------------------------------------

fig_file = 'figs_zm-dev/zm-dev.xy-bin.v1.png'
# tmp_file_head = 'data_temp/zm-dev.xy-bin.v2'

recalculate = True

plot_diff   = False
print_stats = True

num_plot_col = min(1,len(var_opts_list))
# num_plot_col = 2

# ncol_chunk_size = int(100e3)

#---------------------------------------------------------------------------------------------------
num_var,num_case = len(var_opts_list),len(case)
if 'first_file' not in globals(): first_file = None
if 'num_files'  not in globals(): num_files = None
#---------------------------------------------------------------------------------------------------
# set up figure objects - one panel per var pair, all cases overlaid
fdx,fdy=20,10
title_fontsize,legend_fontsize = 25,15
if 'num_plot_col' in locals():
    num_plot_row = int(np.ceil(num_var/float(num_plot_col)))
    figsize = (fdx*num_plot_col, fdy*num_plot_row)
    fig, axs = plt.subplots( num_plot_row, num_plot_col, figsize=figsize, squeeze=False )
else:
    figsize = (fdx, fdy*num_var)
    fig, axs = plt.subplots( num_var, 1, figsize=figsize, squeeze=False )
#---------------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------
data_list_list = []
for v in range(num_var):
    var_opts = var_opts_list[v]
    x_var_name = var_opts['x_var']
    y_var_name = var_opts['y_var']
    var_str = var_opts['str'] if 'str' in var_opts else f'{y_var_name} vs {x_var_name}'
    hapy.print_line()
    print(' '*2+f'var: {hapy.tclr.GREEN}{x_var_name}{hapy.tclr.END} / {hapy.tclr.GREEN}{y_var_name}{hapy.tclr.END}')
    #----------------------------------------------------------------------------
    data_list = []
    bins_list = []
    #----------------------------------------------------------------------------
    for c in range(num_case):
        case_opts = case_opts_list[c]
        print('\n'+' '*4+f'case: {hapy.tclr.CYAN}{case[c]}{hapy.tclr.END}')
        # tmp_file = f'{tmp_file_head}.{case[c]}.{var[v]}.f0_{first_file}.nf_{num_files}.nc'
        # print(' '*4+f'case: {hapy.tclr.CYAN}{case[c]}{hapy.tclr.END}  =>  {tmp_file}')
        #-------------------------------------------------------------------------
        if recalculate:
        # if True:
            #-------------------------------------------------------------------
            case_dir = case_opts['p']
            case_sub = case_opts['s']
            htype    = var_opts['htype']
            #-------------------------------------------------------------------
            def get_file_list(file_path):
                global first_file,num_files
                file_list = sorted(glob.glob(file_path))
                if first_file is not None: file_list = file_list[first_file:]
                if num_files  is not None: file_list = file_list[:num_files]
                if file_list==[]:
                    print('ERROR: file list is empty?')
                    print(f'file_path: {file_path}')
                    print(f'file_list: {file_list}')
                    exit()
                return file_list
            #-------------------------------------------------------------------
            file_list = get_file_list(f'{case_dir}/{case[c]}/{case_sub}/*{htype}*')
            #-------------------------------------------------------------------
            ds = xr.open_mfdataset( file_list )
            #-------------------------------------------------------------------
            # x_da = ds[ var_opts['x_var'] ]
            # y_da = ds[ var_opts['y_var'] ]

            if var_opts['x_var']=='omega':
                htype_3D = 'output.scream.3D.1hr.INSTANT.nhours_x1'
                file_list = get_file_list(f'{case_dir}/{case[c]}/{case_sub}/*{htype_3D}*')
                ds_3D = xr.open_mfdataset( file_list )
                # x_da = ds_3D[ var_opts['x_var'] ].min(dim='lev')
                x_da = ds_3D[ var_opts['x_var'] ].mean(dim='lev')
            else:
                x_da = ds[ var_opts['x_var'] ]

            if var_opts['y_var']=='omega':
                htype_3D = 'output.scream.3D.1hr.INSTANT.nhours_x1'
                file_list = get_file_list(f'{case_dir}/{case[c]}/{case_sub}/*{htype_3D}*')
                ds_3D = xr.open_mfdataset( file_list )
                y_da = ds_3D[ var_opts['y_var'] ].min(dim='lev')
            elif var_opts['y_var']=='zm_prec' and var_opts['x_var']=='precip_total_surf_mass_flux':
                # convert ZM precip into fraction of total
                prec_tot = ds['precip_total_surf_mass_flux']
                y_da = ds[ var_opts['y_var'] ] / prec_tot.where(np.abs(prec_tot)<1e30)
            else:
                y_da = ds[ var_opts['y_var'] ]
            #-------------------------------------------------------------------
            # EAMxx writes fill values (3.4028236e+33) without a _FillValue
            # attribute (e.g. precip on the initial output step), so xarray
            # does not mask them - mask explicitly before binning
            x_da = x_da.where(np.abs(x_da)<1e30)
            y_da = y_da.where(np.abs(y_da)<1e30)
            #-------------------------------------------------------------------
            if 'prec' in var_opts['x_var']: x_da = x_da *86400.*1e3
            #-------------------------------------------------------------------
            def avg_wgt(da,wgt,dim='ncol'):
                return ( (da*wgt).sum(dim=dim,drop=True) / wgt.sum(dim=dim,drop=True) )
            #----------------------------------------------------------------------
            if 'lat1' in locals() or 'lon1' in locals():
               lat = ds['lat'].isel(time=0,missing_dims='ignore')
               lon = ds['lon'].isel(time=0,missing_dims='ignore')
               ncol = ds['ncol']
               mask = xr.DataArray( np.ones([len(ncol)],dtype=bool), coords=[('ncol', ncol.values)], dims='ncol' )
               if 'lat1' in locals(): mask = mask & (lat>=lat1) & (lat<=lat2)
               if 'lon1' in locals(): mask = mask & (lon>=lon1) & (lon<=lon2)
               mask.load()
               x_da = x_da.where(mask,drop=True)
               y_da = y_da.where(mask,drop=True)
               # area = area.where(mask,drop=True)
            #-------------------------------------------------------------------
            x_da.load()
            y_da.load()
            #-------------------------------------------------------------------
            if print_stats:
                hapy.print_stat(x_da,name=f'{x_var_name:30}',indent=' '*4)
                hapy.print_stat(y_da,name=f'{y_var_name:30}',indent=' '*4)
            #-------------------------------------------------------------------
            if 'ncol' in x_da.dims and 'ncol' in y_da.dims:
                x_da = x_da.stack(sample=('time','ncol'))
                y_da = y_da.stack(sample=('time','ncol'))
                mean_dim = 'sample'
            else:
                mean_dim = 'time'
            #-------------------------------------------------------------------
            if 'xbin_min' in var_opts:
                xbin_min = var_opts['xbin_min']
            else:
                xbin_min = x_da.where(x_da > 0).min().values

            if 'xbin_max' in var_opts:
                xbin_max = var_opts['xbin_max']
            else:
                xbin_max = x_da.max().values

            if 'use_log' in var_opts and var_opts['use_log']==True:
                bins = np.logspace(np.log10(xbin_min), np.log10(xbin_max), 40)
            else:
                bins = np.linspace(xbin_min, xbin_max, 40)

            y_da_binned = y_da.groupby_bins(x_da, bins=bins).mean(dim=mean_dim)
            # y_da_binned = x_da.groupby_bins(x_da, bins=bins).count() / x_da.count() # just for a test

            y_da_binned = y_da_binned.rename({f'{x_var_name}_bins':'bins'})

            xbin_coord = y_da_binned['bins']
            xlft_edges = np.array([b.left  for b in xbin_coord.values])
            xrgt_edges = np.array([b.right for b in xbin_coord.values])
            xbin_edges = np.append(xlft_edges, xrgt_edges[-1])
            #-------------------------------------------------------------------
        #    # Write to file
        #    if os.path.isfile(tmp_file) : os.remove(tmp_file)
        #    tmp_ds = xr.Dataset()
        #    tmp_ds[var[v]] = data
        #    tmp_ds.to_netcdf(path=tmp_file,mode='w')
        # else:
        #    tmp_ds = xr.open_dataset( tmp_file )
        #    data = tmp_ds[var[v]]
        #-----------------------------------------------------------------------
        # # adjust units
        # if 'unit_fac' in var_opts:
        #     if var_opts['unit_fac']:
        #         y_da_binned = y_da_binned*var_opts['unit_fac']
        #-----------------------------------------------------------------------
        # if print_stats: hapy.print_stat(y_da_binned,compact=True)
        #-----------------------------------------------------------------------
        data_list.append( y_da_binned.values )
        bins_list.append( xbin_edges )
    #----------------------------------------------------------------------------
    # Create plot - single panel, all cases overlaid

    ip = v

    #----------------------------------------------------------------------------
    for c in range(num_case):
        data_list[c] = np.ma.masked_where(data_list[c]==0, data_list[c])
    #----------------------------------------------------------------------------
    if plot_diff:
        for c in range(1,num_case): data_list[c] = data_list[c] - data_list[0]
    #----------------------------------------------------------------------------
    if 'num_plot_col' in locals():
        ax = axs[ ip//num_plot_col, ip%num_plot_col ]
    else:
        ax = axs[v, 0]

    ax.set_title(var_str,             fontsize=title_fontsize, loc='right')
    ax.set_xlabel(var_opts['x_var'],  fontsize=title_fontsize)
    ax.set_ylabel(var_opts['y_var'],  fontsize=title_fontsize)
    ax.tick_params(axis='both',       labelsize=title_fontsize)

    ymin = np.nanmin([np.nanmin(d) for d in data_list])
    ymax = np.nanmax([np.nanmax(d) for d in data_list])
    ymrg = (ymax - ymin) * 0.05
    ax.set_ylim(ymin - ymrg, ymax + ymrg)

    if 'use_log' in var_opts and var_opts['use_log']==True: ax.set_xscale('log')

    ax.axhline(0, color='k', linewidth=0.8, linestyle='--')

    for c in range(num_case):
        linestyle = case_opts_list[c].get('ls', None)
        data = data_list[c]
        bins = bins_list[c]
        bin_centers = 0.5*(bins[:-1]+bins[1:])
        clr   = case_opts_list[c].get('clr', None)
        label = case_opts_list[c]['n'] if (not plot_diff or c==0) else f"{case_opts_list[c]['n']} (diff)"
        ax.plot( bin_centers, data, color=clr, label=label, linestyle=linestyle )

    ax.legend(fontsize=legend_fontsize)

#---------------------------------------------------------------------------------------------------
# Finalize plot
fig.savefig(fig_file, dpi=100, bbox_inches='tight')
plt.close(fig)
print(f'\n{fig_file}\n')
#---------------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------