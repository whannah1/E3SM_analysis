import os, subprocess as sp, hapy
host = hapy.get_host()
#---------------------------------------------------------------------------------------------------
'''
# # OLCF
# GRID_ROOT=/lustre/orion/cli115/proj-shared/hannah6/files_grid
# MAPS_ROOT=/lustre/orion/cli115/proj-shared/hannah6/files_map

# ALCF
GRID_ROOT=/lus/flare/projects/E3SM_Dec/whannah/files_grid
MAPS_ROOT=/lus/flare/projects/E3SM_Dec/whannah/files_map


ncremap -G ttl='ERA5 0.25 degree grid'#latlon=721,1440#snwe=-90,90,-0.125,359.875#lat_typ=cap#lat_drc=n2s#lon_typ=grn_ctr -g ${GRID_ROOT}/scrip_ERA5_721x1440.nc

DST_NE=45
SRC_GRID=${GRID_ROOT}/scrip_ERA5_721x1440.nc
DST_GRID=${GRID_ROOT}/ne${DST_NE}pg2_scrip.nc

MAP_ALG=traave
MAP_FILE=${MAPS_ROOT}/map_721x1440_to_ne${DST_NE}pg2_${MAP_ALG}.nc

# generate map file
ncremap -a ${MAP_ALG} --src_grd=${SRC_GRID} --dst_grd=${DST_GRID} -m ${MAP_FILE}

'''
#---------------------------------------------------------------------------------------------------
if host=='olcf':
  src_root = '/lustre/orion/cli115/world-shared/e3sm/diagnostics/observations/Atm/time-series/ERA5'
  dst_root = '/lustre/orion/cli115/proj-shared/hannah6/obs_data/ERA5'
  map_root = '/lustre/orion/cli115/proj-shared/hannah6/files_map'
if host=='alcf':
  src_root = '/lus/flare/projects/E3SMinput/diagnostics/observations/Atm/time-series/ERA5'
  dst_root = '/lus/flare/projects/E3SM_Dec/whannah/obs_data/ERA5'
  map_root = '/lus/flare/projects/E3SM_Dec/whannah/files_map'
# if host=='nersc':
#   src_root = ???
#   dst_root = ???
#   map_root = ???
# if host=='lcrc':
#---------------------------------------------------------------------------------------------------
dst_grid = 'ne45pg2' # ne30pg2 / ne45pg2
dst_sub = f'diag_data_remap_{dst_grid}'
map_alg = 'traave'


map_file = f'{map_root}/map_721x1440_to_{dst_grid}_{map_alg}.nc'

var_list = []
# var_list.append('sp')
# var_list.append('t2m')
# var_list.append('tas')
# var_list.append('ua')
# var_list.append('tp')
var_list.append('rlut')
var_list.append('rsut')
#---------------------------------------------------------------------------------------------------
if not os.path.exists(f'{dst_root}/{dst_sub}'): os.makedirs(f'{dst_root}/{dst_sub}',exist_ok=True)
#---------------------------------------------------------------------------------------------------
for var in var_list: 
  
  src_file = f'{src_root}/{var}_197901_201912.nc'

  dst_file = src_file.replace(src_root,f'{dst_root}/{dst_sub}').replace('.nc',f'.remap_{dst_grid}.nc')

  cmd = f'ncremap'
  # cmd +=f' --overwrite' # doesn't work?
  cmd +=f' --map={map_file}'
  cmd +=f' --in_fl={src_file}'
  cmd +=f' --out_fl={dst_file}'

  print(f'\n  {hapy.tclr.GREEN}{cmd}{hapy.tclr.END}\n')

  try:
    sp.check_output(cmd,shell=True,universal_newlines=True)
  except sp.CalledProcessError as error:
    print(error.output)
    exit()

#---------------------------------------------------------------------------------------------------
'''
clivi:long_name = "Ice Water Path" ;
clt:long_name = "Total Cloud Fraction" ;
clwvi:long_name = "Condensed Water Path" ;
cp:long_name = "Convective precipitation" ;
d2m:long_name = "2 metre dewpoint temperature" ;
e:long_name = "Evaporation" ;
latitude:long_name = "latitude" ;
longitude:long_name = "longitude" ;
time:long_name = "time" ;
evspsbl:long_name = "Evaporation" ;
hfls:long_name = "Surface Upward Latent Heat Flux" ;
hfss:long_name = "Surface Upward Sensible Heat Flux" ;
hur:long_name = "Relative Humidity" ;
hus:long_name = "Specific Humidity" ;
lsp:long_name = "Large-scale precipitation" ;
pr:long_name = "Precipitation" ;
prc:long_name = "Convective Precipitation" ;
prsn:long_name = "Snowfall Flux" ;
prw:long_name = "Water Vapor Path" ;
ps:long_name = "Surface Air Pressure" ;
psl:long_name = "Sea Level Pressure" ;
rlds:long_name = "Surface Downwelling Longwave Radiation" ;
rlus:long_name = "Surface Upwelling Longwave Radiation" ;
rlut:long_name = "TOA Outgoing Longwave Radiation" ;
rlutcs:long_name = "TOA Outgoing Clear-Sky Longwave Radiation" ;
ro:long_name = "Runoff" ;
rsds:long_name = "Surface Downwelling Shortwave Radiation" ;
rsdt:long_name = "TOA Incident Shortwave Radiation" ;
rsus:long_name = "Surface Upwelling Shortwave Radiation" ;
rsut:long_name = "TOA Outgoing Shortwave Radiation" ;
rsutcs:long_name = "TOA Outgoing Clear-Sky Shortwave Radiation" ;
si10:long_name = "10 metre wind speed" ;
sp:long_name = "Surface pressure" ;
t2m:long_name = "2 metre temperature" ;
ta:long_name = "Air Temperature" ;
tas:long_name = "Near-Surface Air Temperature" ;
tauu:long_name = "Surface Downward Eastward Wind Stress" ;
tauv:long_name = "Surface Downward Northward Wind Stress" ;
tp:long_name = "Total precipitation" ;
tro3:long_name = "Mole Fraction of O3" ;
ts:long_name = "Surface Temperature" ;
ua:long_name = "Eastward Wind" ;
uas:long_name = "Eastward Near-Surface Wind" ;
va:long_name = "Northward Wind" ;
vas:long_name = "Northward Near-Surface Wind" ;
vimd:long_name = "Vertically integrated moisture divergence" ;
wap:long_name = "omega (=dp/dt)" ;
zg:long_name = "Geopotential Height" ;
'''