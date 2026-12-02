#!/usr/bin/env python3
"""
3D volumetric render of the cloud field over the high-res region of a
SCREAM CONUS-RRM simulation, intended as "eye-candy" (proposal covers, etc).

No VTK/pyvista needed - this is a small self-contained ray-marcher (numba):
  - extinction from qc/qi/qr (effective-radius optics, beta = 3/2 LWC/(rho r_e))
  - sun shadowing via a precomputed optical-depth-to-sun volume
  - cheap multiple-scattering approximation (Wrenninge 2013 "octaves")
  - dual-lobe Henyey-Greenstein phase (silver linings when backlit)
  - sky ambient from optical depth above each voxel
  - ground = model topography, colored by ELM evaporative fraction
    (humid/vegetated -> green, arid -> tan), with cloud shadows + state lines
  - optional low-level haze (aerial perspective)
Sun position is computed from the actual date/time of the snapshot.

The expensive data extraction step (reading ~10 GB of 3D native-grid output)
is cached, so re-rendering with different camera/lighting settings is fast.

Output is an RGBA png with transparent background (for compositing over e.g.
the globe from plot.eye-candy.2026-conus-globe.v1.py) and an opaque preview.

USAGE (OLCF riker/andes, ~256 cores is plenty; first call does extraction):
  micromamba activate ux_env
  python code_eye-candy/plot.eye-candy.2026-conus-3d-clouds.v1.py
  python code_eye-candy/plot.eye-candy.2026-conus-3d-clouds.v1.py --view line
  python code_eye-candy/plot.eye-candy.2026-conus-3d-clouds.v1.py \
      --bearing 135 --elev 20 --zoom 1.3 --width 2400 --height 1600
"""
import os, sys, glob, time, argparse, datetime
import numpy as np, netCDF4 as nc, cftime
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, maximum_filter
from numba import njit, prange
from PIL import Image
#-------------------------------------------------------------------------------
run_root  = '/lustre/orion/cli115/proj-shared/brhillman/e3sm_scratch/conus1024x2v1pg2_RRSwISC6to18E3r5.F2010-SCREAMv1.with-3d-turbulence.20260929/run'
case      = 'conus1024x2v1pg2_RRSwISC6to18E3r5.F2010-SCREAMv1.with-3d-turbulence.20260929'
topo_file = '/lustre/orion/cli115/world-shared/e3sm/2026-INCITE-CONUS-RRM/files_topo/USGS-topo_2026-incite-conus-1024x2-np4_smoothedx6t_20251121.nc'
cache_root= '/lustre/orion/cli115/proj-shared/hannah6/files_tmp/eye-candy-3d'
fig_root  = 'figs_eye-candy'

Re = 6371.0  # km

# camera presets: (target lon, lat, z[km]), bearing from target to camera
# [deg clockwise from N], camera elevation angle [deg], zoom (>1 = closer), fov [deg],
# vertical exaggeration (a 17 km deep atmosphere over a ~1600 km box reads as a
# flat sheet without it)
view_presets = {
    'overview': dict(target=None,                bearing=170., elev=32., zoom=1.00, fov=35., vexag=4.),
    'oblique' : dict(target=None,                bearing=150., elev=14., zoom=1.35, fov=35., vexag=4.),
    'backlit' : dict(target=None,                bearing= 95., elev=18., zoom=1.25, fov=35., vexag=4.),
    # mid-range view framed on the KS/OK convective line at 00Z
    'line'    : dict(target=(-98.8,37.0,4.0),    bearing=200., elev=18., zoom=None, fov=38., dist=900., vexag=3.),
    # looking east across the Rockies cumulus field toward the convective line (tuned for 2011-05-20 19Z)
    'west'    : dict(target=None,                bearing=235., elev=22., zoom=1.30, fov=35., vexag=4.),
    'west-close': dict(target=(-99.0,34.5,4.0),  bearing=250., elev=16., zoom=None, fov=38., dist=800., vexag=3.),
}
#-------------------------------------------------------------------------------
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--time',     default='2011-05-20 19:00', help='UTC snapshot "YYYY-MM-DD HH:MM" (3D output every 30 min)')
p.add_argument('--extent',   default='-107,-93,30,40', metavar='lon1,lon2,lat1,lat2')
p.add_argument('--dx',       type=float, default=1.0,  help='horizontal voxel size [km]')
p.add_argument('--dz',       type=float, default=0.1,  help='vertical voxel size [km]')
p.add_argument('--ztop',     type=float, default=17.0, help='volume top [km]')
p.add_argument('--view',     default='west', choices=list(view_presets.keys()))
p.add_argument('--target',   default=None, metavar='lon,lat,z_km', help='override look-at point')
p.add_argument('--bearing',  type=float, default=None, help='override camera bearing from target [deg]')
p.add_argument('--elev',     type=float, default=None, help='override camera elevation angle [deg]')
p.add_argument('--zoom',     type=float, default=None, help='override zoom (1 = whole box fits)')
p.add_argument('--dist',     type=float, default=None, help='override camera distance [km]')
p.add_argument('--fov',      type=float, default=None, help='override vertical field of view [deg]')
p.add_argument('--width',    type=int,   default=3600)
p.add_argument('--height',   type=int,   default=2400)
p.add_argument('--spp',      type=int,   default=2,    help='samples per pixel (jittered antialiasing)')
p.add_argument('--sun',      default=None, metavar='az,el', help='override sun azimuth,elevation [deg]')
p.add_argument('--ext-scale',type=float, default=1.0,  help='multiply cloud extinction (denser/wispier look)')
p.add_argument('--ext-min',  type=float, default=1.0,  help='subtract this extinction [1/km] (clears thin haze between cells)')
p.add_argument('--ice-scale',type=float, default=0.35,  help='extra scaling of ice extinction (thin out cirrus/anvils)')
p.add_argument('--ambient',  type=float, default=0.15, help='sky ambient light on clouds (higher = softer shadows)')
p.add_argument('--ms-a',     type=float, default=0.7,  help='multiple-scattering octave energy factor')
p.add_argument('--ms-b',     type=float, default=0.5,  help='multiple-scattering octave extinction factor')
p.add_argument('--exposure', type=float, default=None, help='fixed exposure (default: auto)')
p.add_argument('--haze',     type=float, default=1.0,  help='aerial perspective strength (0 = off)')
p.add_argument('--edge-fade',type=float, default=0.0,  help='taper clouds within this many km of lateral edges')
p.add_argument('--ground-field', default='natural', choices=['natural','t2m','t2m-anom'],
               help='ground coloring: model "true color", 2 m temperature, or 2 m temperature anomaly\n'
                    '(lapse-rate adjusted, minus ~150 km local mean: highlights convective cold pools)')
p.add_argument('--t2m-cmap', default=None, help='matplotlib colormap for t2m ground (default RdYlBu_r / RdBu_r)')
p.add_argument('--t2m-range', default=None, metavar='lo,hi', help='color range [C or K anomaly] for t2m fields')
p.add_argument('--rain-glow', action='store_true', help='render rain (qr) as a separate glowing blue volume seen through the cloud')
p.add_argument('--rain-scale', type=float, default=0.5, help='rain-glow: scale rain extinction (opacity of the blue)')
p.add_argument('--rain-bright',type=float, default=1.0, help='rain-glow: brightness of the blue emission')
p.add_argument('--rain-color', default='40,120,255', metavar='r,g,b', help='rain-glow: sRGB color of the rain volume')
p.add_argument('--ground-gain',type=float, default=0.6, help='scale ground albedo (darker ground under high sun)')
p.add_argument('--preview',  action='store_true', help='quick look: 1/2.4 size, 1 spp, write only the .preview.jpg')
p.add_argument('--no-ground',action='store_true', help='clouds only (transparent ground)')
p.add_argument('--no-borders',action='store_true')
p.add_argument('--vexag',    type=float, default=None, help='vertical exaggeration of the whole scene (default: per view preset)')
p.add_argument('--suffix',   default='')
args = p.parse_args()
if args.preview:
    args.width, args.height, args.spp = int(args.width/2.4), int(args.height/2.4), 1
vexag = args.vexag if args.vexag is not None else view_presets[args.view].get('vexag', 1.0)
#-------------------------------------------------------------------------------
lon1,lon2,lat1,lat2 = [float(v) for v in args.extent.split(',')]
when = datetime.datetime.strptime(args.time, '%Y-%m-%d %H:%M')
lon0, lat0 = 0.5*(lon1+lon2), 0.5*(lat1+lat2)
coslat0 = np.cos(np.deg2rad(lat0))
def proj(lon, lat):
    """local equirectangular projection [km], origin at the SW corner of the box"""
    x = Re*coslat0*np.deg2rad(lon-lon1)
    y = Re*np.deg2rad(lat-lat1)
    return x, y
Lx, Ly = proj(lon2, lat2)
nx, ny, nz = int(round(Lx/args.dx)), int(round(Ly/args.dx)), int(round(args.ztop/args.dz))
dx, dz = Lx/nx, args.ztop/nz   # exact spacing so the box edges line up
dy = Ly/ny
tstamp = when.strftime('%Y-%m-%d_%H%M')
os.makedirs(cache_root, exist_ok=True); os.makedirs(fig_root, exist_ok=True)
cache_file = (f'{cache_root}/vol.{tstamp}.{lon1:g}_{lon2:g}_{lat1:g}_{lat2:g}'
              f'.dx{args.dx:g}.dz{args.dz:g}.ztop{args.ztop:g}.npz')
print(f'\n  time      : {args.time} UTC')
print(f'  box       : lon {lon1}:{lon2}  lat {lat1}:{lat2}  -> {Lx:.0f} x {Ly:.0f} km')
print(f'  volume    : {nx} x {ny} x {nz} = {nx*ny*nz/1e6:.0f}M voxels')
print(f'  cache     : {cache_file}')
#===============================================================================
# data extraction
#===============================================================================
def find_file_time(var, stream):
    """file + time index containing the requested snapshot"""
    pat = f'{run_root}/{case}.eamxx.{var}.{stream}.*.nc'
    for f in sorted(glob.glob(pat)):
        with nc.Dataset(f) as ds:
            tv = ds['time']
            target = cftime.date2num(cftime.DatetimeNoLeap(when.year,when.month,when.day,when.hour,when.minute),
                                     tv.units, calendar=tv.calendar)
            hit = np.where(np.abs(tv[:]-target) < 1e-4)[0]
            if len(hit)>0: return f, int(hit[0])
    raise FileNotFoundError(f'no {var} ({stream}) output at {args.time}')

@njit(parallel=True)
def build_volume(ind, wgt, zcol, bcol, zsfc, nz, dz, out):
    """IDW horizontally + linear in z from native columns onto the regular grid
       zcol/bcol are (ncol,nlev) with lev 0 = model top (z decreasing)"""
    nlev = zcol.shape[1]
    for p_ in prange(ind.shape[0]):
        for k in range(ind.shape[1]):
            j = ind[p_,k]; w = wgt[p_,k]
            l = nlev-1
            for iz in range(nz):
                z = (iz+0.5)*dz
                if z < zsfc[j]: continue
                if z >= zcol[j,0]: break
                if z <= zcol[j,nlev-1]:
                    v = bcol[j,nlev-1]
                else:
                    while l > 0 and zcol[j,l-1] < z: l -= 1
                    za = zcol[j,l]; zb = zcol[j,l-1]
                    f = (z-za)/(zb-za)
                    v = bcol[j,l]*(1.-f) + bcol[j,l-1]*f
                out[p_,iz] += w*v

def extract():
    t0 = time.time()
    f_qc, it = find_file_time('qc', 'INSTANT.nmins_x30')
    with nc.Dataset(f_qc) as ds:
        lat = ds['lat'][:].data; lon = ds['lon'][:].data
        hyam = ds['hyam'][:].data.astype(np.float64); hybm = ds['hybm'][:].data.astype(np.float64)
    lon = np.where(lon>180, lon-360, lon)
    pad = 0.15
    sel = np.where((lon>lon1-pad)&(lon<lon2+pad)&(lat>lat1-pad)&(lat<lat2+pad))[0]
    i0, i1 = sel.min(), sel.max()
    # RRM column ordering is element-based, so the box is a handful of
    # contiguous index runs - read each run as one contiguous hyperslab
    brk = np.where(np.diff(sel) > 50000)[0]
    runs = list(zip(np.r_[0, brk+1], np.r_[brk+1, len(sel)]))
    print(f'  columns   : {len(sel)} in {len(runs)} index runs (range {i0}:{i1})')
    def read_cols(v, tidx=None):
        out = []
        for a_, b_ in runs:
            j0, j1 = sel[a_], sel[b_-1]
            blk = v[tidx, j0:j1+1, ...] if tidx is not None else v[j0:j1+1]
            out.append(blk[sel[a_:b_]-j0])
        return np.ascontiguousarray(np.concatenate(out))
    def rd(var, stream):
        f, itt = find_file_time(var, stream)
        print(f'    reading {var:6s} {os.path.basename(f)[len(case)+1:]} [{itt}]', flush=True)
        with nc.Dataset(f) as ds:
            ds.set_auto_mask(False)
            return read_cols(ds[var], itt)
    qc = rd('qc','INSTANT.nmins_x30'); qi = rd('qi','INSTANT.nmins_x30'); qr = rd('qr','INSTANT.nmins_x30')
    T  = rd('T_mid','INSTANT.nmins_x30')
    ps = rd('ps','INSTANT.nmins_x5')
    pm = hyam[None,:]*1e5 + hybm[None,:]*ps[:,None]
    rho = pm/(287.04*T)                                   # kg/m3
    re_c, re_i, re_r = 10e-6, 30e-6, 500e-6              # effective radii [m]
    beta_l = (1.5e3*rho*(qc/(1000.*re_c))).astype(np.float32)   # 1/km
    beta_r = (1.5e3*rho*(qr/(1000.*re_r))).astype(np.float32)
    beta_i = (1.5e3*rho*(qi/(917.*re_i))).astype(np.float32)
    del qc, qi, qr, T, pm, rho
    zmid = rd('z_mid','INSTANT.nmins_x30')/1e3            # km above sea level
    with nc.Dataset(topo_file) as ds:
        ds.set_auto_mask(False)
        zsfc = (read_cols(ds['PHIS'])/9.80616/1e3).astype(np.float32)
    elm = sorted(glob.glob(f'{run_root}/{case}.elm.h1.*.nc'))[-1]   # first file (t=0) holds init values
    with nc.Dataset(elm) as ds:
        ds.set_auto_mask(False)
        lf = read_cols(ds['landfrac'])
        lh = read_cols(ds['EFLX_LH_TOT'], 0); sh = read_cols(ds['FSH'], 0)
    lf = np.where(lf>1, 0, lf)
    ef = np.where((lf>0.5)&(lh<1e30)&(sh<1e30), lh/np.maximum(lh+sh, 1.0), np.nan)
    ef = np.clip(np.nan_to_num(ef, nan=0.5), 0, 1)
    #---------------------------------------------------------------------------
    print('  regridding to regular volume...', flush=True)
    xc, yc = proj(lon[sel], lat[sel])
    tree = cKDTree(np.c_[xc, yc])
    gx = (np.arange(nx)+0.5)*dx; gy = (np.arange(ny)+0.5)*dy
    GX, GY = np.meshgrid(gx, gy, indexing='ij')
    d, ind = tree.query(np.c_[GX.ravel(), GY.ravel()], k=4, workers=-1)
    w = 1.0/(d+0.05*dx)**2; w = (w/w.sum(axis=1, keepdims=True)).astype(np.float32)
    zmid = zmid.astype(np.float32)
    vol_l = np.zeros((nx*ny, nz), np.float32); build_volume(ind, w, zmid, beta_l, zsfc, nz, dz, vol_l)
    vol_i = np.zeros((nx*ny, nz), np.float32); build_volume(ind, w, zmid, beta_i, zsfc, nz, dz, vol_i)
    vol_r = np.zeros((nx*ny, nz), np.float32); build_volume(ind, w, zmid, beta_r, zsfc, nz, dz, vol_r)
    vol_l = vol_l.reshape(nx, ny, nz); vol_i = vol_i.reshape(nx, ny, nz); vol_r = vol_r.reshape(nx, ny, nz)
    terr = (w*zsfc[ind]).sum(1).reshape(nx, ny).astype(np.float32)
    land = (w*lf[ind]).sum(1).reshape(nx, ny).astype(np.float32)
    efg  = (w*ef[ind]).sum(1).reshape(nx, ny).astype(np.float32)
    # zero out anything below ground (IDW can smear across steep terrain)
    zc = (np.arange(nz)+0.5)*dz
    below = zc[None,None,:] < terr[:,:,None]
    vol_l[below] = 0.; vol_i[below] = 0.; vol_r[below] = 0.
    np.savez(cache_file, beta_liq=vol_l, beta_ice=vol_i, beta_rain=vol_r, terr=terr, land=land, ef=efg)
    print(f'  extraction done in {time.time()-t0:.0f}s')

def extract_sfc(var, stream='INSTANT.nmins_x5'):
    """IDW a native 2D field onto the volume's horizontal grid (small separate cache)"""
    f_sfc = cache_file.replace('/vol.', f'/sfc.{var}.')
    if os.path.exists(f_sfc): return np.load(f_sfc)['v']
    f, it = find_file_time(var, stream)
    print(f'  reading {var} {os.path.basename(f)[len(case)+1:]} [{it}]', flush=True)
    with nc.Dataset(f) as ds:
        ds.set_auto_mask(False)
        lat = ds['lat'][:]; lon = ds['lon'][:]; lon = np.where(lon>180, lon-360, lon)
        pad = 0.15
        sel = np.where((lon>lon1-pad)&(lon<lon2+pad)&(lat>lat1-pad)&(lat<lat2+pad))[0]
        brk = np.where(np.diff(sel) > 50000)[0]
        vals = []
        for a_, b_ in zip(np.r_[0, brk+1], np.r_[brk+1, len(sel)]):
            j0, j1 = sel[a_], sel[b_-1]
            vals.append(ds[var][it, j0:j1+1][sel[a_:b_]-j0])
        vals = np.concatenate(vals)
    xc, yc = proj(lon[sel], lat[sel])
    gx = (np.arange(nx)+0.5)*dx; gy = (np.arange(ny)+0.5)*dy
    GX, GY = np.meshgrid(gx, gy, indexing='ij')
    d, ind = cKDTree(np.c_[xc, yc]).query(np.c_[GX.ravel(), GY.ravel()], k=4, workers=-1)
    w = 1.0/(d+0.05*dx)**2; w = w/w.sum(axis=1, keepdims=True)
    v = (w*vals[ind]).sum(1).reshape(nx, ny).astype(np.float32)
    np.savez(f_sfc, v=v)
    return v

if not os.path.exists(cache_file): extract()
cache = np.load(cache_file)
if 'beta_rain' not in cache.files:     # old cache: rain was lumped into beta_liq
    print('  old-format cache (no separate rain) - re-extracting'); extract(); cache = np.load(cache_file)
beta = cache['beta_liq'] + np.float32(args.ice_scale)*cache['beta_ice']
if args.rain_glow:
    rain = cache['beta_rain']*np.float32(args.rain_scale)
else:
    beta = beta + cache['beta_rain']; rain = np.zeros((1,1,1), np.float32)
if args.ext_min > 0: beta = np.maximum(beta - np.float32(args.ext_min), np.float32(0.))
beta *= np.float32(args.ext_scale)
terr, land, ef = cache['terr'], cache['land'], cache['ef']
if vexag != 1.0:
    # stretch the scene vertically: same voxels, taller spacing
    dz = dz*vexag; terr = terr*vexag
if args.edge_fade > 0:
    fx = np.clip(np.minimum(np.arange(nx)+0.5, nx-np.arange(nx)-0.5)*dx/args.edge_fade, 0, 1)
    fy = np.clip(np.minimum(np.arange(ny)+0.5, ny-np.arange(ny)-0.5)*dy/args.edge_fade, 0, 1)
    fade = (fx[:,None]*fy[None,:]); fade = fade*fade*(3-2*fade)
    beta *= fade[:,:,None].astype(np.float32)
    if args.rain_glow: rain *= fade[:,:,None].astype(np.float32)
# the code below assumes square horizontal voxels; dx & dy differ by <1%
dxy = 0.5*(dx+dy)
Lx, Ly, Lz = nx*dxy, ny*dxy, nz*dz
print(f'  max extinction {beta.max():.1f} /km, cloudy voxels {(beta>0.05).mean()*100:.1f}%')
#===============================================================================
# sun position (NOAA general solar position approximation)
#===============================================================================
def sun_position(dt, lat, lon):
    doy = dt.timetuple().tm_yday; hr = dt.hour + dt.minute/60.
    g = 2*np.pi/365.*(doy-1+(hr-12)/24.)
    eqt = 229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
    dec = (0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)
           +0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g))
    ha = np.deg2rad((hr*60 + eqt + 4*lon)/4. - 180.)
    la = np.deg2rad(lat)
    el = np.arcsin(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha))
    az = np.arctan2(np.sin(ha), np.cos(ha)*np.sin(la)-np.tan(dec)*np.cos(la)) + np.pi
    return np.rad2deg(az)%360, np.rad2deg(el)
if args.sun is None:
    sun_az, sun_el = sun_position(when, lat0, lon0)
else:
    sun_az, sun_el = [float(v) for v in args.sun.split(',')]
if sun_el < 3:
    print(f'  WARNING: sun elevation {sun_el:.1f} deg (night/twilight) - consider --sun az,el');
sun_el_eff = max(sun_el, 3.0)
sa, se = np.deg2rad(sun_az), np.deg2rad(sun_el_eff)
sdir = np.array([np.sin(sa)*np.cos(se), np.cos(sa)*np.cos(se), np.sin(se)])
print(f'  sun       : azimuth {sun_az:.1f}  elevation {sun_el:.1f} deg')
#===============================================================================
# numba kernels
#===============================================================================
@njit(inline='always')
def tri(vol, x, y, z, dxy, dz):
    nx_, ny_, nz_ = vol.shape
    fx = x/dxy-0.5; fy = y/dxy-0.5; fz = z/dz-0.5
    if fx < 0.: fx = 0.
    if fy < 0.: fy = 0.
    if fz < 0.: fz = 0.
    if fx > nx_-1.001: fx = nx_-1.001
    if fy > ny_-1.001: fy = ny_-1.001
    if fz > nz_-1.001: fz = nz_-1.001
    i = int(fx); j = int(fy); k = int(fz)
    ax = fx-i; ay = fy-j; az = fz-k
    c00 = vol[i,j,k]*(1-ax)   + vol[i+1,j,k]*ax
    c10 = vol[i,j+1,k]*(1-ax) + vol[i+1,j+1,k]*ax
    c01 = vol[i,j,k+1]*(1-ax) + vol[i+1,j,k+1]*ax
    c11 = vol[i,j+1,k+1]*(1-ax)+vol[i+1,j+1,k+1]*ax
    return (c00*(1-ay)+c10*ay)*(1-az) + (c01*(1-ay)+c11*ay)*az

@njit(inline='always')
def bil(a, x, y, dxy):
    nx_, ny_ = a.shape
    fx = x/dxy-0.5; fy = y/dxy-0.5
    if fx < 0.: fx = 0.
    if fy < 0.: fy = 0.
    if fx > nx_-1.001: fx = nx_-1.001
    if fy > ny_-1.001: fy = ny_-1.001
    i = int(fx); j = int(fy); ax = fx-i; ay = fy-j
    return (a[i,j]*(1-ax)+a[i+1,j]*ax)*(1-ay) + (a[i,j+1]*(1-ax)+a[i+1,j+1]*ax)*ay

@njit(inline='always')
def box_hit(px,py,pz, d0,d1,d2, Lx,Ly,Lz):
    tmin = -1e30; tmax = 1e30
    for a in range(3):
        if a==0: o=px; d=d0; L=Lx
        elif a==1: o=py; d=d1; L=Ly
        else: o=pz; d=d2; L=Lz
        if abs(d) < 1e-12:
            if o < 0. or o > L: return 1e30, -1e30
        else:
            ta = (0.-o)/d; tb = (L-o)/d
            if ta > tb: ta, tb = tb, ta
            if ta > tmin: tmin = ta
            if tb < tmax: tmax = tb
    return tmin, tmax

@njit(inline='always')
def block_exit(x,y,z, d0,d1,d2, bx,by,bz, Sx,Sz):
    t = 1e30
    if d0 > 0: t = min(t, ((bx+1)*Sx-x)/d0)
    elif d0 < 0: t = min(t, (bx*Sx-x)/d0)
    if d1 > 0: t = min(t, ((by+1)*Sx-y)/d1)
    elif d1 < 0: t = min(t, (by*Sx-y)/d1)
    if d2 > 0: t = min(t, ((bz+1)*Sz-z)/d2)
    elif d2 < 0: t = min(t, (bz*Sz-z)/d2)
    return max(t, 0.) + 1e-4

@njit(inline='always')
def air_tau(z0, z1, dt, H):
    # integral of exp(-z/H) along a straight segment from z0 to z1 of length dt
    if abs(z1-z0) < 1e-6: return np.exp(-z0/H)*dt
    return H*dt/(z1-z0)*(np.exp(-z0/H)-np.exp(-z1/H))

@njit(inline='always')
def hash01(i, j, s):
    h = (i*73856093) ^ (j*19349663) ^ (s*83492791)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF)/16777216.0

@njit
def march_tau(beta, occ, B, Bz, dxy, dz, x0,y0,z0, d0,d1,d2):
    nx_, ny_, nz_ = beta.shape
    Lx = nx_*dxy; Ly = ny_*dxy; Lz = nz_*dz
    ta, tb = box_hit(x0,y0,z0, d0,d1,d2, Lx,Ly,Lz)
    step = 0.5/max(abs(d0)/dxy, abs(d1)/dxy, abs(d2)/dz)
    t = 0.; tau = 0.
    Sx = B*dxy; Sz = Bz*dz
    nbx, nby, nbz = occ.shape
    while t < tb:
        x = x0+t*d0; y = y0+t*d1; z = z0+t*d2
        bx = min(max(int(x/Sx),0),nbx-1); by = min(max(int(y/Sx),0),nby-1); bz = min(max(int(z/Sz),0),nbz-1)
        if occ[bx,by,bz] == 0:
            t += block_exit(x,y,z,d0,d1,d2,bx,by,bz,Sx,Sz)
            continue
        tau += tri(beta, x,y,z, dxy, dz)*step
        t += step
        if tau > 60.: break
    return tau

@njit(parallel=True)
def compute_tau_sun(beta, occ, occ_dil, B, Bz, dxy, dz, s0,s1,s2, out):
    nx_, ny_, nz_ = beta.shape
    for i in prange(nx_):
        for j in range(ny_):
            for k in range(nz_):
                if occ_dil[i//B, j//B, k//Bz] == 0: continue
                out[i,j,k] = march_tau(beta, occ, B, Bz, dxy, dz, (i+0.5)*dxy, (j+0.5)*dxy, (k+0.5)*dz, s0,s1,s2)

@njit(parallel=True)
def compute_tau_sun_ground(beta, occ, B, Bz, dxy, dz, terr, s0,s1,s2, out):
    nx_, ny_ = terr.shape
    for i in prange(nx_):
        for j in range(ny_):
            out[i,j] = march_tau(beta, occ, B, Bz, dxy, dz, (i+0.5)*dxy, (j+0.5)*dxy, terr[i,j]+0.02, s0,s1,s2)

@njit(parallel=True)
def compute_tau_up(beta, dz, out):
    nx_, ny_, nz_ = beta.shape
    for i in prange(nx_):
        for j in range(ny_):
            acc = 0.
            for k in range(nz_-1, -1, -1):
                out[i,j,k] = acc + 0.5*beta[i,j,k]*dz
                acc += beta[i,j,k]*dz

@njit(inline='always')
def hg(c, g):
    return (1-g*g)/(4*np.pi*(1+g*g-2*g*c)**1.5)

@njit(parallel=True, fastmath=True)
def render(beta, rain, rain_col, tsun, tup, occ, B, Bz, dxy, dz, terr, tmax_terr, gcol, gnx, gny, tsun_g, tup_g, land,
           cam, fwd, right, up, tanv, W, H, spp, sdir, sun_col, sky_col,
           amb_cloud, ms_a, ms_b, haze_k, haze_H, haze_col, draw_ground, out_rgb, out_a):
    nx_, ny_, nz_ = beta.shape
    Lx = nx_*dxy; Ly = ny_*dxy; Lz = nz_*dz
    aspect = W/H
    Sx = B*dxy; Sz = Bz*dz
    nbx, nby, nbz = occ.shape
    for jj in prange(H):
        for ii in range(W):
            accR = 0.; accG = 0.; accB = 0.; accA = 0.
            for s in range(spp):
                u = (2*(ii+hash01(ii,jj,2*s))/W-1)*tanv*aspect
                v = (1-2*(jj+hash01(ii,jj,2*s+1))/H)*tanv
                d0 = fwd[0]+u*right[0]+v*up[0]; d1 = fwd[1]+u*right[1]+v*up[1]; d2 = fwd[2]+u*right[2]+v*up[2]
                nrm = np.sqrt(d0*d0+d1*d1+d2*d2); d0/=nrm; d1/=nrm; d2/=nrm
                t0, t1 = box_hit(cam[0],cam[1],cam[2], d0,d1,d2, Lx,Ly,Lz)
                if t1 <= max(t0,0.): continue
                t0 = max(t0, 0.)
                #--- ground intersection (height field)
                tg = 1e30
                if draw_ground:
                    if d2 < 0:
                        ta = max(t0, (tmax_terr-cam[2])/d2)
                    else:
                        ta = t0
                    gstep = 0.3*dxy
                    t = ta
                    while True:
                        tt = min(t, t1)    # always test the exit point (box bottom = sea level)
                        x = cam[0]+tt*d0; y = cam[1]+tt*d1; z = cam[2]+tt*d2
                        if z > tmax_terr and d2 >= 0: break
                        if z <= bil(terr, x, y, dxy) + 1e-6:
                            lo = max(tt-gstep, ta); hi = tt
                            for _ in range(10):
                                mid = 0.5*(lo+hi)
                                xm = cam[0]+mid*d0; ym = cam[1]+mid*d1; zm = cam[2]+mid*d2
                                if zm <= bil(terr, xm, ym, dxy): hi = mid
                                else: lo = mid
                            tg = hi
                            break
                        if tt >= t1: break
                        t += gstep
                tend = min(t1, tg)
                #--- cloud march
                cth = d0*sdir[0]+d1*sdir[1]+d2*sdir[2]
                T = 1.; Lr = 0.; Lg = 0.; Lb = 0.
                step = 0.5/max(abs(d0)/dxy, abs(d1)/dxy, abs(d2)/dz)
                t = t0 + step*hash01(ii,jj,977+s)
                while t < tend:
                    x = cam[0]+t*d0; y = cam[1]+t*d1; z = cam[2]+t*d2
                    bx = min(max(int(x/Sx),0),nbx-1); by = min(max(int(y/Sx),0),nby-1); bz = min(max(int(z/Sz),0),nbz-1)
                    if occ[bx,by,bz] == 0:
                        dt = min(block_exit(x,y,z,d0,d1,d2,bx,by,bz,Sx,Sz), tend-t)
                        dt = max(dt, 1e-4)
                    else:
                        dt = min(step, tend-t)
                        b = tri(beta, x,y,z, dxy, dz)
                        r = tri(rain, x,y,z, dxy, dz) if rain.shape[0] > 1 else 0.
                        if r > 1e-4:
                            # rain: emission/absorption (glows blue through the cloud haze)
                            dTr = np.exp(-r*dt)
                            Lr += T*(1.-dTr)*rain_col[0]; Lg += T*(1.-dTr)*rain_col[1]; Lb += T*(1.-dTr)*rain_col[2]
                            T *= dTr
                        if b > 1e-3:
                            ts = tri(tsun, x,y,z, dxy, dz)
                            tu = tri(tup,  x,y,z, dxy, dz)
                            # multiple-scattering octaves
                            Ls = 0.; a = 1.; bb = 1.; cc = 1.
                            for n in range(4):
                                ph = 0.75*hg(cth, 0.80*cc) + 0.25*hg(cth, -0.20*cc)
                                Ls += a*ph*np.exp(-ts*bb)
                                a *= ms_a; bb *= ms_b; cc *= 0.5
                            amb = amb_cloud*(0.25 + 0.75*np.exp(-0.2*tu))
                            dT = np.exp(-b*dt)
                            w_ = T*(1.-dT)
                            Lr += w_*(sun_col[0]*Ls + sky_col[0]*amb)
                            Lg += w_*(sun_col[1]*Ls + sky_col[1]*amb)
                            Lb += w_*(sun_col[2]*Ls + sky_col[2]*amb)
                            T *= dT
                    if haze_k > 0:
                        za = z; zb = z + dt*d2
                        ta_ = haze_k*air_tau(za, zb, dt, haze_H)
                        hT = np.exp(-ta_)
                        Lr += T*(1-hT)*haze_col[0]; Lg += T*(1-hT)*haze_col[1]; Lb += T*(1-hT)*haze_col[2]
                        T *= hT
                    t += dt
                    if T < 0.004: break
                alpha = 1.-T
                #--- ground shading
                if tg < 1e29 and T >= 0.004:
                    x = cam[0]+tg*d0; y = cam[1]+tg*d1; z = cam[2]+tg*d2
                    ar = bil(gcol[:,:,0], x,y,dxy); ag = bil(gcol[:,:,1], x,y,dxy); ab = bil(gcol[:,:,2], x,y,dxy)
                    n0 = bil(gnx, x,y,dxy); n1 = bil(gny, x,y,dxy); nn = np.sqrt(n0*n0+n1*n1+1.)
                    n0/=nn; n1/=nn; n2 = 1./nn
                    cosi = max(0., n0*sdir[0]+n1*sdir[1]+n2*sdir[2])
                    tsg = np.exp(-bil(tsun_g, x,y,dxy))
                    vis = np.exp(-0.25*bil(tup_g, x,y,dxy))
                    Er = (sun_col[0]*tsg*cosi + 0.5*(0.4*sky_col[0]+0.6*sky_col[2]*0.8)*vis)/np.pi
                    Eg = (sun_col[1]*tsg*cosi + 0.5*(0.4*sky_col[1]+0.6*sky_col[2]*0.8)*vis)/np.pi
                    Eb = (sun_col[2]*tsg*cosi + 0.5*(0.4*sky_col[2]+0.6*sky_col[2]*0.8)*vis)/np.pi
                    gr = ar*Er; gg = ag*Eg; gb = ab*Eb
                    # sun glint on water
                    lf = bil(land, x,y,dxy)
                    if lf < 0.5:
                        h0 = sdir[0]-d0; h1 = sdir[1]-d1; h2 = sdir[2]-d2
                        hn = np.sqrt(h0*h0+h1*h1+h2*h2)
                        sp = 0.08*tsg*(max(0., h2/hn)**300)*(0.5-lf)*2
                        gr += sp*sun_col[0]; gg += sp*sun_col[1]; gb += sp*sun_col[2]
                    Lr += T*gr; Lg += T*gg; Lb += T*gb
                    alpha = 1.
                accR += Lr; accG += Lg; accB += Lb; accA += alpha
            out_rgb[jj,ii,0] = accR/spp; out_rgb[jj,ii,1] = accG/spp; out_rgb[jj,ii,2] = accB/spp
            out_a[jj,ii] = accA/spp
#===============================================================================
# acceleration structures + lighting volumes
#===============================================================================
t0 = time.time()
B, Bz = 8, 8
def block_max(a, B, Bz):
    a = maximum_filter(a, size=3)    # 1-voxel halo so trilinear lookups near block edges are covered
    px, py, pz = (-a.shape[0])%B, (-a.shape[1])%B, (-a.shape[2])%Bz
    a = np.pad(a, ((0,px),(0,py),(0,pz)))
    s = a.shape
    return a.reshape(s[0]//B, B, s[1]//B, B, s[2]//Bz, Bz).max(axis=(1,3,5))
bmax = block_max(np.maximum(beta, rain) if args.rain_glow else beta, B, Bz)
occ = (bmax > 1e-3).astype(np.uint8)
occ_dil = maximum_filter(occ, size=3)
print(f'  occupied blocks: {occ.mean()*100:.1f}%')
tsun = np.zeros_like(beta)
compute_tau_sun(beta, occ, occ_dil, B, Bz, dxy, dz, *sdir, tsun)
tup = np.zeros_like(beta)
compute_tau_up(beta, dz, tup)
tsun_g = np.zeros_like(terr)
compute_tau_sun_ground(beta, occ, B, Bz, dxy, dz, terr, *sdir, tsun_g)
tup_g = np.ascontiguousarray(tup[:,:,0])
print(f'  lighting volumes: {time.time()-t0:.0f}s')
#===============================================================================
# ground color: model-derived "true color"
#===============================================================================
def srgb2lin(c): c = np.asarray(c)/255.; return np.where(c<=0.04045, c/12.92, ((c+0.055)/1.055)**2.4)
c_ocean = srgb2lin([ 14, 32, 62]); c_dry = srgb2lin([168,146,108]); c_green = srgb2lin([ 72, 90, 52])
c_rock  = srgb2lin([125,115,104]); c_snow = srgb2lin([235,238,242])
efs = gaussian_filter(ef, 2.0)
tg_ = np.clip((efs-0.25)/0.45, 0, 1); tg_ = tg_*tg_*(3-2*tg_)
gcol = c_dry[None,None,:]*(1-tg_[...,None]) + c_green[None,None,:]*tg_[...,None]
trock = np.clip((terr/vexag-2.3)/0.9, 0, 1)[...,None]; gcol = gcol*(1-trock) + c_rock*trock   # thresholds in true (unexaggerated) km
tsnow = np.clip((terr/vexag-3.3)/0.5, 0, 1)[...,None]; gcol = gcol*(1-tsnow) + c_snow*tsnow
lw = np.clip((land-0.3)/0.4, 0, 1)[...,None]
gcol = gcol*lw + c_ocean*(1-lw)
if args.ground_field != 'natural':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    t2 = extract_sfc('T_2m') - 273.15                     # C
    if args.ground_field == 't2m':
        fld, lo, hi, cmap, lab = t2, 5., 35., 'RdYlBu_r', '2 m temperature [°C]'
    else:
        # remove the elevation (lapse rate) and large-scale gradients, keep mesoscale features
        th = t2 + 6.5*(terr/vexag)
        lm = np.where(land > 0.5, 1., 0.)
        bg = gaussian_filter(th*lm, 75./dxy)/np.maximum(gaussian_filter(lm, 75./dxy), 1e-3)
        fld, lo, hi, cmap, lab = th-bg, -8., 8., 'RdBu_r', '2 m temperature anomaly [K]'
    if args.t2m_cmap: cmap = args.t2m_cmap
    if args.t2m_range: lo, hi = [float(v) for v in args.t2m_range.split(',')]
    cm = plt.get_cmap(cmap)
    rgb = srgb2lin(255*cm(np.clip((fld-lo)/(hi-lo), 0, 1))[...,:3])
    gcol = rgb*lw + c_ocean*(1-lw)
    print(f'  ground    : {args.ground_field}  range {lo:g} to {hi:g}  (data p1/p99 {np.percentile(fld[land>0.5],1):.1f}/{np.percentile(fld[land>0.5],99):.1f})')
    # colorbar for compositing
    fig = plt.figure(figsize=(6,0.9)); ax = fig.add_axes([0.05,0.55,0.9,0.3])
    cb = matplotlib.colorbar.ColorbarBase(ax, cmap=cm, norm=matplotlib.colors.Normalize(lo,hi), orientation='horizontal')
    cb.set_label(lab, color='w'); ax.tick_params(colors='w'); cb.outline.set_edgecolor('w')
    cbar_file = f'{fig_root}/eye-candy.2026-conus-3d-clouds.colorbar.{args.ground_field}.{cmap}.{lo:g}_{hi:g}.png'
    fig.savefig(cbar_file, dpi=200, transparent=True); plt.close(fig)
gcol = gcol*args.ground_gain
if not args.no_borders:
    try:
        import cartopy.io.shapereader as shpreader
        shp = shpreader.natural_earth(resolution='50m', category='cultural', name='admin_1_states_provinces_lakes')
        bmask = np.zeros((nx, ny), np.float32)
        for rec in shpreader.Reader(shp).records():
            if rec.attributes.get('adm0_a3') not in ('USA','MEX','CAN'): continue
            geom = rec.geometry
            polys = geom.geoms if hasattr(geom, 'geoms') else [geom]
            for pg in polys:
                for ring in [pg.exterior]+list(pg.interiors):
                    c = np.asarray(ring.coords)
                    for (xa,ya),(xb,yb) in zip(c[:-1], c[1:]):
                        n = max(2, int(np.hypot((xb-xa)*111*coslat0, (yb-ya)*111)/(0.3*dxy)))
                        ll = np.linspace(0, 1, n)
                        px_, py_ = proj(xa+(xb-xa)*ll, ya+(yb-ya)*ll)
                        ix = (px_/dxy).astype(int); iy = (py_/dxy).astype(int)
                        ok = (ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
                        bmask[ix[ok], iy[ok]] = 1.
        bmask = np.clip(gaussian_filter(bmask, 0.7)*2.5, 0, 1)[...,None]
        gcol = gcol*(1-0.55*bmask) + srgb2lin([230,230,230])*0.55*bmask
    except Exception as e:
        print(f'  (skipping borders: {e})')
gcol = np.ascontiguousarray(gcol.astype(np.float32))
# terrain normals (shading only; exaggerated so the relief reads at this scale)
nexag = 6.0
gny_, gnx_ = np.gradient(terr*nexag, dxy, axis=1), np.gradient(terr*nexag, dxy, axis=0)
gnx = np.ascontiguousarray(-gnx_.astype(np.float32)); gny = np.ascontiguousarray(-gny_.astype(np.float32))
#===============================================================================
# camera
#===============================================================================
vp = dict(view_presets[args.view])
for k in ['bearing','elev','zoom','fov','dist']:
    if getattr(args, k) is not None: vp[k] = getattr(args, k)
if args.target is not None: vp['target'] = tuple(float(v) for v in args.target.split(','))
if vp.get('target') is None:
    tgt = np.array([Lx/2, Ly/2, 2.0*vexag])
else:
    tx, ty = proj(vp['target'][0], vp['target'][1]); tgt = np.array([tx, ty, vp['target'][2]*vexag])
bea, ele = np.deg2rad(vp['bearing']), np.deg2rad(vp['elev'])
cdir = np.array([np.sin(bea)*np.cos(ele), np.cos(bea)*np.cos(ele), np.sin(ele)])
tanv = np.tan(np.deg2rad(vp['fov'])/2); aspect = args.width/args.height
def cam_frame(D):
    cam = tgt + D*cdir
    fwd = -cdir
    right = np.cross(fwd, [0,0,1.]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return cam, fwd, right, up
if vp.get('dist') is None:
    corners = np.array([[x,y,z] for x in (0,Lx) for y in (0,Ly) for z in (0,Lz*0.6)])
    def fit(D):
        cam, fwd, right, up = cam_frame(D)
        r = corners-cam; zf = r@fwd
        if np.any(zf <= 0): return 1e9
        return max(np.max(np.abs(r@right/zf))/(tanv*aspect), np.max(np.abs(r@up/zf))/tanv)
    lo, hi = 10., 50000.
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if fit(mid) > 0.96: lo = mid
        else: hi = mid
    D = hi/vp['zoom']
else:
    D = vp['dist']
cam, fwd, right, up = cam_frame(D)
print(f'  camera    : bearing {vp["bearing"]}  elev {vp["elev"]}  dist {D:.0f} km  fov {vp["fov"]}  vexag {vexag}')
#===============================================================================
# render
#===============================================================================
# sun color reddens a bit at low elevation; intensities are relative (auto-exposed)
redden = np.exp(-np.array([0.02, 0.04, 0.09])/max(np.sin(se), 0.05))
sun_col = (12.0*redden/redden.max()).astype(np.float64)
sky_col = np.array([0.42, 0.62, 1.00])*2.2
haze_col= np.array([0.55, 0.68, 0.90])*0.9
rain_col = (srgb2lin([float(v) for v in args.rain_color.split(',')])*args.rain_bright).astype(np.float64)
out_rgb = np.zeros((args.height, args.width, 3), np.float32)
out_a   = np.zeros((args.height, args.width), np.float32)
t0 = time.time()
render(beta, rain, rain_col, tsun, tup, occ, B, Bz, dxy, dz, terr, float(terr.max())+0.01, gcol, gnx, gny, tsun_g, tup_g, land,
       cam, fwd, right, up, tanv, args.width, args.height, args.spp, sdir, sun_col, sky_col,
       args.ambient, args.ms_a, args.ms_b, 0.012*args.haze, 2.0, haze_col, (not args.no_ground), out_rgb, out_a)
print(f'  render    : {time.time()-t0:.0f}s')
#===============================================================================
# tone map + write
#===============================================================================
lum = 0.2126*out_rgb[...,0]+0.7152*out_rgb[...,1]+0.0722*out_rgb[...,2]
if args.exposure is None:
    m = out_a > 0.3
    ref = np.percentile(lum[m]/np.maximum(out_a[m],1e-3), 99.5) if m.any() else 1.0
    exposure = 1.1/ref
else:
    exposure = args.exposure
print(f'  exposure  : {exposure:.3f}')
def aces(x):
    return np.clip((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0, 1)
def lin2srgb(c):
    return np.where(c<=0.0031308, 12.92*c, 1.055*np.power(np.maximum(c,0),1/2.4)-0.055)
a = out_a[...,None]
straight = out_rgb/np.maximum(a, 1e-4)             # un-premultiply for straight-alpha png
img = lin2srgb(aces(straight*exposure))
rgba = np.concatenate([img, a], axis=-1)
rgba = (np.clip(rgba,0,1)*255+0.5).astype(np.uint8)
name = f'eye-candy.2026-conus-3d-clouds.{tstamp}.{args.view}{"."+args.ground_field if args.ground_field!="natural" else ""}{"."+args.suffix if args.suffix else ""}'
f_rgba = f'{fig_root}/{name}.png'
if not args.preview: Image.fromarray(rgba, 'RGBA').save(f_rgba)
# opaque preview over a dark-blue "space" gradient
gy = np.linspace(0,1,args.height)[:,None,None]
bg = (np.array([4,8,20])*(1-gy) + np.array([18,30,60])*gy)/255.
prev = img*a + bg*(1-a)
f_prev = f'{fig_root}/{name}.preview.jpg'
Image.fromarray((np.clip(prev,0,1)*255).astype(np.uint8)).save(f_prev, quality=92)
print(f'\n  {f_prev}\n' if args.preview else f'\n  {f_rgba}\n  {f_prev}\n')
