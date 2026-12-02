#!/usr/bin/env python3
"""
Globe "eye-candy" render of a global 2D field from a SCREAM CONUS-RRM run,
meant as a background layer behind the 3D cloud render from
plot.eye-candy.2026-conus-3d-clouds.v1.py.

Orthographic view, sampled directly on the native grid (nearest of the
~31.6M columns for every pixel - no regridding), with optional lighting,
atmosphere halo/limb glow, cloud overlay and an outline of the high-res region.

fields:
  truecolor : model-derived surface (ELM evaporative fraction -> green/tan,
              topography -> rock/snow, ocean) + clouds from LWP/IWP optical depth
  pw        : precipitable water (VapWaterPath) - atmospheric rivers etc.
  olr       : outgoing longwave (cold cloud tops bright)
  precip    : surface precipitation over the truecolor surface

USAGE (OLCF riker/andes):
  micromamba activate ux_env
  python code_eye-candy/plot.eye-candy.2026-conus-globe.v1.py
  python code_eye-candy/plot.eye-candy.2026-conus-globe.v1.py --field pw --clouds --outline-hr
  python code_eye-candy/plot.eye-candy.2026-conus-globe.v1.py --lighting sun --clat 25 --clon -80
"""
import os, glob, time, argparse, datetime
import numpy as np, netCDF4 as nc, cftime
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion, gaussian_filter
from PIL import Image
#-------------------------------------------------------------------------------
run_root  = '/lustre/orion/cli115/proj-shared/brhillman/e3sm_scratch/conus1024x2v1pg2_RRSwISC6to18E3r5.F2010-SCREAMv1.with-3d-turbulence.20260929/run'
case      = 'conus1024x2v1pg2_RRSwISC6to18E3r5.F2010-SCREAMv1.with-3d-turbulence.20260929'
topo_file = '/lustre/orion/cli115/world-shared/e3sm/2026-INCITE-CONUS-RRM/files_topo/USGS-topo_2026-incite-conus-1024x2-np4_smoothedx6t_20251121.nc'
cache_root= '/lustre/orion/cli115/proj-shared/hannah6/files_tmp/eye-candy-3d'
fig_root  = 'figs_eye-candy'
#-------------------------------------------------------------------------------
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--time',     default='2011-05-20 19:00', help='UTC "YYYY-MM-DD HH:MM" (2D output every 5 min)')
p.add_argument('--field',    default='truecolor', choices=['truecolor','pw','olr','precip'])
p.add_argument('--clouds',   action='store_true', help='overlay clouds on pw/olr fields')
p.add_argument('--clat',     type=float, default=28.0, help='view center latitude')
p.add_argument('--clon',     type=float, default=-100.0, help='view center longitude')
p.add_argument('--size',     type=int,   default=3000, help='image size [px] (globe diameter ~ 0.9*size)')
p.add_argument('--ss',       type=int,   default=2,    help='supersampling factor (antialiasing)')
p.add_argument('--preview',  action='store_true', help='quick look: 1000 px, no supersampling, write only the .preview.jpg')
p.add_argument('--lighting', default='soft', choices=['soft','sun','none'],
               help='soft = studio light from upper left; sun = true day/night for --time')
p.add_argument('--ice-scale',type=float, default=0.6,  help='scaling of ice optical depth (thin out cirrus)')
p.add_argument('--outline-hr', action='store_true', help='outline the high-resolution (CONUS) region')
p.add_argument('--suffix',   default='')
args = p.parse_args()
if args.preview: args.size, args.ss = 1000, 1
when = datetime.datetime.strptime(args.time, '%Y-%m-%d %H:%M')
tstamp = when.strftime('%Y-%m-%d_%H%M')
os.makedirs(cache_root, exist_ok=True); os.makedirs(fig_root, exist_ok=True)
#-------------------------------------------------------------------------------
def find_file_time(var, stream='INSTANT.nmins_x5'):
    for f in sorted(glob.glob(f'{run_root}/{case}.eamxx.{var}.{stream}.*.nc')):
        with nc.Dataset(f) as ds:
            tv = ds['time']
            target = cftime.date2num(cftime.DatetimeNoLeap(when.year,when.month,when.day,when.hour,when.minute),
                                     tv.units, calendar=tv.calendar)
            hit = np.where(np.abs(tv[:]-target) < 1e-4)[0]
            if len(hit)>0: return f, int(hit[0])
    raise FileNotFoundError(f'no {var} ({stream}) output at {args.time}')
def read2d(var, stream='INSTANT.nmins_x5'):
    f, it = find_file_time(var, stream)
    print(f'  reading {var} [{it}] from {os.path.basename(f)[len(case)+1:]}', flush=True)
    with nc.Dataset(f) as ds:
        ds.set_auto_mask(False); return ds[var][it,:]
def srgb2lin(c): c = np.asarray(c, dtype=np.float64)/255.; return np.where(c<=0.04045, c/12.92, ((c+0.055)/1.055)**2.4)
def lin2srgb(c): c = np.clip(c,0,None); return np.where(c<=0.0031308, 12.92*c, 1.055*c**(1/2.4)-0.055)
#===============================================================================
# pixel -> native column lookup (cached per view)
#===============================================================================
N = args.size*args.ss
R_px = 0.45*N   # globe radius in (supersampled) pixels
idx_file = f'{cache_root}/globe-index.c{args.clat:g}_{args.clon:g}.n{N}.npz'
yy, xx = np.mgrid[0:N, 0:N]
u = (xx+0.5-N/2)/R_px; v = (N/2-yy-0.5)/R_px
r2 = u*u+v*v
disk = r2 <= 1.0
w = np.sqrt(np.clip(1-r2, 0, 1))
lam, phi = np.deg2rad(args.clon), np.deg2rad(args.clat)
c_ = np.array([np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)])
e_ = np.array([-np.sin(lam), np.cos(lam), 0.])
n_ = np.array([-np.sin(phi)*np.cos(lam), -np.sin(phi)*np.sin(lam), np.cos(phi)])
P = (w[disk][:,None]*c_ + u[disk][:,None]*e_ + v[disk][:,None]*n_)
if os.path.exists(idx_file):
    ind = np.load(idx_file)['ind']
else:
    t0 = time.time()
    f, _ = find_file_time('VapWaterPath')
    with nc.Dataset(f) as ds:
        lat = np.deg2rad(ds['lat'][:].data.astype(np.float64)); lon = np.deg2rad(ds['lon'][:].data.astype(np.float64))
    xyz = np.c_[np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
    print(f'  building kd-tree on {len(lat)} columns...', flush=True)
    tree = cKDTree(xyz, balanced_tree=False, compact_nodes=False)
    _, ind = tree.query(P, k=1, workers=-1)
    ind = ind.astype(np.int32)
    np.savez(idx_file, ind=ind)
    print(f'  pixel lookup built in {time.time()-t0:.0f}s')
#===============================================================================
# surface + fields
#===============================================================================
def sample(a): return a[ind].astype(np.float64)
elm = sorted(glob.glob(f'{run_root}/{case}.elm.h1.*.nc'))[-1]   # first file (t=0) holds init values
with nc.Dataset(elm) as ds:
    ds.set_auto_mask(False)
    lf = sample(ds['landfrac'][:]); lh = sample(ds['EFLX_LH_TOT'][0,:]); sh = sample(ds['FSH'][0,:])
lf = np.where(lf>1, 0, lf)
with nc.Dataset(topo_file) as ds:
    ds.set_auto_mask(False); zs = sample(ds['PHIS'][:])/9.80616/1e3
plat = np.rad2deg(np.arcsin(np.clip(P[:,2],-1,1)))
ef = np.where((lh<1e30)&(sh<1e30), lh/np.maximum(lh+sh, 1.0), 0.4); ef = np.clip(ef, 0, 1)
tg = np.clip((ef-0.25)/0.45, 0, 1)
# boreal forest: cold soils in May give low EF, but it should read green
tg = np.maximum(tg, 0.75*np.clip((np.abs(plat)-47)/8, 0, 1)*(zs < 2.0))
tg = tg*tg*(3-2*tg)
surf = srgb2lin([168,146,108])*(1-tg[:,None]) + srgb2lin([72,90,52])*tg[:,None]
trock = np.clip((zs-2.3)/0.9, 0, 1)[:,None]; surf = surf*(1-trock) + srgb2lin([125,115,104])*trock
# permanent ice: Antarctica / Greenland / high snow
tice = np.clip(np.maximum((zs-3.3)/0.5, ((np.abs(plat)-62)/4)*(zs>0.4)), 0, 1)[:,None]
surf = surf*(1-tice) + srgb2lin([232,236,240])*tice
lw = np.clip((lf-0.3)/0.4, 0, 1)[:,None]
ocean = srgb2lin([10, 26, 56]) * (1 - 0.35*np.clip((np.abs(plat)-40)/40, 0, 1))[:,None]   # a bit darker at high lat
surf = surf*lw + ocean*(1-lw)

def cloud_reflectance():
    lwp = sample(read2d('LiqWaterPath')); iwp = sample(read2d('IceWaterPath'))
    tau = 1.5*lwp/(1000.*10e-6) + args.ice_scale*1.5*iwp/(917.*30e-6)
    # two-stream reflectance for a conservative scatterer, g ~ 0.85
    return np.clip(0.15*tau/(2.0+0.15*tau), 0, 1)

def cmap_lin(vals, stops, cols):
    """piecewise-linear colormap in sRGB, returns linear rgb"""
    cols = np.asarray(cols, dtype=np.float64)
    out = np.stack([np.interp(vals, stops, cols[:,k]) for k in range(3)], axis=-1)
    return srgb2lin(out)

field = args.field
if field == 'truecolor':
    R = cloud_reflectance()
    col = surf*(1-R[:,None]) + srgb2lin([245,247,250])*R[:,None]
elif field == 'pw':
    pw = sample(read2d('VapWaterPath'))
    col = cmap_lin(pw, [0, 10, 25, 40, 55, 70],
                   [[ 8, 10, 28],[22, 40, 92],[30,100,160],[60,170,190],[170,225,215],[250,250,235]])
elif field == 'olr':
    olr = sample(read2d('LW_flux_up_at_model_top'))
    t = np.clip((300-olr)/(300-90), 0, 1)
    col = cmap_lin(t, [0, 0.4, 0.7, 1.0], [[10,14,30],[60,80,110],[180,195,215],[255,255,255]])
elif field == 'precip':
    pr = sample(read2d('precip_total_surf_mass_flux'))*1e3*3600.   # m/s -> mm/h
    R = cloud_reflectance()
    col = surf*(1-R[:,None]) + srgb2lin([245,247,250])*R[:,None]
    a = np.clip(np.log10(np.maximum(pr, 1e-3)/0.2)/np.log10(50/0.2), 0, 1)
    pc = cmap_lin(a, [0, 0.35, 0.7, 1.0], [[40,120,255],[40,220,120],[255,220,40],[255,40,90]])
    am = np.clip(a*3, 0, 1)[:,None]*0.9
    col = col*(1-am) + pc*am
if args.clouds and field in ('pw','olr'):
    R = cloud_reflectance()
    col = col*(1-0.85*R[:,None]) + srgb2lin([245,247,250])*0.85*R[:,None]
#===============================================================================
# lighting
#===============================================================================
mu = w[disk]                                    # cos(view angle) - 1 at center, 0 at limb
if args.lighting == 'soft':
    L = np.array([-0.45, 0.50, 0.74]); L /= np.linalg.norm(L)
    # view-space normal = (u, v, w)
    ndl = np.clip(u[disk]*L[0] + v[disk]*L[1] + mu*L[2], 0, 1)
    shade = 0.30 + 0.85*ndl
    col = col*shade[:,None]
elif args.lighting == 'sun':
    doy = when.timetuple().tm_yday; hr = when.hour + when.minute/60.
    g = 2*np.pi/365.*(doy-1+(hr-12)/24.)
    dec = (0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)
           +0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g))
    eqt = 229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
    sslon = np.deg2rad(-15.*(hr-12.+eqt/60.))      # subsolar longitude
    S = np.array([np.cos(dec)*np.cos(sslon), np.cos(dec)*np.sin(sslon), np.sin(dec)])
    cz = P@S
    day = np.clip((cz+0.08)/0.25, 0, 1)            # soft terminator
    shade = 0.04 + 0.96*day*(0.35+0.65*np.clip(cz, 0, 1)**0.5)
    col = col*shade[:,None]
# limb: blue atmospheric scattering tint toward the edge
limb = (1-mu)**3
col = col*(1-0.55*limb[:,None]) + srgb2lin([110,160,255])[None,:]*0.55*limb[:,None]*(col.mean(1, keepdims=True)*2+0.15)
#===============================================================================
# assemble image (+ halo outside the disk)
#===============================================================================
img = np.zeros((N, N, 3)); alpha = np.zeros((N, N))
img[disk] = col; alpha[disk] = 1.
r = np.sqrt(r2)
halo = np.where(~disk, np.exp(-(r-1)/0.018), 0.)*(r < 1.15)
if args.lighting == 'soft':
    # brighter on the lit side
    hl = np.clip(0.55 + 0.6*(-u*0.45 + v*0.5)/np.maximum(r,1e-6), 0.15, 1.2)
    halo *= hl
hc = srgb2lin([120,175,255])
img[~disk] = hc*1.0
alpha[~disk] = np.clip(halo[~disk]*0.85, 0, 1)
if args.outline_hr:
    f, _ = find_file_time('VapWaterPath')
    with nc.Dataset(f) as ds:
        area = ds['area'][:].data
    hr_ = np.zeros((N, N), bool)
    hr_[disk] = (np.sqrt(area[ind])*6371.) < 2.0
    edge = hr_ & ~binary_erosion(hr_, iterations=max(1, int(1.5*args.ss)))
    e = np.clip(gaussian_filter(edge.astype(float), 0.6*args.ss)*2.0, 0, 1)
    gold = srgb2lin([255, 200, 80])
    img = img*(1-0.9*e[...,None]) + gold*0.9*e[...,None]
#===============================================================================
# downsample (box filter) + write
#===============================================================================
def down(a):
    s = args.ss
    if s == 1: return a
    sh = (a.shape[0]//s, s, a.shape[1]//s, s) + a.shape[2:]
    return a.reshape(sh).mean(axis=(1,3))
prem = down(img*alpha[...,None]); a = down(alpha)
straight = prem/np.maximum(a[...,None], 1e-6)
out = np.concatenate([lin2srgb(straight), a[...,None]], axis=-1)
out = (np.clip(out,0,1)*255+0.5).astype(np.uint8)
name = (f'eye-candy.2026-conus-globe.{tstamp}.{field}{".clouds" if args.clouds else ""}'
        f'.{args.lighting}{".hr" if args.outline_hr else ""}{"."+args.suffix if args.suffix else ""}')
f_png = f'{fig_root}/{name}.png'
if not args.preview: Image.fromarray(out, 'RGBA').save(f_png)
prev = lin2srgb(straight)*a[...,None]          # over black
Image.fromarray((np.clip(prev,0,1)*255).astype(np.uint8)).save(f'{fig_root}/{name}.preview.jpg', quality=92)
print(f'\n  {fig_root}/{name}.preview.jpg\n' if args.preview else f'\n  {f_png}\n  {fig_root}/{name}.preview.jpg\n')
