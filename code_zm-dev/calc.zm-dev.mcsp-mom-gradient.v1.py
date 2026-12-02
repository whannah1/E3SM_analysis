#---------------------------------------------------------------------------------------------------
# Is MCSP momentum forcing up-gradient (mcsp_mom_coeff>0) or down-gradient (mcsp_mom_coeff<0)?
#
# Cases : E3SM.2026-ZM-DEV-07.ne30pg2.cda_T.mfs_T.mtc_0.3.mqc_0.3.mmc_{-0.1,-0.01,0,0.01,0.1}
#         (run script ~/E3SM/run_E3SM.2026.ZM-dev-v7.olcf.py, master @ 43cebfd41a)
# Stream: output.121hr (instantaneous), all snapshots, native ne30pg2 columns
#
# For each column where MCSP is active (mcsp_freq>0) and each layer L, with <x> = mass-weighted
# mean over L (dp = pseudo_density) and u' = u - <u>, v' = v - <v>:
#   P   = <du u' + dv v'>        [m2/s3]  rate of change of layer KE of the deviation (shear) wind.
#                                         P>0 -> builds vertical shear  = UP-gradient
#                                         P<0 -> erodes vertical shear  = DOWN-gradient
#   r   = P / sqrt(<du2+dv2> <u'2+v'2>)   [-1,1] pattern cosine: same sign as P, magnitude-free
#   D   = <du u + dv v>          [m2/s3]  "does the tendency oppose (D<0) or reinforce (D>0) the wind",
#                                         i.e. without removing the layer-mean wind (includes drag)
# Tendencies (du,dv):
#   mcsp = mcsp_du_out/mcsp_dv_out
#   zm   = zm_horiz_winds_tend (total over the ZM process; includes MCSP)
#   cmt  = zm - mcsp (ZM convective momentum transport alone)
# Layers ("local": deviation u' taken from the mean over the same layer):
#   sfc-850, sfc-500, zm-depth (full ZM depth: p >= ps - zm_depth)
# Partition ("p:" layers): u' taken from the FULL ZM-depth mean, integrated over a sub-layer, so
#   M(p:sfc-850) + M(p:850-500) + M(p:500-top) = M(zm-depth) exactly -> shows where the sign comes from.
#   (needed because MCSP's cos profile is nearly uniform within sfc-850, so the local r there is ~0
#    by construction)
#
# Mechanism check: cos_lu = cosine between the low shear MCSP uses (u600 - u_sfc) and the upper shear
#   (u_top - u600, u_top = wind at the ZM top level). cos_lu<0 = shear reverses aloft, where the
#   cos-shaped MCSP forcing is expected to have the opposite gradient sign over the full depth.
#
# Caveat: U,V are instantaneous at output time (end of step), the tendencies use the state at ZM
# entry of that step. The mismatch is one physics step of other processes; it can't flip a sign
# systematically but adds noise.
#
# Results are cached per case in data_temp/mcsp-mom-grad.v1.<case>.npz (recalculate=True to redo).
#---------------------------------------------------------------------------------------------------
import os, glob, sys, numpy as np, xarray as xr
home = os.getenv('HOME')
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
data_dir = f'{home}/E3SM_analysis/data_temp'
recalculate = False

prefix = 'E3SM.2026-ZM-DEV-07.ne30pg2.cda_T.mfs_T.mtc_0.3.mqc_0.3'
mmc_list = ['-0.1','-0.01','0','0.01','0.1']
if len(sys.argv)>1: mmc_list = sys.argv[1].split(',')
case_list = [f'{prefix}.mmc_{m}' for m in mmc_list]

# name : (p_bot, p_top, local) ; None = surface / ZM top
layers = {'sfc-850':(None,85000.,True), 'sfc-500':(None,50000.,True), 'zm-depth':(None,None,True),
          'p:sfc-850':(None,85000.,False), 'p:850-500':(85000.,50000.,False), 'p:500-top':(50000.,None,False)}
tends  = ['mcsp','zm','cmt']
#---------------------------------------------------------------------------------------------------
def get_uv_tend(ds):
   """return zm_horiz_winds_tend as (du,dv) arrays with dims (time,ncol,lev)"""
   da = ds['zm_horiz_winds_tend']
   cdim = [d for d in da.dims if d not in ('time','ncol','lev')]
   assert len(cdim)==1 and da.sizes[cdim[0]]==2, da.dims
   da = da.transpose(cdim[0],'time','ncol','lev')
   return da[0].values, da[1].values
#---------------------------------------------------------------------------------------------------
def layer_stats(mask, ref, dp, u, v, du, dv):
   """mass weighted layer metrics; all inputs (ncol,lev); mask = layer, ref = layer defining the mean wind"""
   wr = np.where(ref, dp, 0.); wrs = wr.sum(-1); wrs = np.where(wrs>0, wrs, np.nan)
   up = u - ((wr*u).sum(-1)/wrs)[:,None]; vp = v - ((wr*v).sum(-1)/wrs)[:,None]
   w = np.where(mask, dp, 0.)
   wsum = w.sum(-1); wsum = np.where(wsum>0, wsum, np.nan)
   mn = lambda x: (w*x).sum(-1)/wsum
   P  = mn(du*up + dv*vp)
   D  = mn(du*u + dv*v)
   den = np.sqrt(mn(du*du+dv*dv) * mn(up*up+vp*vp))
   r  = np.where(den>0, P/np.where(den>0,den,1), np.nan)
   M  = (w*(du*up + dv*vp)).sum(-1)/9.80616  # column KE production [W/m2]
   return P, D, r, M
#---------------------------------------------------------------------------------------------------
def calc_case(case):
   cache = f'{data_dir}/mcsp-mom-grad.v1.{case}.npz'
   if os.path.isfile(cache) and not recalculate: return dict(np.load(cache))
   files = sorted([f for f in glob.glob(f'{scratch}/{case}/run/output.121hr.INSTANT.*.nc') if 'rhist' not in f])
   if len(files)==0: print(f'  no files for {case}'); return None
   out = {k:[] for k in ['lat','area','time','shear','cos_lu']}
   for L in layers:
      for t in tends:
         for m in ['P','D','r','M']: out[f'{m}.{t}.{L}'] = []
   for f in files:
      ds = xr.open_dataset(f, decode_times=False)
      lat, area = ds['lat'].values, ds['area'].values
      zdu, zdv = get_uv_tend(ds)
      for it in range(ds.sizes['time']):
         d = ds.isel(time=it)
         active = d['mcsp_freq'].values > 0
         if active.sum()==0: continue
         sel = lambda name: d[name].transpose('ncol','lev').values[active]
         u, v = sel('U'), sel('V')
         pm, dp = sel('p_mid'), sel('pseudo_density')
         ps = d['ps'].values[active]; zdep = d['zm_depth'].values[active]
         mdu, mdv = sel('mcsp_du_out'), sel('mcsp_dv_out')
         tdu, tdv = zdu[it][active], zdv[it][active]
         tdict = {'mcsp':(mdu,mdv), 'zm':(tdu,tdv), 'cmt':(tdu-mdu,tdv-mdv)}
         full = pm >= (ps - zdep)[:,None]
         for L,(pbot,ptop,local) in layers.items():
            mask = full.copy() if ptop is None else (pm >= ptop)
            if pbot is not None: mask &= (pm < pbot)
            ref = mask if local else full
            for t,(du,dv) in tdict.items():
               P,D,r,M = layer_stats(mask, ref, dp, u, v, du, dv)
               out[f'P.{t}.{L}'].append(P); out[f'D.{t}.{L}'].append(D)
               out[f'r.{t}.{L}'].append(r); out[f'M.{t}.{L}'].append(M)
         out['lat'].append(lat[active]); out['area'].append(area[active])
         out['time'].append(np.full(active.sum(), d['time'].values))
         out['shear'].append(d['mcsp_shear'].values[active])
         # low (600-sfc) vs upper (top-600) shear alignment, nearest-level winds
         nc = pm.shape[0]; ii = np.arange(nc)
         k600 = np.argmin(np.abs(pm-60000.), axis=-1)
         ktop = np.argmax(full, axis=-1)            # first (highest) level inside ZM depth
         ksfc = pm.shape[1]-1
         slu, slv = u[ii,k600]-u[:,ksfc], v[ii,k600]-v[:,ksfc]
         suu, suv = u[ii,ktop]-u[ii,k600], v[ii,ktop]-v[ii,k600]
         den = np.hypot(slu,slv)*np.hypot(suu,suv)
         out['cos_lu'].append(np.where(den>0,(slu*suu+slv*suv)/np.where(den>0,den,1),np.nan))
      ds.close()
   out = {k:np.concatenate(v) for k,v in out.items()}
   out['nfiles'] = np.array(len(files))
   os.makedirs(data_dir, exist_ok=True); np.savez(cache, **out)
   return out
#---------------------------------------------------------------------------------------------------
if __name__ == '__main__':
   for case in case_list:
      print(f'{case}')
      o = calc_case(case)
      if o is None: continue
      print(f'  nfiles {int(o["nfiles"])}  active columns {len(o["lat"])}  ntime {len(np.unique(o["time"]))}')
#---------------------------------------------------------------------------------------------------
