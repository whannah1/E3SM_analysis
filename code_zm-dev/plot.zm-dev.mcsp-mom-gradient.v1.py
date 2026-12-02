#---------------------------------------------------------------------------------------------------
# Plot up-/down-gradient diagnostics of MCSP and ZM momentum tendencies
# (metrics computed by calc.zm-dev.mcsp-mom-gradient.v1.py - see its header for definitions)
#
# fig 1: distributions of the pattern cosine r (MCSP-active columns, all latitudes), one file per tendency:
#        mcsp-mom-gradient.v1.pdf-r.{mcsp,zm,cmt}.png
#        rows = tendency (mcsp, zm, cmt), cols = layer (sfc-500 local, zm-depth, and the 3 partition pieces)
#        (local sfc-850 omitted from figures: MCSP's cos profile is ~uniform there so r~0 by construction)
# fig 2: bulk column KE production of the deviation wind, sum(M*area)/sum(area_active) [W/m2],
#        vs mmc (all latitudes); rows = tendency, cols = same layers as fig 1; y-axes independent
#        (mmc=+0.1 is ~10x larger than the rest)
# fig 3: mechanism - full-depth r binned by alignment of upper vs low-level shear, plus the PDF of
#        that alignment (how many columns sit in each regime)
# text : figs_zm-dev/mcsp-mom-gradient.v1.txt
#---------------------------------------------------------------------------------------------------
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
home = os.getenv('HOME')
# reuse case list, layers and calc_case() from the calc script
exec(open(f'{home}/E3SM_analysis/code_zm-dev/calc.zm-dev.mcsp-mom-gradient.v1.py').read().split("if __name__ == '__main__':")[0])

fig_dir = f'{home}/E3SM_analysis/figs_zm-dev'
fig_name = f'{fig_dir}/mcsp-mom-gradient.v1'
# diverging: blue = negative coeff (should be down-gradient), gray = 0, red = positive (up-gradient)
clr = {'-0.1':'#1f4e99','-0.01':'#7ba3d9','0':'#7f7f7f','0.01':'#e39a86','0.1':'#a8261b'}
# latitude partitioning dropped (not insightful) - global only
lat_bands = {'all':(0,90)}
fig_layers = ['sfc-500','zm-depth','p:sfc-850','p:850-500','p:500-top']
llabel = {'sfc-500':'sfc-500 (local)','zm-depth':'full ZM depth','p:sfc-850':'part: sfc-850',
          'p:850-500':'part: 850-500','p:500-top':'part: 500-top'}
from matplotlib.lines import Line2D
case_handles = [Line2D([],[],color=clr[m],lw=2,label=f'mmc={m}') for m in mmc_list]
tlabel = {'mcsp':'MCSP','cmt':'ZM CMT (zm - mcsp)','zm':'ZM total (zm_horiz_winds_tend)'}
#---------------------------------------------------------------------------------------------------
data = {}
for m,case in zip(mmc_list,case_list):
   o = calc_case(case)
   if o is not None: data[m] = o
if len(data)==0: exit('no data')
mlist = [m for m in mmc_list if m in data]
#---------------------------------------------------------------------------------------------------
txt = []
txt.append('MCSP momentum up-/down-gradient test (121-hr instantaneous, MCSP-active columns)')
txt.append('r = cosine between (du,dv) and deviation wind (u-<u>,v-<v>) in the layer: >0 up-gradient, <0 down-gradient')
txt.append('M = column KE production of the deviation wind [W/m2], area-weighted mean over active columns')
txt.append('p: layers use the full-ZM-depth mean wind as reference; their M values sum to M(zm-depth)')
txt.append('D = <du u + dv v> (vs full wind, includes drag on mean wind), area-weighted mean [m2/s3]')
for m in mlist:
   o = data[m]; txt.append(f'mmc={m:>6}: active cols={len(o["lat"])}  snapshots={len(np.unique(o["time"]))}  files={int(o["nfiles"])}')
txt.append('')
hdr = f'{"tend":5} {"layer":9} {"band":6} ' + ' '.join([f'{"mmc="+m:>28}' for m in mlist])
txt.append(hdr)
txt.append(f'{"":22}' + ' '.join([f'{"M[W/m2] fr(r>0) med(r) D*1e5":>28}' for m in mlist]))
for t in tends:
   for L in layers:
      for b,(b0,b1) in lat_bands.items():
         row = f'{t:5} {L:9} {b:6} '
         for m in mlist:
            o = data[m]; al = np.abs(o['lat'])
            sel = (al>=b0) & (al<b1) & np.isfinite(o[f'r.{t}.{L}'])
            if sel.sum()==0 or (t=='mcsp' and m=='0'): row += f'{"-":>28} '; continue
            a = o['area'][sel]
            M = np.sum(o[f'M.{t}.{L}'][sel]*a)/a.sum()
            D = np.sum(o[f'D.{t}.{L}'][sel]*a)/a.sum()
            r = o[f'r.{t}.{L}'][sel]
            fp = np.sum(a*(r>0))/a.sum()
            row += f'{M:10.3f} {fp:6.2f} {np.median(r):5.2f} {D*1e5:5.2f} '
         txt.append(row)
      txt.append('')
open(fig_name+'.txt','w').write('\n'.join(txt)); print('\n'.join(txt))
#---------------------------------------------------------------------------------------------------
# fig 1: distributions of r
bins = np.linspace(-1,1,41); bc = 0.5*(bins[1:]+bins[:-1])
lay1 = fig_layers
# one figure per tendency (row) so each can be described separately in the write-up
for t in tends:
   fig, axs = plt.subplots(1, len(lay1), figsize=(20,3.8), sharex=True, constrained_layout=True)
   for j,L in enumerate(lay1):
      ax = axs[j]
      for m in mlist:
         if t=='mcsp' and m=='0': continue
         o = data[m]; r = o[f'r.{t}.{L}']; ok = np.isfinite(r)
         h,_ = np.histogram(r[ok], bins=bins, weights=o['area'][ok], density=True)
         ax.plot(bc, h, color=clr.get(m,'k'), lw=2, label=f'mmc={m}')
      ax.axvline(0, color='0.6', lw=0.8, zorder=0)
      ax.grid(alpha=0.25, lw=0.5)
      for sp in ['top','right']: ax.spines[sp].set_visible(False)
      ax.set_title(llabel[L], fontsize=10, loc='left')
      ax.set_xlabel('r  (<0 down-gradient, >0 up-gradient)')
      if j==0: ax.set_ylabel('area-weighted PDF')
   hd = [h for h in case_handles if not (t=='mcsp' and h.get_label()=='mmc=0')]
   fig.legend(handles=hd, loc='outside upper right', ncol=len(hd), frameon=False, fontsize=9)
   fig.suptitle(f'{tlabel[t]}: pattern cosine of momentum tendency vs deviation wind, MCSP-active columns  (part: = deviation from full-ZM-depth mean)', fontsize=11, x=0.01, ha='left')
   fig.savefig(f'{fig_name}.pdf-r.{t}.png', dpi=150); plt.close(fig)
#---------------------------------------------------------------------------------------------------
# fig 2: bulk KE production by latitude band vs mmc
xv = np.array([float(m) for m in mlist]); xs = np.arange(len(mlist))
bclr = {'all':'#222222'}
fig, axs = plt.subplots(len(tends), len(fig_layers), figsize=(20,9.5), sharex=True, constrained_layout=True)
for i,t in enumerate(tends):
   for j,L in enumerate(fig_layers):
      ax = axs[i,j]
      for b,(b0,b1) in lat_bands.items():
         y = []
         for m in mlist:
            o = data[m]; al = np.abs(o['lat']); sel = (al>=b0)&(al<b1)
            if sel.sum()==0 or (t=='mcsp' and m=='0'): y.append(np.nan); continue
            a = o['area'][sel]; y.append(np.sum(o[f'M.{t}.{L}'][sel]*a)/a.sum())
         ax.plot(xs, y, '-o', color=bclr[b], lw=2 if b=='all' else 1.5, ms=5, label=b)
      ax.axhline(0, color='0.6', lw=0.8, zorder=0)
      ax.grid(alpha=0.25, lw=0.5)
      for s in ['top','right']: ax.spines[s].set_visible(False)
      ax.set_xticks(xs, mlist)
      ax.set_title(f'{tlabel[t]}  |  {llabel[L]}', fontsize=10, loc='left')
      if i==len(tends)-1: ax.set_xlabel('mcsp_mom_coeff')
      if j==0: ax.set_ylabel('shear KE production [W/m2]')
fig.suptitle('Bulk KE production of the deviation (shear) wind, mean over MCSP-active columns  (>0 up-gradient; independent y-axes)', fontsize=11, x=0.02, ha='left')
fig.savefig(fig_name+'.bulk.png', dpi=150); plt.close(fig)
print(f'\n{fig_name}.pdf-r.{{mcsp,zm,cmt}}.png\n{fig_name}.bulk.png\n{fig_name}.txt')
#---------------------------------------------------------------------------------------------------
# fig 3: mechanism - full-depth r (and partition M) binned by alignment of upper vs low-level shear
cb = np.linspace(-1,1,11); cc = 0.5*(cb[1:]+cb[:-1])
fig, axall = plt.subplots(2, 3, figsize=(15,7), sharex=True, height_ratios=[2,1], constrained_layout=True)
axs = axall[0]
for j,t in enumerate(tends):
   ax = axs[j]
   for m in mlist:
      if t=='mcsp' and m=='0': continue
      o = data[m]; x = o['cos_lu']; y = o[f'r.{t}.zm-depth']; a = o['area']
      ok = np.isfinite(x)&np.isfinite(y)
      idx = np.digitize(x[ok], cb)-1
      mean = [np.sum((y[ok]*a[ok])[idx==k])/np.sum(a[ok][idx==k]) if np.sum(idx==k)>20 else np.nan for k in range(len(cc))]
      ax.plot(cc, mean, '-o', color=clr.get(m,'k'), lw=2, ms=4, label=f'mmc={m}')
   ax.axhline(0, color='0.6', lw=0.8, zorder=0); ax.axvline(0, color='0.6', lw=0.8, zorder=0)
   ax.grid(alpha=0.25, lw=0.5)
   for s in ['top','right']: ax.spines[s].set_visible(False)
   ax.set_title(f'{tlabel[t]}  |  zm-depth', fontsize=10, loc='left')
   if j==0: ax.set_ylabel('mean r  (>0 up-gradient)')
   # bottom row: how many columns are in each regime
   axb = axall[1,j]
   for m in mlist:
      o = data[m]; x = o['cos_lu']; ok = np.isfinite(x)
      h,_ = np.histogram(x[ok], bins=cb, weights=o['area'][ok], density=True)
      axb.plot(cc, h, '-', color=clr[m], lw=2)
   axb.axvline(0, color='0.6', lw=0.8, zorder=0); axb.grid(alpha=0.25, lw=0.5)
   for s in ['top','right']: axb.spines[s].set_visible(False)
   axb.set_xlabel('cos(low shear [600-sfc], upper shear [top-600])\n<0: shear reverses aloft')
   if j==0: axb.set_ylabel('PDF of active columns')
fig.legend(handles=case_handles, loc='outside upper right', ncol=5, frameon=False, fontsize=9)
fig.savefig(fig_name+'.mechanism.png', dpi=150); plt.close(fig)
# fraction of active columns where the shear reverses aloft
for m in mlist:
   o = data[m]; ok = np.isfinite(o['cos_lu'])
   print(f'mmc={m}: area fraction with cos_lu<0 (shear reverses aloft) = {np.sum(o["area"][ok]*(o["cos_lu"][ok]<0))/np.sum(o["area"][ok]):.2f}')
print(f'{fig_name}.mechanism.png')
