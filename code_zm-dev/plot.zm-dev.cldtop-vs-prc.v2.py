#!/usr/bin/env python3
# --------------------------------------------------------------------------------------------------
# Composite ZM convective cloud-top pressure by ZM precipitation rate, control vs frac_turb_mix.
#
# Answers the reviewer question on PR #9052: does frac_turb_mix systematically make ZM shallower?
# For every column/time where ZM is active, look up the pressure at zm_cldtop_klev, then bin by
# zm_prec and plot the median (with 25-75% range) for each case. Also plots the PDF of cloud-top
# pressure over all active points.
#
# Needs INSTANTANEOUS EAMxx output (averaging an index field is meaningless) containing:
#   zm_prec [m/s], zm_cldtop_klev [0-based level index, -1 = inactive], p_mid [Pa]
# --------------------------------------------------------------------------------------------------
import os, glob, numpy as np, xarray as xr, matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------------------
# User settings

# v2: DEV-08 runs on Frontier - turbulent detrainment only (ftd) vs symmetric (fte=ftd)
root = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
htype = 'output.121hr.INSTANT.nhours_x121'
v8 = 'E3SM.2026-ZM-DEV-08.ne30pg2'

case_list = [
    # (label, glob pattern of instantaneous scream history files)
    ('control',      f'{root}/{v8}/run/{htype}.*.nc'),
    ('ftd=0.1e-4',   f'{root}/{v8}.ftd_1e-5/run/{htype}.*.nc'),
    ('ftd=0.5e-4',   f'{root}/{v8}.ftd_5e-5/run/{htype}.*.nc'),
    ('ftd=1.0e-4',   f'{root}/{v8}.ftd_0.0001/run/{htype}.*.nc'),
    ('fte=ftd=1.0e-4', f'{root}/{v8}.fte_0.0001.ftd_0.0001/run/{htype}.*.nc'),
]

fig_file = os.getenv('HOME')+'/E3SM_analysis/figs_zm-dev/zm-dev.cldtop-vs-prc.v2.turb-detr.png'

# precip bins [mm/day], log spaced
prec_bins = np.logspace(np.log10(0.5), np.log10(200.), 16)

# ZM counts as active only above this rate [mm/day], to drop columns where mb ~ 0
prec_min = 0.5

# optional lat bounds to focus on the tropics, set to None to use all columns
lat_bnds = (-30., 30.)

# --------------------------------------------------------------------------------------------------
# Helpers


def load_file(f):
    """Return flat arrays of (zm_prec [mm/day], cloud-top pressure [hPa]) for active points in one file."""
    with xr.open_dataset(f, decode_times=False) as ds:
        if lat_bnds is not None and 'lat' in ds:
            lat = ds['lat']
            if 'time' in lat.dims: lat = lat.isel(time=0)
            icol = np.where((lat.values >= lat_bnds[0]) & (lat.values <= lat_bnds[1]))[0]
            ds = ds.isel(ncol=icol)
        prec = ds['zm_prec'].values * 86400. * 1e3            # m/s -> mm/day  [time,ncol]
        klev = np.nan_to_num(ds['zm_cldtop_klev'].values, nan=-1).astype(int)
        pmid = ds['p_mid'].transpose('time','ncol','lev').values   # [time,ncol,lev]
    valid = (klev >= 0) & (prec > prec_min)
    ptop = np.take_along_axis(pmid, np.clip(klev,0,None)[...,None], axis=-1)[...,0] / 100.
    return prec[valid], ptop[valid]


def load_case(pattern):
    """Concatenate active points over all (non-restart) files of a case."""
    files = [f for f in sorted(glob.glob(pattern)) if 'rhist' not in f]
    if not files:
        raise FileNotFoundError(f'no files match: {pattern}')
    out = [load_file(f) for f in files]
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def binned_stats(x, y, bins):
    """Median and 25/75 percentiles of y in bins of x, plus counts."""
    nb = len(bins) - 1
    med, p25, p75, cnt = (np.full(nb, np.nan) for _ in range(4))
    idx = np.digitize(x, bins) - 1
    for b in range(nb):
        sel = y[idx == b]
        cnt[b] = sel.size
        if sel.size >= 20:
            med[b] = np.median(sel)
            p25[b], p75[b] = np.percentile(sel, [25, 75])
    return med, p25, p75, cnt


# --------------------------------------------------------------------------------------------------
# Main

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
bin_ctr = np.sqrt(prec_bins[:-1] * prec_bins[1:])

for label, pattern in case_list:
    prec, ptop = load_case(pattern)
    med, p25, p75, cnt = binned_stats(prec, ptop, prec_bins)
    print(f'{label:>14}: {prec.size} active points, median cloud top {np.median(ptop):.0f} hPa')

    line, = ax1.plot(bin_ctr, med, marker='o', label=label)
    ax1.fill_between(bin_ctr, p25, p75, color=line.get_color(), alpha=0.2)

    # ax2.hist(ptop, bins=np.arange(100., 1000., 25.), density=True, histtype='step',
    #          orientation='horizontal', color=line.get_color(), label=label)

    edges = np.arange(100., 1000., 25.)
    pdf, _ = np.histogram(ptop, bins=edges, density=True)
    ax2.plot(pdf, 0.5*(edges[1:] + edges[:-1]), color=line.get_color(), label=label)

ax1.set_xscale('log')
ax1.invert_yaxis()
ax1.set_xlabel('ZM precipitation [mm/day]')
ax1.set_ylabel('ZM cloud-top pressure [hPa]')
ax1.set_title('Cloud top binned by ZM precip (median, 25-75%)')
ax1.legend()

ax2.invert_yaxis()
ax2.set_xlabel('PDF')
ax2.set_ylabel('ZM cloud-top pressure [hPa]')
ax2.set_title('All active ZM points')

fig.tight_layout()
fig.savefig(fig_file, dpi=150)
print(f'wrote {fig_file}')
