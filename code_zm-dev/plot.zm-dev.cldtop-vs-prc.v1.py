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
import glob, numpy as np, xarray as xr, matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------------------
# User settings

root = '/lcrc/group/e3sm/ac.whannah/scratch/chrys'
htype = 'output.121hr.INSTANT.nhours_x121'

case_list = [
    # (label, glob pattern of instantaneous scream history files)

    ('control',    f'{root}/E3SM.2026-ZM-TURB-01.F2010xx-ZM-CICE.ne30pg2.NN_8.ftm_0/run/*{htype}*'),
    ('ftm=0.1e-3', f'{root}/E3SM.2026-ZM-TURB-01.F2010xx-ZM-CICE.ne30pg2.NN_8.ftm_0.0001/run/*{htype}*'),
    ('ftm=0.5e-3', f'{root}/E3SM.2026-ZM-TURB-01.F2010xx-ZM-CICE.ne30pg2.NN_8.ftm_0.0005/run/*{htype}*'),
    ('ftm=1.0e-3', f'{root}/E3SM.2026-ZM-TURB-01.F2010xx-ZM-CICE.ne30pg2.NN_8.ftm_0.001/run/*{htype}*'),
]

fig_file = 'figs_zm-dev/zm-dev.cldtop-vs-prc.v1.png'

# precip bins [mm/day], log spaced
prec_bins = np.logspace(np.log10(0.5), np.log10(200.), 16)

# ZM counts as active only above this rate [mm/day], to drop columns where mb ~ 0
prec_min = 0.5

# optional lat bounds to focus on the tropics, set to None to use all columns
lat_bnds = (-30., 30.)

# --------------------------------------------------------------------------------------------------
# Helpers


def load_case(pattern):
    """Return flat arrays of (zm_prec [mm/day], cloud-top pressure [hPa]) for active points."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f'no files match: {pattern}')
    ds = xr.open_mfdataset(files, combine='by_coords', data_vars='minimal', coords='minimal',
                           compat='override')

    # --------------------------------------------------------------------------
    # optional tropical subset (native ncol grid carries lat as a data variable)
    if lat_bnds is not None and 'lat' in ds:
        lat = ds['lat']
        if 'time' in lat.dims:
            lat = lat.isel(time=0)
        mask = ((lat >= lat_bnds[0]) & (lat <= lat_bnds[1])).compute()
        ds = ds.where(mask, drop=True)

    prec = ds['zm_prec'].load() * 86400. * 1e3   # m/s -> mm/day
    klev = ds['zm_cldtop_klev'].load()
    pmid = ds['p_mid'].load()

    # --------------------------------------------------------------------------
    # pressure at the cloud-top level, NaN where ZM is inactive
    lev_dim = [d for d in pmid.dims if d not in klev.dims][0]
    kidx = klev.fillna(-1).astype(int)
    valid = (kidx >= 0) & (prec > prec_min)
    ptop = pmid.isel({lev_dim: kidx.clip(min=0)}) / 100.   # Pa -> hPa
    ptop = ptop.where(valid)

    prec_flat = prec.where(valid).values.ravel()
    ptop_flat = ptop.values.ravel()
    good = np.isfinite(prec_flat) & np.isfinite(ptop_flat)
    return prec_flat[good], ptop_flat[good]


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
