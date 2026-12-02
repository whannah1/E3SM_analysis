# AGENTS.md

Guidance for AI agents running or writing analysis scripts in this repo. See README.md for background.

## Running scripts

- Python env: `ux_env` (micromamba). The default `python` on Frontier has no xarray.
  ```shell
  micromamba run -n ux_env python code_zm-dev/<script>.py
  # if micromamba isn't on PATH: ~/.local/bin/micromamba run -n ux_env python ...
  ```
- Helper modules `hapy` (~/hapy) and `wavenumber_frequency_functions` (~/wavenumber_frequency) come from
  `PYTHONPATH` set in ~/.bashrc. If an import fails, check that PYTHONPATH is set in the shell.
- Scripts are run from the repo root or their own directory. Most use absolute paths (HOME, scratch), so either works.
- Login nodes are fine for moderate jobs (a 6-month ne30pg2 comparison with 3D monthly + 121-hr fields takes ~3 min,
  mostly I/O). For multi-year 3D or daily high-frequency analysis, use an interactive batch job (see README.md).
- Don't print to the terminal in bulk; have scripts write a concise summary table (and a `.txt` next to the figure).

## Layout and conventions

- `code_<topic>/` scripts, `figs_<topic>/` figures (same topic name). Non-interactive plotting: `matplotlib.use('Agg')`.
- Script names: `<plot|calc>.<topic>.<description>.v<N>.py`. Make a new version (v2, v3, ...) rather than
  rewriting a script whose results are already quoted in notes; small fixes in place are fine.
- Heavy intermediate results are cached as pickles in `data_temp/`, keyed by case name. Scripts have a
  `recalculate = False` flag; set it True (or delete the pickle) after a case has new output.
- Header comment block at the top of each script: what it computes, which cases, which output stream/time range.

## Model output (EAMxx, Frontier)

- Scratch: `/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch/<case>/run/`
- History files: `output.<stream>.<AVERAGE|INSTANT>.<freq>.<date>.nc`, streams set by the run script
  (e.g. `1ma` monthly mean, `1da` daily mean, `121hr` 121-hour instantaneous). Exclude `*.rhist.*` files (restart history).
- Open with `decode_times=False`; `time` is days since start. For many files use
  `xr.open_mfdataset(..., combine='nested', concat_dim='time', data_vars='minimal', coords='minimal', compat='override')`.
- Data are on the native physics grid (`ncol`, ne30pg2 = 21600 columns) with `lat`, `lon`, `area` in each file.
  Area-weight all means. Don't remap unless a script needs lat/lon (see `regrid.eamxx.py`).
- Land fraction is not in EAMxx output: read `landfrac` from the case's land history file
  `<case>/run/<case>.elm.h0.0001-01.nc` (squeeze, nan_to_num). "Ocean" = `landfrac < 0.01`.
- Run scripts that define each case (options, output fields) live in ~/E3SM as `run_E3SM.<year>.<name>.olcf.py`,
  and a copy is saved in each case directory as `run_script.<timestamp>.py`.

## Units gotchas

- `precip_total_surf_mass_flux`, `precip_liq/ice_surf_mass_flux`, `zm_prec`, `zm_snow`: **m/s** (x 86400e3 -> mm/day).
- `evap_ds_out`, `mcsp_ds_out`: dry static energy tendency in **J/kg/s** despite "K/s" metadata (divide by cp).
- `zm_T_mid_tend`, `zm_qv_tend`: the total change across the ZM process (convective heating, evaporation,
  MCSP, momentum dissipation, and detrained-ice fusion heating), so use these for column energy budgets.
- `zm_detr_qc`, `zm_detr_qi`: kg/kg/s. Column integral = sum(x * dp/g).
- `zm_cldtop_klev`: model level index of convective cloud top (smaller = higher; 0 = model top); look up p_mid or T_mid
  at that index rather than averaging the index. `zm_depth` is in Pa.
- `pseudo_density` is the layer dp in Pa (only in streams that request it). If absent, approximate interfaces from
  `p_mid` and `ps`.
- Net TOA radiation: `SW_flux_dn_at_model_top - SW_flux_up_at_model_top - LW_flux_up_at_model_top`.
- Constants used across scripts: cp=1004.64, g=9.80616, Lv=2.501e6, Lf=3.337e5.

## ZM development (code_zm-dev)

- Cases are named `E3SM.<prefix>.<grid>.<opt>_<val>...`, e.g. `E3SM.2026-ZM-DEV-05.ne30pg2.pfrz_T`.
  Compare only cases built from the same source branch; check the run script NOTES for which runs are valid baselines.
- Project notes: ~/E3SM/notes_zm_stochastic.md and handoff files in ~/E3SM (`handoff_*.md`).
