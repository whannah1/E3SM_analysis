# shared case list for the c0 scaling write-up (all without ftm)
#   CTL and rhc0 are v3 runs; the tc0-only runs are v4 (bfb with v3 when the stochastic options are off)
scratch = '/lustre/orion/cli115/proj-shared/hannah6/e3sm_scratch'
cases = [ # (label, case name, color)
  ('CTL',       'E3SM.2026-ZM-DEV-03.ne30pg2',                  'k'),
  ('rhc0',      'E3SM.2026-ZM-DEV-06.ne30pg2.rhc0_T',           'tab:blue'),
  ('tc0 x0.4',  'E3SM.2026-ZM-DEV-06.ne30pg2.tc0_T.c0tc_0.4',   'tab:orange'),
  ('tc0 x2',    'E3SM.2026-ZM-DEV-06.ne30pg2.tc0_T.c0tc_2',     'tab:red'),
]
t1, t2 = 0., 5*365.       # years 1-5 [days since start]
mon1, nmon = 0, 60        # same window in monthly files
