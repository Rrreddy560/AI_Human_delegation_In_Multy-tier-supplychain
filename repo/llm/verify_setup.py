"""Checks that your set-up reproduces the paper's rule-based results exactly.
Run from the llm folder:  python llm_agent_experiment.py --dry-run --out dryrun_check.csv
then:                     python verify_setup.py
"""
import pandas as pd, sys
exp = pd.read_csv('expected_dryrun.csv')
got = pd.read_csv('dryrun_check.csv')
m = exp.merge(got, on=['scenario', 'rep', 'design'], suffixes=('_expected', '_yours'))
if len(m) != len(exp):
    sys.exit(f'Only {len(m)} of {len(exp)} games found in dryrun_check.csv. Run the dry run with the default settings.')
diff = (m.cost_expected - m.cost_yours).abs().max()
print(f'{len(m)} games compared; largest cost difference {diff:.2e}')
print('PASS: your set-up matches the paper.' if diff < 1e-6 else
      'FAIL: costs differ. Check that sim/delegation.py is the latest copy (planner noise=4.0, jitter=0.0).')
