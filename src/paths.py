"""Central paths of the repository (all relative to the repository root)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CONFIGS = os.path.join(ROOT, 'configs')
RES_MAIN = os.path.join(ROOT, 'results', 'main')                      # 1,020 runs of Sections V.1-V.5
RES_EXTRA = os.path.join(ROOT, 'results', 'ablation_sensitivity')     # 990 runs of Section V.6
SUMMARY = os.path.join(ROOT, 'results', 'summary')
FIGURES = os.path.join(ROOT, 'figures')
def config(name):
    with open(os.path.join(CONFIGS, name), encoding='utf8') as f:
        return json.load(f)
def summary_file(name): return os.path.join(SUMMARY, name)
