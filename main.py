"""Command-line entry point.

    python main.py run-main        # main campaign, Sections V.1-V.5 (1,020 runs; about 5 h on 2 cores)
    python main.py run-ablation    # ablation and sensitivity study, Section V.6 (990 runs; about 2.5 h on 2 cores)
    python main.py verify          # independent check with PYPOWER (runpf and runopf)
    python main.py analyze         # statistics (results/summary/) and figures (figures/)
    python main.py export-data     # write the test-system data to data/
    python main.py all             # everything above, in order

Runs are resumable: result files that already exist are skipped, so 'analyze' and 'verify'
work directly on the results stored in this repository.
"""
import argparse, os, runpy, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(ROOT, 'src')
sys.path.insert(0, SRC)

def analyze():
    for f in ('analyze_main.py', 'stats_tests.py', 'analyze_ablation_sensitivity.py'):
        print(f'== {f}', flush=True); runpy.run_path(os.path.join(SRC, f), run_name='__analysis__')

def main():
    ap = argparse.ArgumentParser(description='HHO vs PSO OPF benchmark (IREE manuscript 28660)')
    ap.add_argument('command', choices=['run-main', 'run-ablation', 'verify', 'analyze', 'export-data', 'all'])
    ap.add_argument('--workers', type=int, default=None, help='parallel processes (default: value in configs/)')
    a = ap.parse_args()
    if a.command in ('run-main', 'all'):
        import run_main; run_main.main(a.workers)
    if a.command in ('run-ablation', 'all'):
        import run_ablation_sensitivity; run_ablation_sensitivity.main(a.workers)
    if a.command in ('verify', 'all'):
        import verify_pypower; verify_pypower.main()
    if a.command in ('analyze', 'all'):
        analyze()
    if a.command in ('export-data', 'all'):
        import export_data; export_data.main()

if __name__ == '__main__':
    main()
