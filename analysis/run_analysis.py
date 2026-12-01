"""Reproduce the analysis, reusing saved fits.

Use --refit to replace fits or --regenerate to recreate the fixed data.
Run from the project directory.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true')
    parser.add_argument('--regenerate', action='store_true')
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parent:
        parser.error('Run this command from the extracted project directory.')
    if args.regenerate or not Path('data/media.csv').exists():
        run('-m', 'src.simulate')
    for family, wide, seed in [('normal', False, 73931), ('student', False, 73932),
                               ('normal', True, 73933), ('student', True, 73934)]:
        name = family + ('_wide' if wide else '')
        if args.refit or not Path(f'results/{name}/posterior.nc').exists():
            run('-m', 'src.fit', '--family', family, '--seed', str(seed),
                '--draws', str(8000 if family == 'normal' else 4000),
                *(['--wide'] if wide else []))
    run('-m', 'src.evaluate')
    run('-m', 'src.figures')
    run('-m', 'src.report_tables')
