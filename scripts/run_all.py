import os
import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
os.chdir(directory.parent)
namespace = {'__name__': '__main__'}

for number in range(1, 8):
    path = directory / f'block_{number}.py'
    source = path.read_text(encoding='utf-8')
    exec(compile(source, str(path), 'exec'), namespace)

print('EXPERIMENT COMPLETE')
