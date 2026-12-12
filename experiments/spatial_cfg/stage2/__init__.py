"""Stage 2: set thread limits BEFORE importing any numeric library."""
import os

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'RAYON_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['MALLOC_ARENA_MAX'] = '2'
