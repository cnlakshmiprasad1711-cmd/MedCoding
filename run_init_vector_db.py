import os
import sys
import runpy

# Ensure backend package is on sys.path
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

script_path = os.path.abspath(os.path.join(backend_dir, '..', 'scripts', 'init_vector_db.py'))
if not os.path.exists(script_path):
    raise FileNotFoundError(f"init_vector_db.py not found at {script_path}")

print(f"Running seed script: {script_path}")
runpy.run_path(script_path, run_name='__main__')
