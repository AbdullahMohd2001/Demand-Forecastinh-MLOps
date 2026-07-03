import importlib.abc
import importlib.resources
import sys

# Fix the Python 3.14 compatibility issue manually
if not hasattr(importlib.abc, 'Traversable'):
    importlib.abc.Traversable = importlib.resources.abc.Traversable

if __name__ == "__main__":
    from mlflow.cli import cli
    
    # Adjust argument mapping to match inner CLI execution structure
    sys.argv = ["mlflow", "server", "--host", "127.0.0.1", "--port", "5000"]
    try:
        cli()
    except SystemExit:
        pass