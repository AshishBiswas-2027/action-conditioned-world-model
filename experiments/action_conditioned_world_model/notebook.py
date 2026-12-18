"""Build a readable offline Kaggle notebook from the tested source files."""
from pathlib import Path
import nbformat as nb


def build():
    """Embed plain Python in visible cells and launch the same CLI as CPU runs."""
    book = nb.v4.new_notebook()
    cells = book.cells
    cells.append(nb.v4.new_markdown_cell("""# Can a model see the effect of an action?
Enable one GPU or leave CPU selected. Run All. Default budgets match the CPU study.
The setup cells write only into a dedicated directory. Use a fresh run name after changing settings.
For recovery set RESTORE to a trusted extracted output directory containing protocol.json and the .pt files."""))
    cells.append(nb.v4.new_code_cell("""from pathlib import Path
import shutil, subprocess, sys
from IPython.display import display, Image
import pandas as pd

SEED = 42
VISION = 3
EPOCHS = 10
EXTRA = 3
RESTORE = None
root = Path.cwd() / "disk_study"
root.mkdir(exist_ok=True)
output = root / f"seed_{SEED}"
if RESTORE and not output.exists():
    shutil.copytree(RESTORE, output)"""))
    for file in ['data','vision','train','dynamics','evaluate','intervene','stochastic','planning','run']:
        code = Path(file+'.py').read_text()
        cells.append(nb.v4.new_markdown_cell('### '+file+' — '+code.splitlines()[0].strip('"')))
        cells.append(nb.v4.new_code_cell(f"""source = r'''{code}'''
(root / "{file}.py").write_text(source)"""))
    cells.append(nb.v4.new_code_cell("""command = [sys.executable, "-u", "run.py", "--folder", str(output),
           "--seed", str(SEED), "--vision", str(VISION), "--epochs", str(EPOCHS),
           "--extra", str(EXTRA)]
with (output.parent / "epochs.log").open("a") as log:
    process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
        log.write(line)
    if process.wait():
        raise RuntimeError("Training failed. Review the log above.")"""))
    cells.append(nb.v4.new_markdown_cell("""Rows in trajectory.png show truth, persistence, masked GRU and conditioned GRU.
In the animation, columns show left and right. Rows show truth, masked and conditioned predictions."""))
    cells.append(nb.v4.new_code_cell("""for table in sorted(output.glob("*.csv")):
    print(table.name)
    display(pd.read_csv(table))
for figure in ["error.png", "trajectory.png", "reconstruction.png", "branches.gif"]:
    display(Image(filename=str(output / figure)))
print(shutil.make_archive(str(root.parent / "world_model_results"), "zip", root))"""))
    book.metadata.kernelspec = dict(name='python3', language='python',display_name='Python 3')
    nb.validate(book)
    nb.write(book, 'notebooks/kaggle.ipynb')


if __name__ == '__main__':
    build()
