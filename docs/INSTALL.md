# Install GlycoSHIFT

## Requirements

- Python 3.11 or newer
- Windows, macOS, or Linux with a graphical display (Qt GUI)

## Create a virtual environment

From the repository root:

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

## Install the package

```bash
python -m pip install -U pip
pip install -e ".[dev]"
```

The `[dev]` extra installs `pytest` and `ruff` for development. For a runtime-only install, use `pip install -e .`.

## Run the application

```bash
glycoshift
```

Or:

```bash
python -m glycoshift.app
```

Optional logging flags:

```bash
glycoshift -v
glycoshift --log-level DEBUG
```

## Run tests

```bash
pytest
```

## Input data (mzML)

GlycoSHIFT reads **mzML** files. No sample mzML is shipped with the repository.

To convert vendor RAW (or other formats) to mzML, use ProteoWizard [`msconvert`](https://proteowizard.sourceforge.io/):

```bash
msconvert your_file.raw --mzML
```

Point **File → Open mzML…** at the converted file when the app is running.
