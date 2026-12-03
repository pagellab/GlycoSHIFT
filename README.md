# GlycoSHIFT

Interactive desktop viewer for LC–MS data in **mzML** format. GlycoSHIFT supports TIC and spectrum browsing, XIC extraction, RT×m/z heatmaps, chromatographic feature detection, delta-mass feature pairing, and MS2 comparison (including butterfly plots).

## Features

- **LC/MS** — TIC (MS1), click-to-spectrum, RT-range summed spectra, and XIC with ppm tolerance
- **Heatmap** — binned RT×m/z map with feature detection, optional deisotoping, and CSV / XIC export
- **Pairs & MS2** — search features by delta mass (e.g. 14 Da), abundance and RT filters, MS2 status indicators, and paired MS2 butterfly comparison

## Requirements

- Python **3.11+**
- An mzML file (convert vendor RAW with ProteoWizard `msconvert` if needed)

## Install and run

See **[docs/INSTALL.md](docs/INSTALL.md)** for virtualenv setup, editable install, and how to launch the app.

```bash
pip install -e ".[dev]"
glycoshift
```

## Short guide

See **[docs/GUIDE.md](docs/GUIDE.md)** for a walkthrough of opening data, detecting features, finding pairs, and comparing MS2 spectra.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use GlycoSHIFT in published work, please cite the accompanying manuscript.
