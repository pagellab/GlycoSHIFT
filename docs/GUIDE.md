# GlycoSHIFT short guide

## Open a file

1. Start the app (`glycoshift`).
2. Use **File → Open mzML…** (or `Ctrl+O`) and select an mzML file.
3. The TIC (MS1) loads in the **LC/MS** tab. Indexed MS2 precursors are available in the **MS2** tab and on the heatmap.

**File → Save settings…** / **Load settings…** store UI parameters (bins, feature detection, XIC options) as JSON. Window layout is restored automatically between sessions.

## LC/MS tab

- **Click the TIC** to show the MS1 spectrum at that retention time.
- **Select an RT range** (**File → Select RT range…**, or `Ctrl+R`) to sum MS1 spectra over that window.
- Enter an **m/z** (and optional **Tol (ppm)**) to add an **XIC**. You can also set an m/z min/max window.
- Optional XIC smoothing and **Mark XIC peaks** help inspect chromatographic peaks.

## Heatmap and features

1. Open the **Heatmap** tab.
2. Set **RT bin (s)** and **m/z bin**, then **Recompute heatmap**.
3. In **Feature detection**, set filters as needed (S/N cutoff, RT width, m/z/RT ranges, optional deisotoping).
4. Click **Run feature detection (skip empty m/z bins)**.
5. Detected features appear in the **Features** dock: select a row to highlight it; use **Export features CSV…** to save the table.
6. Optional: **Highlight all features**, **Highlight all MS2**, or **Export top 50 XIC PNGs…** for inspection.

## Pairs and MS2

1. Open the **Pairs** dock (right side; may be tabbed with Features).
2. Set search parameters (defaults are suitable for a ~14 Da shift):
   - **Delta mass (Da)** — `14.0`
   - **Delta mass tol (Da)** — `0.02`
   - **Max |dRT apex| (s)** — `60`
   - **Max abundance ratio** — `3`
3. Click **Find pairs**. Matching feature pairs fill the table.
4. The **MS2** column uses a traffic-light indicator for whether both members have matching MS2 evidence.
5. Select a pair to highlight both features; click the MS2 cell (when available) to open the **MS2 butterfly** comparison.
6. **Export pairs CSV…** writes the current pair list.

### Offline pair search from a CSV

After exporting features, you can run the same style of search without the GUI:

```bash
python scripts/find_14da_feature_pairs.py path/to/features.csv
```

See that script’s `--help` for delta mass, tolerance, RT, and abundance options.
