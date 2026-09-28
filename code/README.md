# FIF inspection

`inspect_fif.py` inspects recordings without changing the data. It reports
sampling rate, duration, channels, filter metadata, annotations, and trigger
values. Trigger sample counts are not event counts, and numerical trigger
values are not assigned activity labels without the experiment's mapping.

With a working Python environment, install dependencies:

```powershell
python -m pip install mne numpy matplotlib
```

From the project root, inspect all seven decoder recordings:

```powershell
python code/inspect_fif.py
```

Inspect one recording and browse its signals:

```powershell
python code/inspect_fif.py data/ActivityDependentDBS_DATA_CODE/2_CODE/DECODER/Data/P3/fif/dataFile_OFF.fif --plot
```

You can also pass a different directory to search recursively. The default
data directory is resolved relative to the script, independent of the working
directory. Close the plot window to finish a plotting run.

The channel types and filters printed by this script are stored metadata;
they do not independently establish sensor identity or preprocessing history.
