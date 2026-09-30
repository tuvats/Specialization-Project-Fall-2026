% Converts every EMG_envelopeAUC_perActivity_PD*.mat table in
% FIG2_Electrophysiology/activity_dependent_EMGmodulations/DATA into a plain
% CSV file (same name, .csv extension) next to the original .mat file.
%
% Run this from MATLAB with the project folder accessible (edit dataFolder
% below if your checkout is in a different location).
%
% Python can't read these files directly because the data is stored as a
% MATLAB "table" object (MCOS-serialized), which scipy/pymatreader can't
% decode - CSV export from MATLAB itself is the simplest fix.

dataFolder = fullfile('..', '..', 'data', 'ActivityDependentDBS_DATA_CODE', ...
    '1_DATA_and_SCRIPTS', 'FIG2_Electrophysiology', 'activity_dependent_EMGmodulations', 'DATA');

files = dir(fullfile(dataFolder, 'EMG_envelopeAUC_perActivity_PD*.mat'));
fprintf('Found %d files in %s\n', length(files), dataFolder);

for i = 1:length(files)
    filePath = fullfile(files(i).folder, files(i).name);
    S = load(filePath);

    varNames = fieldnames(S);
    if numel(varNames) ~= 1
        fprintf('Skipping %s: expected exactly 1 variable, found %d\n', files(i).name, numel(varNames));
        continue
    end

    tbl = S.(varNames{1});
    if ~istable(tbl)
        fprintf('Skipping %s: variable "%s" is a %s, not a table\n', files(i).name, varNames{1}, class(tbl));
        continue
    end

    [~, name, ~] = fileparts(files(i).name);
    outPath = fullfile(files(i).folder, [name, '.csv']);
    writetable(tbl, outPath);
    fprintf('Wrote %s  (%d rows x %d columns: %s)\n', outPath, height(tbl), width(tbl), strjoin(tbl.Properties.VariableNames, ', '));
end
