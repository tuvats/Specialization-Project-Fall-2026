% Inspect the per-participant WearGait-PD .mat files (Synapse syn52540892): which tasks each
% participant has (duration in s, 'empty' if the task has no samples), and the activity /
% clinical annotation labels over all files.
%
% Each <ID>.mat holds one struct per task (Balance, SelfPace, ..., TandemGait) with 100 Hz
% timetables: Annotation (GeneralEvent, ClinicalEvent), Walkway, Insole, IMU_acc, IMU_gyr,
% IMU_mag, IMU_velInc, IMU_orient. MATLAB timetables cannot be read by Python's scipy.
%
% Run from the project root:
%   matlab -batch "addpath('code/weargait'); cd('data/WearGait-PD'); inspect_weargait"
% (not run(...): run() switches to the script's own folder and would find no .mat files)

tasks = {'Balance','SelfPace','SelfPace_mat','SelfPace_matTURN','HurriedPace','HurriedPace_mat','TUG','TandemGait'};
files = dir(fullfile('**', '*.mat'));  % recursive: works before and after organize_weargait.py
allGen = strings(0); allClin = strings(0);

fprintf('%-18s%s\n', 'participant', strjoin(tasks, ' | '));
for k = 1:numel(files)
    S = load(fullfile(files(k).folder, files(k).name));
    if ~isfield(S, 'SelfPace') && ~isfield(S, 'Balance')
        continue  % single-task files (e.g. *_SelfPace_doorpat.mat) have a different layout
    end
    row = sprintf('%-18s', erase(files(k).name, '.mat'));
    for t = 1:numel(tasks)
        if ~isfield(S, tasks{t}) || ~isfield(S.(tasks{t}), 'Annotation')
            row = [row '    -   '];
        elseif height(S.(tasks{t}).Annotation) == 0
            row = [row '  empty '];
        else
            A = S.(tasks{t}).Annotation;
            row = [row sprintf('%6.0fs ', seconds(A.Properties.RowTimes(end) - A.Properties.RowTimes(1)))];
            allGen = [allGen; string(A.GeneralEvent)];
            allClin = [allClin; string(A.ClinicalEvent)];
        end
    end
    fprintf('%s\n', row);
end

fprintf('\nGeneralEvent (activity) label counts, 100 Hz samples:\n');
[u, ~, j] = unique(allGen(~ismissing(allGen)));
disp(table(u, accumarray(j, 1), 'VariableNames', {'label', 'samples'}));
fprintf('ClinicalEvent label counts, 100 Hz samples:\n');
[u, ~, j] = unique(allClin(~ismissing(allClin)));
disp(table(u, accumarray(j, 1), 'VariableNames', {'label', 'samples'}));
