% Export the time-aligned raw recordings of the DABI dataset (Louie et al. 2026, Nature Medicine;
% DABI project F3RE38A785JW) from MATLAB .mat files to CSV, so they can be used in Python.
%
% Input:  data/DABI-Louie2026/Figure2A/P*/P*_file*.mat and Figure3A.mat, each with a struct
%         aligned_data holding tables/structs on a shared time axis (seconds from recording start).
% Output: data/DABI-Louie2026/export/<recording>/
%           lfp_left.csv, lfp_right.csv        t_s, unix_ms, key0..key3 (GPi/cortex LFP, 500 Hz)
%           accel_left.csv, accel_right.csv    t_s, x, y, z (implant accelerometer)
%           delsys_<rate>Hz.csv                t_s + all Delsys channels sampled at that rate (EMG, IMU)
%           xsens.csv                          Xsens full-body kinematics (Time + 420 columns)
%           gait_events.csv                    LHS, LTO, RHS, RTO (s)
%           adaptive_left.csv, adaptive_right.csv   (only if recorded) t_s + aDBS state, amplitude (mA), detector outputs
%           device_settings_left.csv, device_settings_right.csv   (if present) sensing settings
%         data/DABI-Louie2026/export/recordings.csv   one row per recording (patient, start time, durations, ...)
%
% Run from the project root:
%   matlab -batch "addpath('code/matlab'); export_dabi"

root = fullfile('data', 'DABI-Louie2026');
out_root = fullfile(root, 'export');
files = [dir(fullfile(root, 'Figure2A', '**', '*.mat')); dir(fullfile(root, 'Figure3A.mat'))];
summary = table();

for k = 1:numel(files)
    [~, name] = fileparts(files(k).name);
    a = load(fullfile(files(k).folder, files(k).name)).aligned_data;
    out = fullfile(out_root, name);
    if ~exist(out, 'dir'), mkdir(out); end

    % LFP and implant accelerometer, per hemisphere
    for side = ["left", "right"]
        L = a.(side + "_LFP_table");
        keys = L.Properties.VariableNames(startsWith(L.Properties.VariableNames, 'key'));
        T = [table(a.(side + "_taxis"), L.DerivedTime, 'VariableNames', {'t_s', 'unix_ms'}), L(:, keys)];
        writetable(T, fullfile(out, "lfp_" + side + ".csv"));

        A = a.(side + "_Accel_table");
        writetable(table(a.(side + "_accel_taxis"), A.XSamples, A.YSamples, A.ZSamples, ...
            'VariableNames', {'t_s', 'x', 'y', 'z'}), fullfile(out, "accel_" + side + ".csv"));

        if isfield(a, side + "_adaptive_table")
            AD = a.(side + "_adaptive_table");
            keep = AD.Properties.VariableNames(9:end);  % skip packet bookkeeping columns
            AD = AD(:, keep);
            for v = keep  % cells / logicals -> numbers so writetable gives plain columns
                if iscell(AD.(v{1})), AD.(v{1}) = string(AD.(v{1})); end
                if islogical(AD.(v{1})), AD.(v{1}) = double(AD.(v{1})); end
            end
            writetable([table(a.(side + "_adaptive_taxis"), 'VariableNames', {'t_s'}), AD], fullfile(out, "adaptive_" + side + ".csv"));
        end

        if isfield(a, 'DeviceSettings') && isfield(a.DeviceSettings, capitalize(side))
            s = a.DeviceSettings.(capitalize(side));
            if isfield(s, 'timeDomainSettings') && istable(s.timeDomainSettings)
                writetable(s.timeDomainSettings, fullfile(out, "device_settings_" + side + ".csv"));
            end
        end
    end

    % Delsys: one CSV per sampling rate (EMG and IMU channels come at different rates)
    D = a.Delsys;
    names = string(D.Chan_names);
    rates = round(D.srates(:), 2);
    for r = unique(rates)'
        chans = names(rates == r);
        n = min(arrayfun(@(c) numel(D.Data.(matlab.lang.makeValidName(c))), chans));
        M = zeros(n, numel(chans));
        for j = 1:numel(chans)
            x = D.Data.(matlab.lang.makeValidName(chans(j)));
            M(:, j) = x(1:n);
        end
        t = D.Time.(matlab.lang.makeValidName(chans(1)));
        T = array2table([t(1:n)', M], 'VariableNames', ["t_s", chans']);
        writetable(T, fullfile(out, sprintf('delsys_%gHz.csv', round(r))));
    end

    writetable(a.Xsens, fullfile(out, 'xsens.csv'));
    writetable(a.gait_events, fullfile(out, 'gait_events.csv'));

    % overview row
    ge = a.gait_events{:, :};
    duration = a.left_taxis(end) - a.left_taxis(1);
    patient = regexp(name, '^P\d+', 'match', 'once');
    if isempty(patient), patient = 'Figure3A'; end
    start = datetime(a.left_LFP_table.DerivedTime(1) / 1000, 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC');
    summary = [summary; table(string(name), string(patient), start, duration, numel(keys), ...
        numel(names), height(a.Xsens), sum(~isnan(ge(:))), max(ge(:)), isfield(a, 'left_adaptive_table'), ...
        'VariableNames', {'recording', 'patient', 'start_utc', 'duration_s', 'lfp_channels_per_side', ...
        'delsys_channels', 'xsens_samples', 'gait_events', 'last_gait_event_s', 'has_adaptive'})];
    fprintf('%-14s %6.1f s  exported\n', name, duration);
end
writetable(summary, fullfile(out_root, 'recordings.csv'));
disp(summary);

function s = capitalize(s)
    s = string(s); s = upper(extractBefore(s, 2)) + extractAfter(s, 1);
end
