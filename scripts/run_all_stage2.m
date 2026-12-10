% 第二阶段 MATLAB 和 Octave 入口。

more off;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);

addpath(fullfile(root, 'src'));
addpath(fullfile(root, 'tests'));
addpath(fullfile(root, 'scripts'));

fprintf('信息：Cassini AACS Stage 2 fixed run\n');

if exist('OCTAVE_VERSION', 'builtin')
    fprintf('信息：Engine: GNU Octave %s\n', OCTAVE_VERSION);
else
    vv = ver('MATLAB');
    fprintf('信息：Engine: MATLAB %s\n', vv.Version);
end

nfail = run_stage2_tests();

try
    plot_stage2();
catch err
    fprintf('信息：PLOT_STAGE2_WARNING: %s\n', err.message);
end

if exist('OCTAVE_VERSION', 'builtin')
    if nfail > 0
        exit(1);
    else
        exit(0);
    end
end
