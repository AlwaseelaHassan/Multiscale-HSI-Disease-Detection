function validateEnvironment(cfg)
%VALIDATEENVIRONMENT Robust early validation without false negatives.
%
% Some Deep Learning Toolbox functions (for example dlgradient) can be
% package-dispatched in ways that make exist(name,'file') unreliable on
% certain MATLAB releases/installations. Therefore this validator does not
% declare dlgradient missing based on exist(). Instead it performs a real
% automatic-differentiation smoke test. The full SR/SSR/SSSR network APIs
% are then exercised by runArchitecturePreflight after the data are loaded.

% ---- Basic toolbox/API names that are safe to locate ---------------------
requiredNames = { ...
    'dlnetwork','sequenceInputLayer','convolution1dLayer','bilstmLayer', ...
    'featureInputLayer','fullyConnectedLayer','dropoutLayer','reluLayer', ...
    'tanhLayer','dlarray','adamupdate', ...
    'cvpartition','perfcurve','ttest','writetable','exportgraphics'};

missing = strings(0,1);
for i = 1:numel(requiredNames)
    name = requiredNames{i};
    % which() is more reliable here than exist(...,'file') for toolbox APIs.
    located = ~isempty(which(name));
    if ~located
        % Some classes may be visible to exist(...,'class') even if which
        % does not return a path.
        try
            located = exist(name,'class') ~= 0;
        catch
            located = false;
        end
    end
    if ~located
        missing(end+1,1) = string(name); %#ok<AGROW>
    end
end

if ~isempty(missing)
    error(['Required MATLAB functionality could not be located: %s. ' ...
        'Confirm that Deep Learning Toolbox and Statistics and Machine ' ...
        'Learning Toolbox are installed and on the MATLAB path.'], ...
        strjoin(missing,', '));
end

% ---- Real dlarray / dlfeval / dlgradient smoke test ---------------------
% Check automatic differentiation directly.
try
    x = dlarray(single([1 2 3]));
    g = dlfeval(@localAutodiffSmoke,x);
    gv = gather(extractdata(g));
    if any(~isfinite(gv),'all') || numel(gv) ~= 3
        error('Automatic differentiation returned an invalid gradient.');
    end
catch ME
    error(['Deep Learning Toolbox automatic differentiation smoke test ' ...
        'failed. The framework requires working dlarray, dlfeval, and ' ...
        'dlgradient support. Original error: %s'], ME.message);
end

% ---- Optional Wilcoxon test ---------------------------------------------
if cfg.statistics.runWilcoxonAlso && isempty(which('signrank'))
    warning(['signrank could not be located. Wilcoxon signed-rank ' ...
        'p-values will be reported as NaN; the primary paired t-test ' ...
        'analysis can still run.']);
end

fprintf(['Environment check passed, including a real dlgradient ' ...
    'automatic-differentiation smoke test.\n']);
end

function g = localAutodiffSmoke(x)
%LOCALAUTODIFFSMOKE Small differentiable calculation used only at startup.
y = sum(x.^2,'all');
g = dlgradient(y,x);
end
