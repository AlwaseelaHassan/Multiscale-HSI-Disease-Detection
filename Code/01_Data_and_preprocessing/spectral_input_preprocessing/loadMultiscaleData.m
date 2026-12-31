function data = loadMultiscaleData(cfg)
%LOADMULTISCALEDATA Load Leaf/GC/UAS, verify pairing, harmonize wavelengths.

S = cell(1,3);
for s = 1:3
    S{s} = loadScaleDataset( ...
        fullfile(dataset_directory(fullfile(cfg.rootDir,"..","..")),cfg.data.files(s)), ...
        cfg.data.dataVariables(s),cfg.data.labelVariables(s), ...
        cfg.data.wavelengthVariables(s),cfg.data.fallbackRangesNm(s,:), ...
        cfg.scales(s));
end

N = numel(S{1}.Y);
for s = 2:3
    if numel(S{s}.Y) ~= N
        error('All three scales must contain the same number of paired samples.');
    end
    if ~isequal(string(S{s}.Y),string(S{1}.Y))
        error(['Labels do not match sample-by-sample across scales. ' ...
            'Random pairing is not permitted.']);
    end
end

startNm = ceil(max(cellfun(@(x) min(x.wavelengths),S)) / ...
    cfg.data.commonGridStepNm) * cfg.data.commonGridStepNm;
endNm = floor(min(cellfun(@(x) max(x.wavelengths),S)) / ...
    cfg.data.commonGridStepNm) * cfg.data.commonGridStepNm;

if endNm <= startNm
    error('The three sensors do not have a usable overlapping wavelength range.');
end
commonWavelengths = (startNm:cfg.data.commonGridStepNm:endNm)';
if numel(commonWavelengths) < 10
    error('Common wavelength grid contains fewer than 10 bands.');
end

X = cell(1,3);
for s = 1:3
    X{s} = interpolateCube(S{s}.X,S{s}.wavelengths,commonWavelengths);
end

data.scales = cfg.scales;
data.X = X;
data.labels = S{1}.Y;
data.classNames = string(categories(data.labels));
data.numClasses = numel(data.classNames);
if data.numClasses ~= 2
    error('This framework currently expects exactly two disease classes.');
end
data.wavelengths = commonWavelengths;
data.numSamples = N;
assert(N==339,'Expected 339 matched sequences.');
data.plotID = repelem((1:113)',3);
data.measurementID = repmat((1:3)',113,1);
data.sampleID = "P"+string(data.plotID)+"-"+string(data.measurementID);
groupLabels = data.labels(1:3:end);
assert(all(data.labels==groupLabels(data.plotID)), 'Within-plot labels differ.');
data.wavelengthSource = [S{1}.wavelengthSource,S{2}.wavelengthSource,S{3}.wavelengthSource];
data.numDates = [S{1}.numDates,S{2}.numDates,S{3}.numDates];
end

function Y = interpolateCube(X,wl,newWl)
Bnew = numel(newWl);
T = size(X,2);
N = size(X,3);
Y = zeros(Bnew,T,N,'single');
for t = 1:T
    block = squeeze(X(:,t,:)); % bands x samples
    yi = interp1(wl,double(block),newWl,'linear');
    if any(~isfinite(yi),'all')
        error('Non-finite value produced during wavelength interpolation.');
    end
    Y(:,t,:) = single(reshape(yi,[Bnew 1 N]));
end
end
