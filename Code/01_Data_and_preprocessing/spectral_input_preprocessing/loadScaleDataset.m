function S = loadScaleDataset(fileName,dataVar,labelVar,wavelengthVar,fallbackRange,scaleName)
%LOADSCALEDATASET Load one scale and convert date-blocked rows to B x T x N.

if ~isfile(fileName)
    error('File not found: %s',fileName);
end
C = load(fileName);

if ~isfield(C,dataVar)
    error('Variable %s not found in %s.',dataVar,fileName);
end
if ~isfield(C,labelVar)
    error('Variable %s not found in %s.',labelVar,fileName);
end

M = double(C.(dataVar));
Y = categorical(C.(labelVar)(:));
N = numel(Y);

if ~ismatrix(M) || ~isnumeric(M)
    error('%s data must be a numeric 2-D matrix.',scaleName);
end

% Expected project organization: all N samples for date 1, followed by all
% N samples for date 2, and so on. If rows do not fit but columns do, safely
% transpose the matrix.
if mod(size(M,1),N) ~= 0
    if mod(size(M,2),N) == 0
        M = M';
    else
        error(['%s data dimensions are incompatible with %d labels. ' ...
            'Neither matrix dimension is divisible by the label count.'], ...
            scaleName,N);
    end
end

numDates = size(M,1)/N;
numBands = size(M,2);

if isfield(C,wavelengthVar)
    wavelengths = double(C.(wavelengthVar)(:));
    wavelengthSource = "explicit";
else
    wavelengths = linspace(fallbackRange(1),fallbackRange(2),numBands)';
    wavelengthSource = "fallback_range";
    warning(['%s has no %s. Using fallback range %.1f-%.1f nm. ' ...
        'Use the exact wavelength vector before biological interpretation.'], ...
        scaleName,wavelengthVar,fallbackRange(1),fallbackRange(2));
end

if numel(wavelengths) ~= numBands
    error('%s wavelength count (%d) does not equal number of bands (%d).', ...
        scaleName,numel(wavelengths),numBands);
end

[wavelengths,order] = sort(wavelengths);
M = M(:,order);
if any(~isfinite(wavelengths)) || any(diff(wavelengths)<=0)
    error('%s wavelengths must be finite and strictly increasing.',scaleName);
end

X = permute(reshape(M,[N,numDates,numBands]),[3 2 1]);
X = fillNonfiniteLocal(X);

S.scale = string(scaleName);
S.X = single(X);
S.Y = Y;
S.wavelengths = wavelengths;
S.numDates = numDates;
S.numBands = numBands;
S.wavelengthSource = wavelengthSource;
end

function X = fillNonfiniteLocal(X)
X(~isfinite(X)) = NaN;
for b = 1:size(X,1)
    v = X(b,:,:);
    replacement = median(v(:),'omitnan');
    if isnan(replacement), replacement = 0; end
    v(isnan(v)) = replacement;
    X(b,:,:) = v;
end
end
