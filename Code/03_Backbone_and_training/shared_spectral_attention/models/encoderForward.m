function [embedding,attention] = encoderForward(encoder,X,mode)
%ENCODERFORWARD Forward pass returning sample embedding and wavelength attention.
%
% X format: C x T x B where C=wavelength bands, T=acquisition dates,
% B=biological samples. Internally, each date is reshaped to a one-channel
% wavelength sequence; the same encoder is applied to all dates.
%
% IMPORTANT MATLAB compatibility note:
% Formatted dlarray objects cannot in general be permuted between dimensions
% carrying different labels. Therefore this function records the labelled
% dimension positions, removes the labels with stripdims (which remains on
% the automatic-differentiation tape), and only then performs numeric
% permutation. This avoids the error:
%   "Permutation must be between dimensions that have the same label."

if nargin < 3, mode = "forward"; end
mode = string(mode);

%% Canonicalize input as C x T x B without permuting a formatted dlarray
c = finddim(X,'C');
t = finddim(X,'T');
b = finddim(X,'B');
if isempty(c) || isempty(t) || isempty(b)
    error('encoderForward expects dlarray format CTB.');
end

Xraw = stripdims(X);
orderX = [c t b];
if numel(unique(orderX)) ~= 3
    error('encoderForward received ambiguous C/T/B dimensions.');
end
Xraw = permute(Xraw,orderX);

numBands = size(Xraw,1);
numDates = size(Xraw,2);
batchSize = size(Xraw,3);

if numBands < 2 || numDates < 1 || batchSize < 1
    error('Invalid encoder input size: %d bands x %d dates x %d samples.', ...
        numBands,numDates,batchSize);
end

%% Treat each acquisition date as an independent wavelength sequence
% BANDS x (DATES*BATCH), then 1 x BANDS x (DATES*BATCH).
dateMatrix = reshape(Xraw,numBands,numDates*batchSize);
dateSequence = dlarray( ...
    reshape(dateMatrix,[1 numBands numDates*batchSize]),'CTB');

if mode == "forward"
    H = forward(encoder.featureNet,dateSequence);
    score = forward(encoder.attentionNet,H);
else
    H = predict(encoder.featureNet,dateSequence);
    score = predict(encoder.attentionNet,H);
end

%% Canonicalize recurrent features as feature x wavelength x observation
hc = finddim(H,'C');
ht = finddim(H,'T');
hb = finddim(H,'B');
if isempty(hc) || isempty(ht) || isempty(hb)
    error('Feature network output must contain C, T and B dimensions.');
end
Hraw = stripdims(H);
Hraw = permute(Hraw,[hc ht hb]);
Hraw = reshape(Hraw,encoder.featureDim,numBands,numDates*batchSize);

%% Canonicalize attention scores as 1 x wavelength x observation
sc = finddim(score,'C');
st = finddim(score,'T');
sb = finddim(score,'B');
if isempty(sc) || isempty(st) || isempty(sb)
    error('Attention network output must contain C, T and B dimensions.');
end
Sraw = stripdims(score);
Sraw = permute(Sraw,[sc st sb]);
Sraw = reshape(Sraw,1,numBands,numDates*batchSize);

%% Numerically stable softmax across wavelength
Sraw = Sraw - max(Sraw,[],2);
E = exp(Sraw);
W = E ./ (sum(E,2)+1e-8);

%% Attention-weighted pooling over wavelength for each date
pooled = sum(Hraw.*W,2);
pooled = reshape(pooled,encoder.featureDim,numDates*batchSize);
pooled = dlarray(pooled,'CB');

if mode == "forward"
    dateEmbedding = forward(encoder.projection,pooled);
else
    dateEmbedding = predict(encoder.projection,pooled);
end

% Canonicalize projection output as embedding x date-observation without
% permuting the formatted dlarray directly.
ec = finddim(dateEmbedding,'C');
eb = finddim(dateEmbedding,'B');
if isempty(ec) || isempty(eb)
    error('Projection output must contain C and B dimensions.');
end
Eraw = stripdims(dateEmbedding);
Eraw = permute(Eraw,[ec eb]);
Eraw = reshape(Eraw,encoder.embeddingDim,numDates,batchSize);

% Equal-weight temporal aggregation across available acquisition dates.
embeddingRaw = mean(Eraw,2);
embeddingRaw = reshape(embeddingRaw,encoder.embeddingDim,batchSize);
embedding = dlarray(embeddingRaw,'CB');

% Average wavelength attention across dates; each sample column sums to 1.
W = reshape(W,numBands,numDates,batchSize);
attentionRaw = mean(W,2);
attentionRaw = reshape(attentionRaw,numBands,batchSize);
attention = dlarray(attentionRaw,'CB');
end
