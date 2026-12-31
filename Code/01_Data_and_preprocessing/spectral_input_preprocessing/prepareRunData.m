function D = prepareRunData(data,split,cfg)
%PREPARERUNDATA Standardize each scale using training data only.

D.scales = data.scales;
D.wavelengths = data.wavelengths;
D.classNames = data.classNames;
D.numClasses = data.numClasses;
D.split = split;
D.train.Y = data.labels(split.trainIdx);
D.validation.Y = data.labels(split.validationIdx);
D.test.Y = data.labels(split.testIdx);
D.train.sampleID = data.sampleID(split.trainIdx);
D.validation.sampleID = data.sampleID(split.validationIdx);
D.test.sampleID = data.sampleID(split.testIdx);
D.normalization = cell(1,3);

for s = 1:3
    Xtr = data.X{s}(:,:,split.trainIdx);
    Xv = data.X{s}(:,:,split.validationIdx);
    Xte = data.X{s}(:,:,split.testIdx);

    raw = reshape(double(Xtr),size(Xtr,1),[]);
    mu = mean(raw,2,'omitnan');
    sigma = std(raw,0,2,'omitnan');
    sigma(~isfinite(sigma) | sigma < 1e-8) = 1;

    D.train.X{s} = single((double(Xtr)-reshape(mu,[],1,1))./reshape(sigma,[],1,1));
    D.validation.X{s} = single((double(Xv)-reshape(mu,[],1,1))./reshape(sigma,[],1,1));
    D.test.X{s} = single((double(Xte)-reshape(mu,[],1,1))./reshape(sigma,[],1,1));
    D.normalization{s} = struct('mean',mu,'std',sigma);
end

D.classWeights = calculateClassWeights(D.train.Y,D.classNames,cfg.training.useClassWeights);
end

function w = calculateClassWeights(Y,classNames,useWeights)
K = numel(classNames);
w = ones(K,1,'single');
if ~useWeights, return; end
N = numel(Y);
for k = 1:K
    nk = sum(string(Y)==classNames(k));
    if nk == 0
        error('Training split contains no observations for class %s.',classNames(k));
    end
    w(k) = single(N/(K*nk));
end
end
