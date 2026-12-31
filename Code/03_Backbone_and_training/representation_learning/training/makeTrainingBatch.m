function [Xcell,T] = makeTrainingBatch(D,idx)
%MAKETRAININGBATCH Build matched CTB dlarrays and one-hot targets.
Xcell = cell(1,3);
for s = 1:3
    Xcell{s} = dlarray(single(D.train.X{s}(:,:,idx)),'CTB');
end
K = D.numClasses;
B = numel(idx);
rawT = zeros(K,B,'single');
Y = D.train.Y(idx);
for k = 1:K
    rawT(k,:) = single(string(Y)==D.classNames(k));
end
T = dlarray(rawT,'CB');
end
