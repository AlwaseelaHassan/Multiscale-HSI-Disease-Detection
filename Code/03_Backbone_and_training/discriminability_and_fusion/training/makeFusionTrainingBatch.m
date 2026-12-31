function [Xcell,T] = makeFusionTrainingBatch(D,idx,activeScaleIdx)
%MAKEFUSIONTRAININGBATCH Active-scale CTB inputs plus one-hot targets.
activeScaleIdx = activeScaleIdx(:)';
Xcell = cell(1,numel(activeScaleIdx));
for j = 1:numel(activeScaleIdx)
    s = activeScaleIdx(j);
    Xcell{j} = dlarray(single(D.train.X{s}(:,:,idx)),'CTB');
end
target = onehotencode(D.train.Y(idx),2,ClassNames=D.classNames);
T = dlarray(single(target'),'CB');
end
