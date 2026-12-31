function split = createMatchedSplit(labels,cfg,runIndex)
% Stratified split of physical plot groups, not individual spectra.
labels = categorical(labels(:));
assert(numel(labels)==339,'Expected 113 plots with three measurements each.');
plotID = repelem((1:113)',3);
plotLabels = labels(1:3:end);
assert(all(labels==plotLabels(plotID)),'Inconsistent class labels within a plot.');
rng(cfg.baseSeed + runIndex,'twister');
f = [cfg.split.trainFraction cfg.split.validationFraction cfg.split.testFraction];
assert(all(f>0) && abs(sum(f)-1)<1e-8,'Invalid split fractions.');
p1 = cvpartition(plotLabels,'Holdout',1-f(1));
trainPlots = find(training(p1));
remaining = find(test(p1));
p2 = cvpartition(plotLabels(remaining),'Holdout',f(3)/(f(2)+f(3)));
validationPlots = remaining(training(p2));
testPlots = remaining(test(p2));
assert(isempty(intersect(trainPlots,testPlots)) && ...
       isempty(intersect(trainPlots,validationPlots)) && ...
       isempty(intersect(validationPlots,testPlots)),'Physical plot leakage detected.');
split.trainIdx = find(ismember(plotID,trainPlots));
split.validationIdx = find(ismember(plotID,validationPlots));
split.testIdx = find(ismember(plotID,testPlots));
assert(numel([split.trainIdx;split.validationIdx;split.testIdx])==339,'Incomplete partition.');
for part = {split.trainIdx,split.validationIdx,split.testIdx}
    assert(numel(unique(labels(part{1})))==2,'Partition lacks a class.');
end
end
