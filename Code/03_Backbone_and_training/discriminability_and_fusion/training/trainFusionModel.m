function bestModel = trainFusionModel(model,D,cfg,runIndex,configCode)
%TRAINFUSIONMODEL Train one model/configuration using validation F1.
[~,networkNames] = flattenFusionModelNetworks(model);
avgGrad = cell(numel(networkNames),1);
avgSqGrad = cell(numel(networkNames),1);
iteration = 0;
bestScore = -Inf;
bestModel = model;
noImprove = 0;
N = numel(D.train.Y);

for epoch = 1:cfg.training.maxEpochs
    order = randperm(N);
    lossSum = 0; nBatches = 0;
    for first = 1:cfg.training.miniBatchSize:N
        idx = order(first:min(first+cfg.training.miniBatchSize-1,N));
        [Xcell,T] = makeFusionTrainingBatch(D,idx,model.activeScaleIdx);
        iteration = iteration + 1;
        nBatches = nBatches + 1;
        [parts,gradients] = dlfeval(@modelGradients,model,Xcell,T,D.classWeights,cfg);
        lossValue = double(gather(extractdata(parts.total)));
        if ~isfinite(lossValue)
            error('%s %s run %d epoch %d produced non-finite loss.', ...
                model.type,configCode,runIndex,epoch);
        end
        gradients = clipGradientTables(gradients,cfg.training.gradientClipNorm);
        lr = epochLearningRate(epoch,cfg);
        [model,avgGrad,avgSqGrad] = updateFusionModelAdam( ...
            model,gradients,avgGrad,avgSqGrad,iteration,lr,cfg);
        lossSum = lossSum + lossValue;
    end

    val = evaluateFusionModel(model,D.validation.X,D.validation.Y,D.classNames,cfg);
    valF1 = val.F1;
    if epoch==1 || mod(epoch,cfg.training.verboseEvery)==0
        fprintf('    epoch %03d | loss %.4f | val F1 %.2f%%\n', ...
            epoch,lossSum/nBatches,valF1);
    end
    if valF1 > bestScore + 1e-6
        bestScore = valF1;
        bestModel = model;
        noImprove = 0;
    else
        noImprove = noImprove + 1;
    end
    if noImprove >= cfg.training.earlyStoppingPatience
        fprintf('    early stop epoch %d | best val F1 %.2f%%\n',epoch,bestScore);
        break;
    end
end
end

function lr = epochLearningRate(epoch,cfg)
drops = floor((epoch-1)/cfg.training.learnRateDropPeriod);
lr = cfg.training.initialLearnRate*cfg.training.learnRateDropFactor^drops;
end
