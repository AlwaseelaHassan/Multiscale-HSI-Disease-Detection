function [bestModel,history] = trainMultiscaleModel(model,D,cfg,runIndex)
%TRAINMULTISCALEMODEL Custom matched multiscale training loop.

[~,networkNames] = flattenModelNetworks(model);
avgGrad = cell(numel(networkNames),1);
avgSqGrad = cell(numel(networkNames),1);
iteration = 0;
bestScore = -Inf;
bestModel = model;
epochsWithoutImprovement = 0;

history = table('Size',[0 7], ...
    'VariableTypes',repmat("double",1,7), ...
    'VariableNames',{'Epoch','Iteration','TrainTotalLoss','TrainClassLoss', ...
    'TrainAlignmentLoss','TrainDifferenceLoss','ValidationMacroF1'});

N = numel(D.train.Y);
for epoch = 1:cfg.training.maxEpochs
    order = randperm(N);
    sumTotal = 0; sumClass = 0; sumAlign = 0; sumDiff = 0; nb = 0;

    for first = 1:cfg.training.miniBatchSize:N
        idx = order(first:min(first+cfg.training.miniBatchSize-1,N));
        [Xcell,T] = makeTrainingBatch(D,idx);
        iteration = iteration + 1;
        nb = nb + 1;

        [parts,gradients] = dlfeval(@modelGradients,model,Xcell,T,D.classWeights,cfg);
        totalValue = double(gather(extractdata(parts.total)));
        if ~isfinite(totalValue)
            error('%s run %d epoch %d produced non-finite loss.',model.type,runIndex,epoch);
        end

        gradients = clipGradientTables(gradients,cfg.training.gradientClipNorm);
        lr = epochLearningRate(epoch,cfg);
        [model,avgGrad,avgSqGrad] = updateModelAdam( ...
            model,gradients,avgGrad,avgSqGrad,iteration,lr,cfg);

        sumTotal = sumTotal + totalValue;
        sumClass = sumClass + double(gather(extractdata(parts.classification)));
        sumAlign = sumAlign + double(gather(extractdata(parts.alignment)));
        sumDiff = sumDiff + double(gather(extractdata(parts.difference)));
    end

    valScore = evaluateValidationMacroF1(model,D,cfg);
    history = [history; {epoch,iteration,sumTotal/nb,sumClass/nb, ...
        sumAlign/nb,sumDiff/nb,valScore}]; %#ok<AGROW>

    if epoch==1 || mod(epoch,cfg.training.verboseEvery)==0
        fprintf(['  Epoch %03d | total %.4f | cls %.4f | align %.4f | ' ...
            'diff %.4f | val MacroF1 %.2f%%\n'],epoch,sumTotal/nb,sumClass/nb, ...
            sumAlign/nb,sumDiff/nb,100*valScore);
    end

    if valScore > bestScore + 1e-6
        bestScore = valScore;
        bestModel = model;
        epochsWithoutImprovement = 0;
    else
        epochsWithoutImprovement = epochsWithoutImprovement + 1;
    end

    if epochsWithoutImprovement >= cfg.training.earlyStoppingPatience
        fprintf('  Early stopping at epoch %d; best validation MacroF1 %.2f%%.\n', ...
            epoch,100*bestScore);
        break;
    end
end
end

function lr = epochLearningRate(epoch,cfg)
drops = floor((epoch-1)/cfg.training.learnRateDropPeriod);
lr = cfg.training.initialLearnRate * cfg.training.learnRateDropFactor^drops;
end
