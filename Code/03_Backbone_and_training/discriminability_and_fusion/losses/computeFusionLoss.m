function parts = computeFusionLoss(model,Xcell,T,classWeights,cfg)
%COMPUTEFUSIONLOSS Loss used to train one configuration.
out = fusionForward(model,Xcell,"forward");
classLoss = classificationLoss(out.logits,T,classWeights);
alignment = dlarray(single(0));
difference = dlarray(single(0));

switch model.type
    case "BASE"
        total = classLoss;

    case "SR"
        alignment = computeAlignmentLoss(out.components.sharedByScale,cfg.alignment.method);
        total = classLoss + cfg.loss.lambdaAlignment*alignment;

    case "SSR"
        total = classLoss;

    case "SSSR"
        alignment = computeAlignmentLoss(out.components.sharedByScale,cfg.alignment.method);
        for j = 1:model.numActiveScales
            difference = difference + differenceLoss( ...
                out.components.sharedByScale{j},out.components.privateByScale{j});
        end
        difference = difference/model.numActiveScales;
        total = classLoss + cfg.loss.lambdaAlignment*alignment + ...
            cfg.loss.lambdaDifference*difference;

    otherwise
        error('Unknown model type %s.',model.type);
end

parts.total = total;
parts.classification = classLoss;
parts.alignment = alignment;
parts.difference = difference;
end
