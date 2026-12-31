function R = extractSingleScaleRepresentation(model,Xall,scaleIdx,cfg)
%EXTRACTSINGLESCALEREPRESENTATION Extract frozen representation for one scale.
%
% The deep model is NOT retrained. For SR/SSR/SSSR this function is used on
% the already-trained three-scale model. It returns only the representation
% carried by the requested individual scale.

scaleIdx = double(scaleIdx);
if scaleIdx < 1 || scaleIdx > numel(Xall)
    error('Invalid scale index %d.',scaleIdx);
end
if ~ismember(scaleIdx,model.activeScaleIdx)
    error('Requested scale %d is not active in this model.',scaleIdx);
end

X = Xall{scaleIdx};
N = size(X,3);
R = struct;

for first = 1:cfg.training.miniBatchSize:N
    idx = first:min(first+cfg.training.miniBatchSize-1,N);
    xb = dlarray(single(X(:,:,idx)),'CTB');

    switch model.type
        case "BASE"
            [z,~] = encoderForward(model.encoder,xb,"predict");
            batch.full = z;

        case "SR"
            [z,~] = encoderForward(model.encoder,xb,"predict");
            batch.shared = z;

        case "SSR"
            j = find(model.activeScaleIdx==scaleIdx,1);
            [z,~] = encoderForward(model.encoders{j},xb,"predict");
            batch.scaleSpecialized = z;

        case "SSSR"
            j = find(model.activeScaleIdx==scaleIdx,1);
            [zs,~] = encoderForward(model.sharedEncoder,xb,"predict");
            [zp,~] = encoderForward(model.privateEncoders{j},xb,"predict");
            batch.shared = zs;
            batch.private = zp;
            batch.full = cat(1,zs,zp);

        otherwise
            error('Unknown model type %s.',model.type);
    end

    names = string(fieldnames(batch));
    for q = 1:numel(names)
        name = char(names(q));
        raw = gather(extractdata(stripdims(batch.(name))))';
        if first == 1
            R.(name) = zeros(N,size(raw,2),'single');
        end
        R.(name)(idx,:) = single(raw);
    end
    clear batch
end
end
