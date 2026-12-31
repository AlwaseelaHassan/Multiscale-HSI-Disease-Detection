function net = getFusionModelNetwork(model,name)
%GETFUSIONMODELNETWORK Retrieve network by flattenFusionModelNetworks path.
parts = split(string(name),'.');
if numel(parts)==1
    net = model.classifier;
    return;
end
switch parts(1)
    case "encoder"
        enc = model.encoder;
    case "sharedEncoder"
        enc = model.sharedEncoder;
    case "encoders"
        enc = model.encoders{str2double(parts(2))};
    case "privateEncoders"
        enc = model.privateEncoders{str2double(parts(2))};
    otherwise
        error('Unknown network path %s.',name);
end
net = enc.(char(parts(end)));
end
