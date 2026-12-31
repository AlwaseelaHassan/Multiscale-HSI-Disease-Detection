function model = setFusionModelNetwork(model,name,net)
%SETFUSIONMODELNETWORK Set network by flattenFusionModelNetworks path.
parts = split(string(name),'.');
if numel(parts)==1
    model.classifier = net;
    return;
end
switch parts(1)
    case "encoder"
        enc = model.encoder;
        enc.(char(parts(end))) = net;
        model.encoder = enc;
    case "sharedEncoder"
        enc = model.sharedEncoder;
        enc.(char(parts(end))) = net;
        model.sharedEncoder = enc;
    case "encoders"
        j = str2double(parts(2));
        enc = model.encoders{j};
        enc.(char(parts(end))) = net;
        model.encoders{j} = enc;
    case "privateEncoders"
        j = str2double(parts(2));
        enc = model.privateEncoders{j};
        enc.(char(parts(end))) = net;
        model.privateEncoders{j} = enc;
    otherwise
        error('Unknown network path %s.',name);
end
end
