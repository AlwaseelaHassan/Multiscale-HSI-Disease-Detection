function net = getModelNetwork(model,name)
%GETMODELNETWORK Retrieve dlnetwork by path emitted by flattenModelNetworks.
parts = split(string(name),'.');
if numel(parts)==1
    net = model.classifier;
    return;
end
if parts(1)=="encoder"
    enc = model.encoder;
elseif parts(1)=="sharedEncoder"
    enc = model.sharedEncoder;
elseif parts(1)=="encoders"
    enc = model.encoders{str2double(parts(2))};
    parts(2) = [];
elseif parts(1)=="privateEncoders"
    enc = model.privateEncoders{str2double(parts(2))};
    parts(2) = [];
else
    error('Unknown network path %s.',name);
end
component = parts(end);
net = enc.(char(component));
end
