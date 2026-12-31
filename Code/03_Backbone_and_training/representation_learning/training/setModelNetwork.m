function model = setModelNetwork(model,name,net)
%SETMODELNETWORK Set dlnetwork by path emitted by flattenModelNetworks.
parts = split(string(name),'.');
if numel(parts)==1
    model.classifier = net;
    return;
end
if parts(1)=="encoder"
    enc = model.encoder;
    enc.(char(parts(end))) = net;
    model.encoder = enc;
elseif parts(1)=="sharedEncoder"
    enc = model.sharedEncoder;
    enc.(char(parts(end))) = net;
    model.sharedEncoder = enc;
elseif parts(1)=="encoders"
    idx = str2double(parts(2));
    enc = model.encoders{idx};
    enc.(char(parts(end))) = net;
    model.encoders{idx} = enc;
elseif parts(1)=="privateEncoders"
    idx = str2double(parts(2));
    enc = model.privateEncoders{idx};
    enc.(char(parts(end))) = net;
    model.privateEncoders{idx} = enc;
else
    error('Unknown network path %s.',name);
end
end
