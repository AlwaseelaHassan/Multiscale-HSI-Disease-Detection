function safeSaveStruct(fileName,S)
%SAFESAVESTRUCT Save to local temp file first, then move atomically.
[parent,~,~] = fileparts(fileName);
if ~isfolder(parent), mkdir(parent); end
tmp = [tempname '.mat'];
save(tmp,'-struct','S','-v7.3');
[ok,msg] = movefile(tmp,fileName,'f');
if ~ok
    if isfile(tmp), delete(tmp); end
    error('Could not move MAT file to %s: %s',fileName,msg);
end
end
