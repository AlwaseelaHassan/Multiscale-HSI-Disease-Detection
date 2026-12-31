function plot_cross_scale_transfer(mode)
% Plot the four cross-scale transfer panels.
root=fileparts(mfilename('fullpath')); src=fullfile(root,'results',"PlotData_"+mode); out=fullfile(root,'results',"rendered_"+mode);
if ~isfolder(out),mkdir(out);end
A=readtable(fullfile(src,'Figure2a_transfer_arrows.csv'),'TextType','string');
B=readtable(fullfile(src,'Figure2b_pairwise_effects_matched.csv'),'TextType','string','VariableNamingRule','preserve');
scales=["Leaf","GC","UAS"]; R=zeros(3); F=zeros(3);
for i=1:3,for j=1:3
 q=A.TrainScale==scales(i)&A.TestScale==scales(j); R(i,j)=A.RetentionRatioOfMeansPercent(q); F(i,j)=A.CrossScaleF1Mean(q);
end,end
fig=figure('Color','w','Position',[80 80 1250 850]); tiledlayout(fig,2,2,'TileSpacing','compact');
ax=nexttile; imagesc(ax,R,[0 max(100,max(R,[],'all','omitnan'))]); colorbar(ax); xticks(ax,1:3);yticks(ax,1:3);xticklabels(ax,scales);yticklabels(ax,scales); xlabel(ax,'Target');ylabel(ax,'Source'); title(ax,'(a)  Transfer retention (%)');
for i=1:3,for j=1:3,text(ax,j,i,sprintf('%.1f%%\nF1 %.1f',R(i,j),F(i,j)),'HorizontalAlignment','center','FontSize',10);end,end
ax=nexttile;hold(ax,'on');
[G,K]=findgroups(B(:,{'TrainScale','TestScale'})); x=splitapply(@mean,B.('Target adaptation'),G); y=splitapply(@mean,B.('Additional SSSR'),G);scatter(ax,x,y,45,'filled');
for i=1:height(K),text(ax,x(i),y(i)," "+K.TrainScale(i)+" to "+K.TestScale(i),'FontSize',8);end
xline(ax,0,':');yline(ax,0,':');xlabel(ax,'Target adaptation (pp)');ylabel(ax,'Additional SSSR (pp)');title(ax,'(b)  Pairwise adaptation');
ax=nexttile; wideBars(ax,fullfile(src,'Figure2c_LOSO_F1.csv'),scales,'F1 (%)');title(ax,'(c)  LOSO generalization');
ax=nexttile; wideBars(ax,fullfile(src,'Figure2d_LOSO_effects.csv'),scales,'Change in F1 (pp)');yline(ax,0,':');title(ax,'(d)  LOSO effects');
fig.Name = 'Figure 2 - Cross-scale transfer'; drawnow;
end
function wideBars(ax,file,scales,ylabelText)
T=readtable(file,'VariableNamingRule','preserve'); names=string(T.Properties.VariableNames(2:end));
names=names(:); parts=split(names," | "); models=unique(parts(:,2),'stable'); M=nan(3,numel(models));
for i=1:3,for j=1:numel(models), q=find(names==scales(i)+" | "+models(j),1); M(i,j)=mean(T{:,q+1});end,end
bar(ax,M);xticklabels(ax,scales);ylabel(ax,ylabelText);legend(ax,models,'Location','best','FontSize',8,'Interpreter','none');
end
