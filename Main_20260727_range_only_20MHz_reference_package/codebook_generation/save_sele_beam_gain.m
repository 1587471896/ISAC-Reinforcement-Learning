clc; clear; close all;
% ============================================================================
% 码本筛选(准则B): 保留"所有-3dB显著峰都落在探测范围内"的波束
% 探测范围: 方位φ[30,150], 俯仰θ[90,130]
% 显著峰: 波束增益矩阵中, 峰值-3dB以上的局部极大点
% 输出: 保留波束索引keep_idx; 画筛选前后最大增益对比图
% ============================================================================

%% ===== 参数 =====
phi_lo=30; phi_hi=150; th_lo=90; th_hi=130;   % 探测角度范围
drop=1;                                        % 显著峰门限(峰值-3dB)

S=load('beam_codebook_512.mat');
BG=double(S.beam_gain_dB); phi_ax=S.phi_deg; theta_ax=S.theta_deg;
N_Beams=size(BG,3);
BG_lin=10.^(BG/10);
peak_each=squeeze(max(max(BG_lin,[],1),[],2));

%% ===== 筛选: 准则B =====
keep=[];
combo=zeros(1,4);
names={'(mh0,mv0)和','(mh0,mv1)俯仰差','(mh1,mv0)方位差','(mh1,mv1)双差'};
for k=1:N_Beams
    Gk=BG_lin(:,:,k);
    thr=peak_each(k)*10^(-drop/10);
    % 找显著峰: 局部极大(3x3邻域, φ维环绕) 且 >=thr
    Gpad=[Gk(end,:);Gk;Gk(1,:)];                 % φ维上下环绕padding
    locmax=true(size(Gk));
    for dphi=-1:1
        for dth=-1:1
            if dphi==0 && dth==0, continue; end
            shifted=circshift(Gk,[dphi,dth]);
            locmax=locmax & (Gk>=shifted);
        end
    end
    peakmask = locmax & (Gk>=thr);
    [pp,tt]=find(peakmask);                       % pp=φ索引(1起), tt=θ索引
    pp=pp-1; tt=tt-1;                             % 转角度
    if isempty(pp), continue; end
    % 所有显著峰都在范围内?
    inrange=(pp>=phi_lo)&(pp<=phi_hi)&(tt>=th_lo)&(tt<=th_hi);
    if all(inrange)
        keep(end+1)=k; %#ok<SAGROW>
        combo(mod(k-1,4)+1)=combo(mod(k-1,4)+1)+1;
    end
end
fprintf('保留波束数: %d / %d\n',numel(keep),N_Beams);
for c=1:4, fprintf('  数字组合%d %s: 保留%d个\n',c-1,names{c},combo(c)); end

% 保存干净码本(索引 + 增益矩阵)
beam_gain_keep = BG(:,:,keep);
save('beam_codebook_filtered.mat','beam_gain_keep','keep','phi_ax','theta_ax','-v7.3');

%% ===== 画筛选前后最大增益对比 =====
maxgain_all = 10*log10(max(BG_lin,[],3));
maxgain_keep= 10*log10(max(BG_lin(:,:,keep),[],3));

figure('Color','w','Position',[40 40 1500 600]);
pwin=(phi_lo-5):(phi_hi+5); twin=(th_lo-5):(th_hi+5);
dat={maxgain_all, maxgain_keep};
ttl={sprintf('全%d波束 最大增益',N_Beams), sprintf('筛选后%d波束 最大增益',numel(keep))};
for s=1:2
    subplot(1,2,s);
    sub=dat{s}(mod(pwin,360)+1, twin+1)';
    imagesc(pwin,twin,sub); axis xy; colormap(jet); caxis([20 62]); colorbar;
    hold on;
    xline(phi_lo,'w--','LineWidth',1); xline(phi_hi,'w--','LineWidth',1);
    yline(th_lo,'w--','LineWidth',1);  yline(th_hi,'w--','LineWidth',1);
    xlabel('方位 φ (deg)'); ylabel('俯仰 θ (deg)');
    title([ttl{s} ' (白框=探测范围)']);
end

%% ===== 范围内覆盖率 =====
pg=phi_lo:phi_hi; tg=th_lo:th_hi;
cov=false(numel(tg),numel(pg));
for k=keep
    Gk=BG_lin(:,:,k);
    sub=Gk(mod(pg,360)+1, tg+1)';
    cov=cov | (sub>=peak_each(k)*10^(-drop/10));
end
fprintf('保留波束探测范围内3dB覆盖率: %.1f%%\n',100*mean(cov(:)));