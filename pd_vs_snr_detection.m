close all
clc
clear
N_start = 128;
N = N_start;
F_s=100
figure; hold on;
colors = {'b', 'r', 'g','m'};
legend_entries = {};
idx = 1;

sigma = 1;
f0 = 1.8;
MC = 50000;
SNR_dB = -20:1:10;
fig_period = figure;
hold on;

while N < 2048
    n = 0:N-1;
    
    T_H0 = zeros(1, MC);

    % --- H0 ---
    for i = 1:MC
        x = sigma * randn(1,N);
        S = abs(fft(x, 5*N)).^2/N;
        T_H0(i) = max(S);
    end
    gamma = prctile(T_H0, 99.99);
    fprintf('gamma is %4.2f' ,gamma)
    % --- H1 fixed A ---
    A = 0.5; f0 = 1.8;
    detections = 0;
    for i = 1:MC
        x = A*cos(2*pi*f0/F_s*n) + sigma*randn(1,N);
        S = abs(fft(x, 5*N)).^2/N ;
        T = max(S); 
        if T > gamma, detections = detections + 1; end
    end
    Pd=detections/MC
    f_grid = (0:5*N-1) * F_s / (5*N);  
    S_avg = zeros(1, 5*N);
    for i = 1:MC
        x = A*cos(2*pi*f0/F_s*n) + sigma*randn(1,N);
        S_avg = S_avg + abs(fft(x, 5*N)).^2/N;
    end
    S_avg = S_avg / MC;
    figure(fig_period)
    nexttile
    plot(f_grid, S_avg, colors{idx})
    xlabel('Frequency'); ylabel('Power')
    title(sprintf('N=%d', N))
    grid on
    

    figure(1)                        
    % --- SNR sweep ---
    Pd_vals = zeros(size(SNR_dB));
    for s = 1:length(SNR_dB)  
        SNR = 10^(SNR_dB(s)/10);
        A = sqrt(2*SNR * sigma^2);
        detections = 0;
        for i = 1:MC
            x = A*cos(2*pi*f0/F_s*n) + sigma*randn(1,N);
            S = abs(fft(x, 5*N)).^2/N ;
            if max(S) > gamma 
                detections = detections + 1; 
            end
        end
        Pd_vals(s) = detections / MC;
    end

    plot(SNR_dB, Pd_vals, '-o', 'Color', colors{idx}, 'LineWidth', 1.5)
    legend_entries{idx} = sprintf('N = %d', N);
    idx = idx + 1;
    N = N * 2;
end

xlabel('SNR (dB)')
ylabel('P_D')
title(sprintf('P_D vs SNR  (P_{FA} = 10^{-4})'))
legend(legend_entries, 'Location', 'southeast')
grid on; ylim([0 1])