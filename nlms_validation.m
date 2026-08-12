close all; clc; clear;

%% Parameters
F_s      = 100;
sigma    = 1;        % noise std at chest sensor
sigma_ref = 0.5;     % noise std at abdomen sensor (independent)
f0       = 1.8;      % heartbeat frequency (Hz)
f_resp   = 0.3;      % respiration frequency (Hz)
A_resp   = 0.3;        % respiration amplitude (strong interferer)
N        = 512;
MC       = 50000;
SNR_dB   = -20:1:10;
M        = 8;
mu       = 0.005;

%% Filters — bandpass for heartbeat isolation
[z_band, p_band, k_band] = butter(4, [1 4]/(F_s/2), 'bandpass');
sos_band = zp2sos(z_band, p_band, k_band);

while N<515
    n=0:N-1;
    %% H0 Thresholds
    % H0: no person → both sensors see only independent noise
    T_H0_raw  = zeros(1, MC);
    T_H0_filt = zeros(1, MC);

    for i = 1:MC
        % Chest sensor — noise only
        x_chest = sigma * randn(1, N);

        % Abdomen sensor — independent noise only
        x_ref   = sigma_ref * randn(1, N);

        % Raw threshold — full spectrum max
        S_raw        = abs(fft(x_chest, 5*N)).^2 / N;
        T_H0_raw(i)  = max(S_raw);

        % Filtered threshold — NLMS + bandpass on pure noise
        w = zeros(M, 1);
        e = zeros(1, N);
        for k = M:N
            x_vec = x_ref(k:-1:k-M+1)';
            y     = w' * x_vec;
            e(k)  = x_chest(k) - y;
            w     = w + (mu / (x_vec'*x_vec + 1e-6)) * e(k) * x_vec;
        end
        x_filt        = sosfilt(sos_band, e);
        S_filt        = abs(fft(x_filt, 5*N)).^2 / N;
        T_H0_filt(i)  = max(S_filt);
    end

    gamma_raw  = prctile(T_H0_raw,  99.99);   % Pfa = 1e-4
    gamma_filt = prctile(T_H0_filt, 99.99);   % Pfa = 1e-4

    %% Pd Computation
    Pd_raw  = zeros(size(SNR_dB));
    Pd_filt = zeros(size(SNR_dB));
    % Pick one SNR, one trial
    SNR_chk = 10^(-12/10);   % e.g. 0 dB
    A_chk   = sqrt(2 * SNR_chk * sigma^2);
    n_chk   = 0:N-1;

    x_heart     = A_chk * cos(2*pi*f0/F_s * n_chk);
    x_chest_chk = x_heart + A_resp*cos(2*pi*f_resp/F_s*n_chk)+sigma_ref*randn(1,N);
    x_ref_chk   = A_resp*cos(2*pi*f_resp/F_s*n_chk)+sigma_ref*randn(1,N);

    % Run NLMS
    w_chk = zeros(M,1); e_chk = zeros(1,N);
    for k = M:N
        x_vec     = x_ref_chk(k:-1:k-M+1)';
        y_k       = w_chk' * x_vec;
        e_chk(k)  = x_chest_chk(k) - y_k;
        w_chk     = w_chk + (mu/(x_vec'*x_vec+1e-6))*e_chk(k)*x_vec;
    end
    y_est = zeros(1,N);
    for k = M:N
        x_vec = x_ref_chk(k:-1:k-M+1)';
        y_est(k) = w_chk' * x_vec;
    end

    resp_true = A_resp*cos(2*pi*f_resp/F_s*n_chk);

    fprintf('Var true resp: %.4f\n', var(resp_true));
    fprintf('Var estimated resp: %.4f\n', var(y_est));
    % Compare the two sequences
    figure;
    plot(n_chk, x_chest_chk, 'r',   'LineWidth', 1.2); hold on;
    plot(n_chk, e_chk,       'b--', 'LineWidth', 1.2);
    plot(n_chk, x_heart,     'g',   'LineWidth', 1.5);
    legend('x_{chest}[n] (raw)', 'e[n] (filtered)', 'x_{heart}[n]');
    xlabel('n'); grid on;
    title('Does e[n] track x\_heart[n]?');
    X_raw  = abs(fft(x_chest_chk, 5*N)).^2 / N;
    X_filt = abs(fft(e_chk, 5*N)).^2 / N;

    f = (0:5*N-1)*(F_s/(5*N));
    figure;
    plot(f, X_raw, 'r', 'LineWidth', 1.2); hold on;
    plot(f, X_filt, 'b', 'LineWidth', 1.2);

    xlim([0 5]);
    xlabel('Frequency (Hz)');
    ylabel('Periodogram Magnitude');
    legend('Raw chest signal', 'Filtered signal');
    title('Spectrum Before and After Adaptive Filtering');
    grid on;
    N=N*2
end