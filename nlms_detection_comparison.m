close all; clc; clear;

%% Parameters
F_s      = 100;
sigma    = 1;        % noise std at chest sensor
sigma_ref = 0.5;     % noise std at abdomen sensor (independent)
f0       = 1.8;      % heartbeat frequency (Hz)
f_resp   = 1.2;      % respiration frequency (Hz)
A_resp   = 0.3;      % respiration amplitude (strong interferer)
N        = 128;
MC       = 500;
SNR_dB   = -20:1:10;
M        = 8;
mu       = 0.005;

%% Filters — bandpass for heartbeat isolation
[z_band, p_band, k_band] = butter(4, [1 4]/(F_s/2), 'bandpass');
sos_band = zp2sos(z_band, p_band, k_band);

while N<1024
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

    for s = 1:length(SNR_dB)
        SNR = 10^(SNR_dB(s)/10);
        A    = sqrt(2 * SNR * sigma^2);   % heartbeat amplitude
        det_raw  = 0;
        det_filt = 0;

        for i = 1:MC

            % Chest sensor — heartbeat + respiration + noise
            x_chest = A      * cos(2*pi*f0/F_s    * n) + ...
                      A_resp * cos(2*pi*f_resp/F_s * n) + ...
                      sigma  * randn(1, N);

            % Abdomen sensor — respiration + independent noise
            x_ref   = A_resp * cos(2*pi*f_resp/F_s * n) + ...
                      sigma_ref * randn(1, N);

            % Raw detection — full spectrum
            S_raw = abs(fft(x_chest, 5*N)).^2 / N;
            if max(S_raw) > gamma_raw
                det_raw = det_raw + 1;
            end

            % NLMS adaptive filter
            w = zeros(M, 1);
            e = zeros(1, N);
            for k = M:N
                x_vec = x_ref(k:-1:k-M+1)';
                y     = w' * x_vec;
                e(k)  = x_chest(k) - y;
                w     = w + (mu / (x_vec'*x_vec + 1e-6)) * e(k) * x_vec;
            end

            % Filtered detection — bandpass then full spectrum
            x_filt = e;
            S_filt = abs(fft(x_filt, 5*N)).^2 / N;
            if max(S_filt) > gamma_filt
                det_filt = det_filt + 1;
            end

        end  % MC loop

        Pd_raw(s)  = det_raw  / MC;
        Pd_filt(s) = det_filt / MC;


    end  % SNR loop
        fprintf('gamma_raw  = %.4f\n', gamma_raw);
        fprintf('gamma_filt = %.4f\n', gamma_filt);
    %% Plot
    figure;
    plot(SNR_dB, Pd_raw,  '-o', 'LineWidth', 1.5); hold on;
    plot(SNR_dB, Pd_filt, '-s', 'LineWidth', 1.5);
    xlabel('SNR (dB)');
    ylabel('P_D');
    title(sprintf('Detection Performance: N=%d Raw vs Adaptive Filtering (Two-Sensor)', N));
    legend('Raw (chest only)', 'Filtered (NLMS + bandpass)', 'Location', 'southeast');
    grid on;
    ylim([0 1]);
    Pd_target = 0.955;

    % Interpolate SNR for this Pd
    [ Pd_raw_u, idx1 ] = unique(Pd_raw);
    SNR_raw_u = SNR_dB(idx1);

    [ Pd_filt_u, idx2 ] = unique(Pd_filt);
    SNR_filt_u = SNR_dB(idx2);

    snr_raw = interp1(Pd_raw_u,  SNR_raw_u,  Pd_target);
    snr_filt = interp1(Pd_filt_u, SNR_filt_u, Pd_target);

    % Horizontal line
    yline(Pd_target, '--k', 'LineWidth', 1.2);

    % Vertical lines for showing required SNR
    xline(snr_raw,  '--b');
    xline(snr_filt, '--r');

    % Marking points
    plot(snr_raw,  Pd_target, 'bo', 'MarkerFaceColor','b');
    plot(snr_filt, Pd_target, 'ro', 'MarkerFaceColor','r');

    % Optional text showing gain
    snr_gain = snr_raw - snr_filt;
    text(snr_filt, Pd_target-0.1, sprintf('Gain \\approx %.2f dB', snr_gain));
    N=N*2
end