// g++ -O2 -Wall -Wextra -std=c++17 main.cpp -luhd -lpthread -o main

// 000000038
// 000000084
// ./main --out-dir ./batch_v2 --psu ext6v --ant lte_std_ref_start --repeats 5


// ./main --out-dir ./batch_v2 --psu ext6v --ant lte_std --repeats 5

#include <uhd/device.hpp>
#include <uhd/stream.hpp>
#include <uhd/types/time_spec.hpp>
#include <uhd/types/tune_request.hpp>
#include <uhd/usrp/multi_usrp.hpp>
#include <uhd/version.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct SuiteConfig {
    std::string serial;
    std::string out_dir = "./results_v2";
    std::string profile = "full";     // "full" или "quick"
    std::string psu_mode = "ext6v";   // "ext6v" или "usb"
    std::string ant_note = "lte_std"; // описание антенн/стенда
    int repeats = 2;                  // число полных прогонов с холодным ре-инитом

    // Кратно всем LTE-полосам: 30.72 / {32,16,8,4,2,1} = {0.96,1.92,3.84,7.68,15.36,30.72} МГц
    double master_clock_rate = 30.72e6;
    double base_sample_rate = 1.92e6; // для USB 2.0 можно задать --base-rate 960000
    size_t cw_fft_size = 8192;        // при 1.92 MSPS: RBW = 234.375 Гц (150/225/450/600 кГц — точные бины)

    float cw_tx_amp = 0.5f;           // -6 dBFS
    double default_rx_gain = 25.0;    // дБ
    double min_snr_db = 25.0;
    float clip_threshold = 0.95f;
    bool run_siso_30m = true;         // проверять ли 30.72 МГц в 1x1 SISO

    // Сетки частот (опорные внутри LTE 700-2700 МГц + расширенные 3.12 / 4.4 ГГц)
    std::vector<double> all_rf_freqs = {
        950e6, 1280e6, 1960e6, 2360e6, 2580e6, 3120e6, 4400e6
    };
    std::vector<double> matrix_rf_freqs = {1280e6, 1960e6, 2360e6, 3120e6};
    std::vector<double> key_rf_freqs = {1280e6, 2360e6};

    std::vector<double> tx_gains_full = {20.0, 30.0, 40.0, 50.0, 60.0};
    std::vector<double> tx_gains_med = {30.0, 45.0, 60.0};
    std::vector<double> rx_gains_sweep = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    std::vector<double> tx_high_gains = {50.0, 60.0, 65.0, 70.0, 75.0};
    std::vector<int> settle_delays_ms = {20, 100, 300, 800, 1500};

    std::vector<double> ofdm_mimo_rates = {1.92e6, 3.84e6, 7.68e6, 15.36e6};
    std::vector<double> ofdm_siso_rates = {15.36e6, 30.72e6};
};

struct CsvRow {
    std::string serial;
    std::string timestamp;
    int repeat_id = 0;
    std::string psu_mode;
    std::string ant_note;
    std::string test_name;
    std::string sub_mode;
    std::string stream_mode;
    std::string waveform;

    double rf_freq_hz = kNaN;
    double rx_lo_offset_hz = 0.0;
    double sample_rate_hz = kNaN;
    double bw_hz = kNaN;
    int settle_ms = 0;

    int tx_ch = -1;
    int rx_ch = -1;
    std::string tx_ant;
    std::string rx_ant;
    double tx_gain_db = kNaN;
    double rx_gain_db = kNaN;
    double tx_atten_db = kNaN;

    double rx_power_dbfs = kNaN;
    double noise_floor_dbfs = kNaN;
    double snr_db = kNaN;
    double crosstalk_dbfs = kNaN;

    double image_dbfs = kNaN;
    double irr_db = kNaN;
    double dc_dbfs = kNaN;
    double peak_spur_dbfs = kNaN;

    double evm_pct = kNaN;
    double ripple_db = kNaN;
    double aclr_db = kNaN;
    double corr_psr_db = kNaN;

    double hw_rssi_dbm = kNaN;
    float peak_amp = 0.0f;
    int lo_locked = -1;
    int rx_overflows = 0;
    int tx_underflows = 0;
    int tx_late = 0;

    int tone_detected = 0;
    std::string status = "OK";
    std::string err_msg;
};

// --- Вспомогательные функции ---

std::string sanitize_csv(std::string s) {
    for (char& c : s) {
        if (c == ',' || c == '\n' || c == '\r') c = ';';
    }
    return s;
}

std::string fmt_num(double v, int prec = 2) {
    if (std::isnan(v) || std::isinf(v)) return "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string now_iso8601() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%dT%H:%M:%S");
    return oss.str();
}

std::string now_filename_stamp() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

void write_csv_header(std::ofstream& csv) {
    csv << "serial,timestamp,repeat_id,psu_mode,ant_note,test_name,sub_mode,stream_mode,waveform,"
        << "rf_freq_hz,rx_lo_offset_hz,sample_rate_hz,bw_hz,settle_ms,"
        << "tx_ch,rx_ch,tx_ant,rx_ant,tx_gain_db,rx_gain_db,tx_atten_db,"
        << "rx_power_dbfs,noise_floor_dbfs,snr_db,crosstalk_dbfs,"
        << "image_dbfs,irr_db,dc_dbfs,peak_spur_dbfs,"
        << "evm_pct,ripple_db,aclr_db,corr_psr_db,"
        << "hw_rssi_dbm,peak_amp,lo_locked,rx_overflows,tx_underflows,tx_late,"
        << "tone_detected,status,err_msg\n";
    csv.flush();
}

void write_csv_row(std::ofstream& csv, const CsvRow& r) {
    csv << sanitize_csv(r.serial) << ","
        << r.timestamp << ","
        << r.repeat_id << ","
        << sanitize_csv(r.psu_mode) << ","
        << sanitize_csv(r.ant_note) << ","
        << sanitize_csv(r.test_name) << ","
        << sanitize_csv(r.sub_mode) << ","
        << sanitize_csv(r.stream_mode) << ","
        << sanitize_csv(r.waveform) << ","
        << fmt_num(r.rf_freq_hz, 1) << ","
        << fmt_num(r.rx_lo_offset_hz, 1) << ","
        << fmt_num(r.sample_rate_hz, 1) << ","
        << fmt_num(r.bw_hz, 1) << ","
        << r.settle_ms << ","
        << r.tx_ch << ","
        << r.rx_ch << ","
        << sanitize_csv(r.tx_ant) << ","
        << sanitize_csv(r.rx_ant) << ","
        << fmt_num(r.tx_gain_db, 2) << ","
        << fmt_num(r.rx_gain_db, 2) << ","
        << fmt_num(r.tx_atten_db, 2) << ","
        << fmt_num(r.rx_power_dbfs, 2) << ","
        << fmt_num(r.noise_floor_dbfs, 2) << ","
        << fmt_num(r.snr_db, 2) << ","
        << fmt_num(r.crosstalk_dbfs, 2) << ","
        << fmt_num(r.image_dbfs, 2) << ","
        << fmt_num(r.irr_db, 2) << ","
        << fmt_num(r.dc_dbfs, 2) << ","
        << fmt_num(r.peak_spur_dbfs, 2) << ","
        << fmt_num(r.evm_pct, 2) << ","
        << fmt_num(r.ripple_db, 2) << ","
        << fmt_num(r.aclr_db, 2) << ","
        << fmt_num(r.corr_psr_db, 2) << ","
        << fmt_num(r.hw_rssi_dbm, 2) << ","
        << fmt_num(r.peak_amp, 4) << ","
        << r.lo_locked << ","
        << r.rx_overflows << ","
        << r.tx_underflows << ","
        << r.tx_late << ","
        << r.tone_detected << ","
        << sanitize_csv(r.status) << ","
        << sanitize_csv(r.err_msg) << "\n";
    csv.flush();
}

// --- БПФ / ЦОС (CW и OFDM) ---

void fft_radix2(std::vector<std::complex<double>>& a, bool inverse = false) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * kPi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) x *= inv_n;
    }
}

int freq_to_bin(double freq_hz, double fs, int n) {
    long b = std::lround(freq_hz * static_cast<double>(n) / fs);
    b = ((b % n) + n) % n;
    return static_cast<int>(b);
}

int circ_dist(int a, int b, int n) {
    int d = std::abs(a - b);
    return std::min(d, n - d);
}

std::vector<std::complex<float>> make_cw_buffer(size_t len, double fs, double tone_hz, float amp) {
    std::vector<std::complex<float>> buf(len, {0.0f, 0.0f});
    if (amp <= 0.0f) return buf;
    for (size_t i = 0; i < len; ++i) {
        double phase = 2.0 * kPi * tone_hz * static_cast<double>(i) / fs;
        buf[i] = {amp * static_cast<float>(std::cos(phase)),
                  amp * static_cast<float>(std::sin(phase))};
    }
    return buf;
}

struct CwMetrics {
    double rx_power_dbfs = kNaN;
    double noise_floor_dbfs = kNaN;
    double snr_db = kNaN;
    double crosstalk_dbfs = kNaN;
    double image_dbfs = kNaN;
    double irr_db = kNaN;
    double dc_dbfs = kNaN;
    double peak_spur_dbfs = kNaN;
    float peak_amp = 0.0f;
    bool tone_detected = false;
    std::string status = "OK";
};

CwMetrics analyze_cw(const std::vector<std::complex<float>>& samples,
                     double fs,
                     double target_hz,
                     bool measure_target,
                     double secondary_hz,
                     bool measure_secondary,
                     double min_snr_db,
                     float clip_threshold) {
    CwMetrics m;
    const size_t n = samples.size();
    const int ni = static_cast<int>(n);
    std::vector<std::complex<double>> buf(n);

    double win_sum = 0.0;
    double rms_acc = 0.0;
    float peak = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float re = samples[i].real();
        float im = samples[i].imag();
        peak = std::max(peak, std::max(std::abs(re), std::abs(im)));
        rms_acc += static_cast<double>(re) * re + static_cast<double>(im) * im;
        double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n)));
        win_sum += w;
        buf[i] = {re * w, im * w};
    }
    m.peak_amp = peak;

    fft_radix2(buf, false);

    const double inv_s1_sq = 1.0 / (win_sum * win_sum);
    std::vector<double> pwr(n);
    for (size_t i = 0; i < n; ++i) {
        pwr[i] = std::norm(buf[i]) * inv_s1_sq;
    }

    auto bin_peak = [&](int center, int radius) {
        double mp = 1e-18;
        for (int d = -radius; d <= radius; ++d) {
            int idx = (center + d + ni) % ni;
            mp = std::max(mp, pwr[idx]);
        }
        return mp;
    };

    m.dc_dbfs = 10.0 * std::log10(bin_peak(0, 2) + 1e-18);

    const int tgt_bin = freq_to_bin(target_hz, fs, ni);
    const int img_bin = freq_to_bin(-target_hz, fs, ni);
    const int sec_bin = freq_to_bin(secondary_hz, fs, ni);

    if (measure_target) {
        m.rx_power_dbfs = 10.0 * std::log10(bin_peak(tgt_bin, 3) + 1e-18);
        if (circ_dist(tgt_bin, img_bin, ni) > 8) {
            m.image_dbfs = 10.0 * std::log10(bin_peak(img_bin, 3) + 1e-18);
            m.irr_db = m.rx_power_dbfs - m.image_dbfs;
        }
    } else {
        // Для пассивного скана (RX-only) rx_power_dbfs = полная мощность в полосе
        m.rx_power_dbfs = 10.0 * std::log10(rms_acc / static_cast<double>(n) + 1e-18);
    }

    if (measure_secondary) {
        m.crosstalk_dbfs = 10.0 * std::log10(bin_peak(sec_bin, 3) + 1e-18);
    }

    std::vector<double> noise_bins;
    noise_bins.reserve(n);
    double max_spur = 1e-18;
    for (int i = 0; i < ni; ++i) {
        if (circ_dist(i, 0, ni) <= 6) continue;
        if (measure_target && circ_dist(i, tgt_bin, ni) <= 6) continue;
        if (measure_target && circ_dist(i, img_bin, ni) <= 6) continue;
        if (measure_secondary && circ_dist(i, sec_bin, ni) <= 6) continue;
        noise_bins.push_back(pwr[i]);
        if (pwr[i] > max_spur) max_spur = pwr[i];
    }

    double med_noise = 1e-18;
    if (!noise_bins.empty()) {
        auto mid = noise_bins.begin() + noise_bins.size() / 2;
        std::nth_element(noise_bins.begin(), mid, noise_bins.end());
        med_noise = *mid;
    }

    m.noise_floor_dbfs = 10.0 * std::log10(med_noise + 1e-18);
    m.peak_spur_dbfs = 10.0 * std::log10(max_spur + 1e-18);

    if (measure_target) {
        m.snr_db = m.rx_power_dbfs - m.noise_floor_dbfs;
        m.tone_detected = (m.snr_db >= min_snr_db);
        if (m.peak_amp >= clip_threshold) {
            m.status = "CLIPPING";
        } else if (!m.tone_detected) {
            m.status = "NO_TONE";
        } else {
            m.status = "OK";
        }
    } else {
        // Для шумового скана: snr_db = превышение сильнейшей помехи над шумовой полкой
        m.snr_db = m.peak_spur_dbfs - m.noise_floor_dbfs;
        m.tone_detected = (m.snr_db >= 20.0); // 1 = обнаружена заметная внешняя помеха
        m.status = (m.peak_amp >= clip_threshold) ? "CLIPPING" : "OK";
    }
    return m;
}

// --- Детерминированный QPSK-OFDM кодек для широкополосных тестов ---

struct OfdmMetrics {
    double band_power_dbfs = kNaN;
    double oob_noise_dbfs = kNaN;
    double aclr_db = kNaN;
    double evm_pct = kNaN;
    double ripple_db = kNaN;
    double corr_psr_db = kNaN;
    float peak_amp = 0.0f;
    bool synced = false;
    std::string status = "OK";
};

class OfdmCodec {
public:
    static constexpr int kN = 256;
    static constexpr int kCp = 64;
    static constexpr int kSymLen = kN + kCp;       // 320
    static constexpr int kKMax = 64;               // 128 активных поднесущих = 50% полосы
    static constexpr int kNPilots = 2;
    static constexpr int kNData = 4;
    static constexpr int kFrameSyms = kNPilots + kNData; // 6
    static constexpr int kFrameLen = kFrameSyms * kSymLen; // 1920

    OfdmCodec() {
        for (int k = 1; k <= kKMax; ++k) active_bins_.push_back(k);
        for (int k = kN - kKMax; k < kN; ++k) active_bins_.push_back(k);
        for (int k = kKMax + 8; k <= kN - kKMax - 8; ++k) oob_bins_.push_back(k);

        x_pilot_ = make_qpsk(0x12345678u);
        for (int i = 0; i < kNData; ++i) {
            x_data_.push_back(make_qpsk(0x9E3779B9u ^ static_cast<uint32_t>(i * 0x01020304u)));
        }

        auto p_td = modulate_sym(x_pilot_);
        std::vector<std::complex<double>> frame_d;
        frame_d.reserve(kFrameLen);
        for (int i = 0; i < kNPilots; ++i) {
            frame_d.insert(frame_d.end(), p_td.begin(), p_td.end());
        }
        for (int i = 0; i < kNData; ++i) {
            auto d_td = modulate_sym(x_data_[i]);
            frame_d.insert(frame_d.end(), d_td.begin(), d_td.end());
        }

        double max_abs = 1e-12;
        for (const auto& c : frame_d) max_abs = std::max(max_abs, std::abs(c));
        const double scale = 0.55 / max_abs; // Безопасный пик 0.55 при PAPR ~8.9 дБ

        frame_tx_.resize(kFrameLen);
        for (int i = 0; i < kFrameLen; ++i) {
            frame_tx_[i] = {static_cast<float>(frame_d[i].real() * scale),
                            static_cast<float>(frame_d[i].imag() * scale)};
        }

        // Эталонный сдвоенный пилот (640 отсчётов) для точного поиска начала кадра
        pilot_ref_.assign(frame_tx_.begin(), frame_tx_.begin() + kNPilots * kSymLen);

        // Повторяем кадр 16 раз (30720 отсчётов) — удобно для USB на 15.36 и 30.72 MSPS
        tx_buf_16x_.reserve(kFrameLen * 16);
        for (int r = 0; r < 16; ++r) {
            tx_buf_16x_.insert(tx_buf_16x_.end(), frame_tx_.begin(), frame_tx_.end());
        }
        zero_buf_16x_.assign(tx_buf_16x_.size(), {0.0f, 0.0f});
    }

    const std::vector<std::complex<float>>& tx_buffer() const { return tx_buf_16x_; }
    const std::vector<std::complex<float>>& zero_buffer() const { return zero_buf_16x_; }
    static size_t rx_capture_len() { return static_cast<size_t>(kFrameLen * 4); } // 7680

    OfdmMetrics analyze(const std::vector<std::complex<float>>& rx, float clip_threshold) const {
        OfdmMetrics m;
        if (rx.size() < static_cast<size_t>(kFrameLen * 2)) {
            m.status = "RX_SHORT";
            return m;
        }

        float peak = 0.0f;
        for (const auto& s : rx) {
            peak = std::max(peak, std::max(std::abs(s.real()), std::abs(s.imag())));
        }
        m.peak_amp = peak;

        // 1. Поиск начала первого пилота взаимной корреляцией на периоде 0..kFrameLen-1
        const size_t ref_len = pilot_ref_.size();
        std::vector<double> corr(kFrameLen, 0.0);
        int best_off = 0;
        double best_val = -1.0;

        for (int off = 0; off < kFrameLen; ++off) {
            double re_acc = 0.0, im_acc = 0.0;
            for (size_t k = 0; k < ref_len; ++k) {
                const auto& r = rx[off + k];
                const auto& p = pilot_ref_[k];
                // conj(p) * r
                re_acc += static_cast<double>(p.real()) * r.real() +
                          static_cast<double>(p.imag()) * r.imag();
                im_acc += static_cast<double>(p.real()) * r.imag() -
                          static_cast<double>(p.imag()) * r.real();
            }
            double mag2 = re_acc * re_acc + im_acc * im_acc;
            corr[off] = mag2;
            if (mag2 > best_val) {
                best_val = mag2;
                best_off = off;
            }
        }

        auto corr_copy = corr;
        auto mid = corr_copy.begin() + corr_copy.size() / 2;
        std::nth_element(corr_copy.begin(), mid, corr_copy.end());
        double med_corr = *mid;
        m.corr_psr_db = 10.0 * std::log10((best_val + 1e-24) / (med_corr + 1e-24));
        m.synced = (m.corr_psr_db >= 14.0);

        // 2. Извлечение БПФ символов по центру циклического префикса (+kCp/2)
        auto sym_fft = [&](int sym_idx) {
            std::vector<std::complex<double>> v(kN);
            const size_t s0 = static_cast<size_t>(best_off + sym_idx * kSymLen + kCp / 2);
            for (int i = 0; i < kN; ++i) {
                v[i] = {static_cast<double>(rx[s0 + i].real()),
                        static_cast<double>(rx[s0 + i].imag())};
            }
            fft_radix2(v, false);
            const double inv_n = 1.0 / static_cast<double>(kN);
            for (auto& c : v) c *= inv_n;
            return v;
        };

        auto yp0 = sym_fft(0);
        auto yp1 = sym_fft(1);
        std::vector<std::complex<double>> h_hat(active_bins_.size());
        std::vector<double> h_db(active_bins_.size());
        for (size_t i = 0; i < active_bins_.size(); ++i) {
            int k = active_bins_[i];
            auto yp = 0.5 * (yp0[k] + yp1[k]);
            h_hat[i] = yp / x_pilot_[k];
            h_db[i] = 20.0 * std::log10(std::abs(h_hat[i]) + 1e-12);
        }

        // Неравномерность АЧХ в полосе (P95 - P05)
        std::sort(h_db.begin(), h_db.end());
        size_t i05 = static_cast<size_t>(0.05 * static_cast<double>(h_db.size()));
        size_t i95 = static_cast<size_t>(0.95 * static_cast<double>(h_db.size() - 1));
        m.ripple_db = h_db[i95] - h_db[i05];

        // 3. Мощность в полосе, ACLR и EVM по 4 информационным символам
        double inband_sum_acc = 0.0;
        double oob_mean_acc = 0.0;
        double err_sq = 0.0;
        double ref_sq = 0.0;

        for (int d = 0; d < kNData; ++d) {
            auto yd = sym_fft(kNPilots + d);
            double sym_inband = 0.0;
            for (size_t i = 0; i < active_bins_.size(); ++i) {
                int k = active_bins_[i];
                sym_inband += std::norm(yd[k]);
                if (std::abs(h_hat[i]) > 1e-10) {
                    auto x_eq = yd[k] / h_hat[i];
                    err_sq += std::norm(x_eq - x_data_[d][k]);
                } else {
                    err_sq += std::norm(x_data_[d][k]);
                }
                ref_sq += std::norm(x_data_[d][k]);
            }
            inband_sum_acc += sym_inband;

            double sym_oob = 0.0;
            for (int k : oob_bins_) sym_oob += std::norm(yd[k]);
            oob_mean_acc += sym_oob / static_cast<double>(oob_bins_.size());
        }

        const double avg_inband_pwr = inband_sum_acc / static_cast<double>(kNData);
        const double avg_inband_bin = avg_inband_pwr / static_cast<double>(active_bins_.size());
        const double avg_oob_bin = oob_mean_acc / static_cast<double>(kNData);

        m.band_power_dbfs = 10.0 * std::log10(avg_inband_pwr + 1e-18);
        m.oob_noise_dbfs = 10.0 * std::log10(avg_oob_bin + 1e-18);
        m.aclr_db = 10.0 * std::log10((avg_inband_bin + 1e-18) / (avg_oob_bin + 1e-18));
        m.evm_pct = 100.0 * std::sqrt(err_sq / (ref_sq + 1e-18));

        if (m.peak_amp >= clip_threshold) {
            m.status = "CLIPPING";
        } else if (!m.synced) {
            m.status = "NO_SYNC";
        } else {
            m.status = "OK";
        }
        return m;
    }

private:
    static uint32_t xorshift32(uint32_t s) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }

    std::vector<std::complex<double>> make_qpsk(uint32_t seed) const {
        std::vector<std::complex<double>> x(kN, {0.0, 0.0});
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        uint32_t st = seed;
        for (int k : active_bins_) {
            st = xorshift32(st);
            double re = (st & 1u) ? inv_s2 : -inv_s2;
            double im = (st & 2u) ? inv_s2 : -inv_s2;
            x[k] = {re, im};
        }
        return x;
    }

    static std::vector<std::complex<double>> modulate_sym(const std::vector<std::complex<double>>& x) {
        auto td = x;
        fft_radix2(td, true);
        std::vector<std::complex<double>> out;
        out.reserve(kSymLen);
        out.insert(out.end(), td.end() - kCp, td.end());
        out.insert(out.end(), td.begin(), td.end());
        return out;
    }

    std::vector<int> active_bins_;
    std::vector<int> oob_bins_;
    std::vector<std::complex<double>> x_pilot_;
    std::vector<std::vector<std::complex<double>>> x_data_;
    std::vector<std::complex<float>> frame_tx_;
    std::vector<std::complex<float>> pilot_ref_;
    std::vector<std::complex<float>> tx_buf_16x_;
    std::vector<std::complex<float>> zero_buf_16x_;
};

// --- Вспомогательные обёртки UHD ---

bool has_sensor(const std::vector<std::string>& names, const std::string& target) {
    return std::find(names.begin(), names.end(), target) != names.end();
}

double read_hw_rssi(uhd::usrp::multi_usrp::sptr usrp, size_t ch) {
    try {
        auto names = usrp->get_rx_sensor_names(ch);
        if (has_sensor(names, "rssi")) {
            return usrp->get_rx_sensor("rssi", ch).to_real();
        }
    } catch (...) {
    }
    return kNaN;
}

bool wait_lo_lock(uhd::usrp::multi_usrp::sptr usrp, int timeout_ms = 1000) {
    auto start = std::chrono::steady_clock::now();
    bool has_tx = false, has_rx = false;
    try {
        has_tx = has_sensor(usrp->get_tx_sensor_names(0), "lo_locked");
        has_rx = has_sensor(usrp->get_rx_sensor_names(0), "lo_locked");
    } catch (...) {
        return false;
    }
    while (true) {
        try {
            bool tx_ok = !has_tx || usrp->get_tx_sensor("lo_locked", 0).to_bool();
            bool rx_ok = !has_rx || usrp->get_rx_sensor("lo_locked", 0).to_bool();
            if (tx_ok && rx_ok) return true;
        } catch (...) {
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
        if (ms > timeout_ms) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

struct AsyncStats {
    int acks = 0;
    int underflows = 0;
    int late = 0;
};

void drain_async(uhd::tx_streamer::sptr tx_stream) {
    if (!tx_stream) return;
    uhd::async_metadata_t md;
    while (tx_stream->recv_async_msg(md, 0.0)) {
    }
}

AsyncStats wait_tx_acks(uhd::tx_streamer::sptr tx_stream, int expected_acks, int timeout_ms = 600) {
    AsyncStats st;
    if (!tx_stream) return st;
    uhd::async_metadata_t md;
    auto start = std::chrono::steady_clock::now();
    while (st.acks < expected_acks) {
        if (tx_stream->recv_async_msg(md, 0.05)) {
            switch (md.event_code) {
                case uhd::async_metadata_t::EVENT_CODE_BURST_ACK:
                    ++st.acks;
                    break;
                case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW:
                case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW_IN_PACKET:
                    ++st.underflows;
                    break;
                case uhd::async_metadata_t::EVENT_CODE_TIME_ERROR:
                    ++st.late;
                    break;
                default:
                    break;
            }
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
        if (ms > timeout_ms) break;
    }
    return st;
}

// RAII-охранник фонового потока передачи (исключает std::terminate при исключении)
struct TxThreadGuard {
    std::atomic<bool>& flag;
    std::thread& th;
    ~TxThreadGuard() {
        flag.store(false, std::memory_order_relaxed);
        if (th.joinable()) th.join();
    }
};

struct CaptureResult {
    bool ok = false;
    int rx_overflows = 0;
    int tx_underflows = 0;
    int tx_late = 0;
    std::vector<double> hw_rssi;
    std::string err_msg;
};

// Универсальный синхронный захват 1x1 или 2x2 с одной повторной попыткой при ошибке
CaptureResult capture_txrx(uhd::usrp::multi_usrp::sptr usrp,
                           uhd::tx_streamer::sptr tx_stream,
                           uhd::rx_streamer::sptr rx_stream,
                           const std::vector<size_t>& tx_chs,
                           const std::vector<size_t>& rx_chs,
                           const std::vector<const std::vector<std::complex<float>>*>& tx_bufs,
                           size_t rx_samps,
                           std::vector<std::vector<std::complex<float>>>& rx_bufs,
                           double tx_settle_sec = 0.07) {
    CaptureResult res;
    res.hw_rssi.assign(rx_chs.size(), kNaN);
    rx_bufs.resize(rx_chs.size());

    for (int attempt = 0; attempt < 2; ++attempt) {
        res = CaptureResult{};
        res.hw_rssi.assign(rx_chs.size(), kNaN);
        for (auto& b : rx_bufs) b.assign(rx_samps, {0.0f, 0.0f});

        drain_async(tx_stream);

        try {
            const uhd::time_spec_t t0 = usrp->get_time_now();
            const uhd::time_spec_t tx_start = t0 + uhd::time_spec_t(0.05);
            const uhd::time_spec_t rx_start = tx_start + uhd::time_spec_t(tx_settle_sec);

            uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_NUM_SAMPS_AND_DONE);
            cmd.num_samps = rx_samps;
            cmd.stream_now = false;
            cmd.time_spec = rx_start;
            rx_stream->issue_stream_cmd(cmd);

            std::atomic<bool> tx_running{true};
            std::thread tx_thread([&]() {
                try {
                    uhd::tx_metadata_t md;
                    md.start_of_burst = true;
                    md.end_of_burst = false;
                    md.has_time_spec = true;
                    md.time_spec = tx_start;

                    std::vector<const void*> ptrs;
                    ptrs.reserve(tx_bufs.size());
                    for (const auto* b : tx_bufs) ptrs.push_back(b->data());
                    const size_t chunk = tx_bufs[0]->size();

                    while (tx_running.load(std::memory_order_relaxed)) {
                        tx_stream->send(ptrs, chunk, md, 0.5);
                        md.start_of_burst = false;
                        md.has_time_spec = false;
                    }
                    md.start_of_burst = false;
                    md.has_time_spec = false;
                    md.end_of_burst = true;
                    tx_stream->send(ptrs, 0, md, 0.5);
                } catch (...) {
                }
            });

            {
                TxThreadGuard guard{tx_running, tx_thread};
                uhd::rx_metadata_t rx_md;
                size_t received = 0;
                bool ok = true;

                while (received < rx_samps) {
                    std::vector<void*> ptrs;
                    ptrs.reserve(rx_bufs.size());
                    for (auto& b : rx_bufs) ptrs.push_back(&b[received]);

                    size_t n = rx_stream->recv(ptrs, rx_samps - received, rx_md, 1.8);
                    if (rx_md.error_code == uhd::rx_metadata_t::ERROR_CODE_OVERFLOW) {
                        ++res.rx_overflows;
                        res.err_msg = "OVERFLOW";
                        ok = false;
                        break;
                    } else if (rx_md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE) {
                        res.err_msg = rx_md.strerror();
                        ok = false;
                        break;
                    }
                    if (n == 0) {
                        res.err_msg = "ZERO_SAMPLES";
                        ok = false;
                        break;
                    }
                    received += n;
                }

                // Считываем аппаратный RSSI, пока TX ещё работает
                for (size_t i = 0; i < rx_chs.size(); ++i) {
                    res.hw_rssi[i] = read_hw_rssi(usrp, rx_chs[i]);
                }
                res.ok = ok;
            } // tx_running = false и tx_thread.join()

            auto ast = wait_tx_acks(tx_stream, static_cast<int>(tx_chs.size()));
            res.tx_underflows = ast.underflows;
            res.tx_late = ast.late;

            if (res.ok) return res;
        } catch (const std::exception& e) {
            res.ok = false;
            res.err_msg = e.what();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    return res;
}

// Захват только приёма (без TX-стримера) для пассивного скана эфира
CaptureResult capture_rx_only(uhd::usrp::multi_usrp::sptr usrp,
                              uhd::rx_streamer::sptr rx_stream,
                              const std::vector<size_t>& rx_chs,
                              size_t rx_samps,
                              std::vector<std::vector<std::complex<float>>>& rx_bufs) {
    CaptureResult res;
    res.hw_rssi.assign(rx_chs.size(), kNaN);
    rx_bufs.resize(rx_chs.size());

    for (int attempt = 0; attempt < 2; ++attempt) {
        res = CaptureResult{};
        res.hw_rssi.assign(rx_chs.size(), kNaN);
        for (auto& b : rx_bufs) b.assign(rx_samps, {0.0f, 0.0f});

        try {
            uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_NUM_SAMPS_AND_DONE);
            cmd.num_samps = rx_samps;
            cmd.stream_now = false;
            cmd.time_spec = usrp->get_time_now() + uhd::time_spec_t(0.05);
            rx_stream->issue_stream_cmd(cmd);

            uhd::rx_metadata_t rx_md;
            size_t received = 0;
            bool ok = true;
            while (received < rx_samps) {
                std::vector<void*> ptrs;
                ptrs.reserve(rx_bufs.size());
                for (auto& b : rx_bufs) ptrs.push_back(&b[received]);
                size_t n = rx_stream->recv(ptrs, rx_samps - received, rx_md, 1.5);
                if (rx_md.error_code == uhd::rx_metadata_t::ERROR_CODE_OVERFLOW) {
                    ++res.rx_overflows;
                    res.err_msg = "OVERFLOW";
                    ok = false;
                    break;
                } else if (rx_md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE) {
                    res.err_msg = rx_md.strerror();
                    ok = false;
                    break;
                }
                if (n == 0) {
                    res.err_msg = "ZERO_SAMPLES";
                    ok = false;
                    break;
                }
                received += n;
            }
            for (size_t i = 0; i < rx_chs.size(); ++i) {
                res.hw_rssi[i] = read_hw_rssi(usrp, rx_chs[i]);
            }
            res.ok = ok;
            if (res.ok) return res;
        } catch (const std::exception& e) {
            res.ok = false;
            res.err_msg = e.what();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return res;
}

// --- Главный исполнитель тестов для одного полного прогона (repeat_id) ---

class BoardDiagRunner {
public:
    BoardDiagRunner(const SuiteConfig& cfg,
                    const std::string& serial,
                    int repeat_id,
                    uhd::usrp::multi_usrp::sptr usrp,
                    std::ofstream& csv,
                    const OfdmCodec& ofdm)
        : cfg_(cfg),
          serial_(serial),
          repeat_id_(repeat_id),
          usrp_(usrp),
          csv_(csv),
          ofdm_(ofdm) {
        max_tx_gain_ = usrp_->get_tx_gain_range(0).stop();
        usrp_->set_master_clock_rate(cfg_.master_clock_rate);
        usrp_->set_time_now(uhd::time_spec_t(0.0));
        configure_rate_and_defaults(cfg_.base_sample_rate);
    }

    ~BoardDiagRunner() {
        safe_zero_tx();
        release_streams();
    }

    void run_all() {
        run_guarded("1. rx_noise_scan", [&]() { exp_rx_noise_scan(); });
        run_guarded("2. common_freq_same_tone", [&]() { exp_common_freq_same_tone(); });
        run_guarded("3. matrix_2x2_split", [&]() { exp_matrix_2x2_split(); });
        run_guarded("4. pair_rf_sweep_sym", [&]() { exp_pair_rf_sweep_sym(); });
        run_guarded("5. antenna_switch_matrix", [&]() { exp_antenna_switch_matrix(); });
        run_guarded("6. siso_vs_mimo", [&]() { exp_siso_vs_mimo(); });
        run_guarded("7. settling_time", [&]() { exp_settling_time(); });
        run_guarded("8. rx_gain_sweep", [&]() { exp_rx_gain_sweep(); });
        run_guarded("9. tx_high_power", [&]() { exp_tx_high_power(); });
        run_guarded("10. lo_offset_check", [&]() { exp_lo_offset_check(); });
        run_guarded("11. bw_sweep_ofdm", [&]() { exp_bw_sweep_ofdm(); });
        safe_zero_tx();
        release_streams();
    }

private:
    void release_streams() {
        tx_stream_.reset();
        rx_stream_.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    void safe_zero_tx() {
        try {
            usrp_->set_tx_gain(0.0, 0);
            usrp_->set_tx_gain(0.0, 1);
        } catch (...) {
        }
    }

    void configure_rate_and_defaults(double rate_hz) {
        release_streams();
        for (size_t ch = 0; ch < 2; ++ch) {
            usrp_->set_tx_rate(rate_hz, ch);
            usrp_->set_rx_rate(rate_hz, ch);
            usrp_->set_tx_bandwidth(rate_hz, ch);
            usrp_->set_rx_bandwidth(rate_hz, ch);
            usrp_->set_tx_antenna("TX/RX", ch);
            usrp_->set_rx_antenna("RX2", ch);
            usrp_->set_rx_agc(false, ch);
            usrp_->set_tx_gain(0.0, ch);
            usrp_->set_rx_gain(cfg_.default_rx_gain, ch);
        }
        actual_rate_ = usrp_->get_rx_rate(0);
        actual_bw_ = usrp_->get_rx_bandwidth(0);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }

    void make_streams(const std::vector<size_t>& tx_chs, const std::vector<size_t>& rx_chs) {
        release_streams();
        if (!tx_chs.empty()) {
            uhd::stream_args_t sa("fc32", "sc16");
            sa.channels = tx_chs;
            tx_stream_ = usrp_->get_tx_stream(sa);
        }
        if (!rx_chs.empty()) {
            uhd::stream_args_t sa("fc32", "sc16");
            sa.channels = rx_chs;
            rx_stream_ = usrp_->get_rx_stream(sa);
        }
    }

    bool tune_both(double rf_freq_hz, double rx_lo_offset_hz = 0.0, int post_settle_ms = 80) {
        safe_zero_tx();
        uhd::tune_request_t tx_req(rf_freq_hz);
        uhd::tune_request_t rx_req(rf_freq_hz + rx_lo_offset_hz);
        for (size_t ch = 0; ch < 2; ++ch) {
            usrp_->set_tx_freq(tx_req, ch);
            usrp_->set_rx_freq(rx_req, ch);
        }
        bool locked = wait_lo_lock(usrp_, 1200);
        if (post_settle_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(post_settle_ms));
        }
        return locked;
    }

    CsvRow base_row(const std::string& test_name,
                    const std::string& sub_mode,
                    const std::string& stream_mode,
                    const std::string& waveform,
                    double rf_freq_hz,
                    double rx_lo_offset_hz,
                    int settle_ms,
                    int tx_ch,
                    int rx_ch,
                    const std::string& tx_ant,
                    const std::string& rx_ant) const {
        CsvRow r;
        r.serial = serial_;
        r.timestamp = now_iso8601();
        r.repeat_id = repeat_id_;
        r.psu_mode = cfg_.psu_mode;
        r.ant_note = cfg_.ant_note;
        r.test_name = test_name;
        r.sub_mode = sub_mode;
        r.stream_mode = stream_mode;
        r.waveform = waveform;
        r.rf_freq_hz = rf_freq_hz;
        r.rx_lo_offset_hz = rx_lo_offset_hz;
        r.sample_rate_hz = actual_rate_;
        r.bw_hz = actual_bw_;
        r.settle_ms = settle_ms;
        r.tx_ch = tx_ch;
        r.rx_ch = rx_ch;
        r.tx_ant = tx_ant;
        r.rx_ant = rx_ant;
        if (tx_ch >= 0) {
            r.tx_gain_db = usrp_->get_tx_gain(static_cast<size_t>(tx_ch));
            r.tx_atten_db = max_tx_gain_ - r.tx_gain_db;
        }
        if (rx_ch >= 0) {
            r.rx_gain_db = usrp_->get_rx_gain(static_cast<size_t>(rx_ch));
        }
        return r;
    }

    void fill_cw(CsvRow& r, const CwMetrics& m, const CaptureResult& cap, size_t rx_idx, bool lo_ok) {
        r.lo_locked = lo_ok ? 1 : 0;
        r.rx_overflows = cap.rx_overflows;
        r.tx_underflows = cap.tx_underflows;
        r.tx_late = cap.tx_late;
        if (rx_idx < cap.hw_rssi.size()) r.hw_rssi_dbm = cap.hw_rssi[rx_idx];

        if (!cap.ok) {
            r.status = "RX_ERR";
            r.err_msg = cap.err_msg;
            return;
        }
        r.rx_power_dbfs = m.rx_power_dbfs;
        r.noise_floor_dbfs = m.noise_floor_dbfs;
        r.snr_db = m.snr_db;
        r.crosstalk_dbfs = m.crosstalk_dbfs;
        r.image_dbfs = m.image_dbfs;
        r.irr_db = m.irr_db;
        r.dc_dbfs = m.dc_dbfs;
        r.peak_spur_dbfs = m.peak_spur_dbfs;
        r.peak_amp = m.peak_amp;
        r.tone_detected = m.tone_detected ? 1 : 0;
        r.status = m.status;
    }

    void fill_ofdm(CsvRow& r, const OfdmMetrics& m, const CaptureResult& cap, size_t rx_idx, bool lo_ok) {
        r.lo_locked = lo_ok ? 1 : 0;
        r.rx_overflows = cap.rx_overflows;
        r.tx_underflows = cap.tx_underflows;
        r.tx_late = cap.tx_late;
        if (rx_idx < cap.hw_rssi.size()) r.hw_rssi_dbm = cap.hw_rssi[rx_idx];

        if (!cap.ok) {
            r.status = "RX_ERR";
            r.err_msg = cap.err_msg;
            return;
        }
        r.rx_power_dbfs = m.band_power_dbfs;
        r.noise_floor_dbfs = m.oob_noise_dbfs;
        r.snr_db = m.aclr_db;
        r.aclr_db = m.aclr_db;
        r.evm_pct = m.evm_pct;
        r.ripple_db = m.ripple_db;
        r.corr_psr_db = m.corr_psr_db;
        r.peak_amp = m.peak_amp;
        r.tone_detected = m.synced ? 1 : 0;
        r.status = m.status;
    }

    template <typename Fn>
    void run_guarded(const std::string& label, Fn&& fn) {
        std::cout << "\n[Repeat " << repeat_id_ << "] === " << label << " ===\n";
        try {
            fn();
        } catch (const std::exception& e) {
            std::cerr << "  [EXP_ERROR] " << label << ": " << e.what() << "\n";
            CsvRow r;
            r.serial = serial_;
            r.timestamp = now_iso8601();
            r.repeat_id = repeat_id_;
            r.psu_mode = cfg_.psu_mode;
            r.ant_note = cfg_.ant_note;
            r.test_name = label;
            r.status = "EXP_ERR";
            r.err_msg = e.what();
            write_csv_row(csv_, r);
        }
        safe_zero_tx();
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 1: Пассивный скан эфира (RX-only, TX выключен)
    // -------------------------------------------------------------------------
    void exp_rx_noise_scan() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({}, {0, 1});
        const auto& freqs = (cfg_.profile == "quick") ? cfg_.matrix_rf_freqs : cfg_.all_rf_freqs;

        for (double f : freqs) {
            bool lo = tune_both(f, 0.0, 80);
            std::vector<std::vector<std::complex<float>>> rx;
            auto cap = capture_rx_only(usrp_, rx_stream_, {0, 1}, cfg_.cw_fft_size, rx);

            for (size_t ch = 0; ch < 2; ++ch) {
                auto r = base_row("rx_noise_scan", "passive_ota", "RX_ONLY_2ch", "none",
                                  f, 0.0, 80, -1, static_cast<int>(ch), "OFF", "RX2");
                CwMetrics m;
                if (cap.ok) {
                    m = analyze_cw(rx[ch], actual_rate_, 0.0, false, 0.0, false,
                                   cfg_.min_snr_db, cfg_.clip_threshold);
                }
                fill_cw(r, m, cap, ch, lo);
                write_csv_row(csv_, r);
            }
            if (cap.ok) {
                std::cout << std::fixed << std::setprecision(1)
                          << "  " << f / 1e6 << " MHz | RSSI(hw): CH0=" << cap.hw_rssi[0]
                          << " CH1=" << cap.hw_rssi[1] << " dBm\n";
            }
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 2: Общая частота 1.0 ГГц, все каналы, общий тон (как в v1)
    // -------------------------------------------------------------------------
    void exp_common_freq_same_tone() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        const double f = 1000e6;
        const double tone = 225e3;
        auto buf = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, tone, cfg_.cw_tx_amp);
        bool lo = tune_both(f, 0.0, 80);

        const auto& gains = (cfg_.profile == "quick") ? cfg_.tx_gains_med : cfg_.tx_gains_full;
        for (double g : gains) {
            usrp_->set_tx_gain(g, 0);
            usrp_->set_tx_gain(g, 1);
            usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
            usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));

            std::vector<std::vector<std::complex<float>>> rx;
            auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                    {&buf, &buf}, cfg_.cw_fft_size, rx);

            bool clipped = false;
            for (size_t ch = 0; ch < 2; ++ch) {
                auto r = base_row("common_freq_same_tone", "both_tx_225k", "MIMO_2x2", "cw_225k",
                                  f, 0.0, 70, static_cast<int>(ch), static_cast<int>(ch), "TX/RX", "RX2");
                CwMetrics m;
                if (cap.ok) {
                    m = analyze_cw(rx[ch], actual_rate_, tone, true, 0.0, false,
                                   cfg_.min_snr_db, cfg_.clip_threshold);
                    if (m.status == "CLIPPING") clipped = true;
                }
                fill_cw(r, m, cap, ch, lo);
                write_csv_row(csv_, r);
            }
            if (cap.ok) {
                auto m0 = analyze_cw(rx[0], actual_rate_, tone, true, 0.0, false, cfg_.min_snr_db, cfg_.clip_threshold);
                auto m1 = analyze_cw(rx[1], actual_rate_, tone, true, 0.0, false, cfg_.min_snr_db, cfg_.clip_threshold);
                std::cout << std::fixed << std::setprecision(1)
                          << "  TX=" << g << " dB | CH0=" << m0.rx_power_dbfs
                          << " dBFS | CH1=" << m1.rx_power_dbfs << " dBFS\n";
            }
            if (clipped) break;
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 3: Матрица 2x2 с разнесёнными тонами на 4 частотах (< и > 2.2 ГГц)
    // -------------------------------------------------------------------------
    void exp_matrix_2x2_split() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        const double t0 = 150e3, t1 = 450e3;
        auto b0 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t0, cfg_.cw_tx_amp);
        auto b1 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t1, cfg_.cw_tx_amp);

        const auto& freqs = (cfg_.profile == "quick") ? cfg_.key_rf_freqs : cfg_.matrix_rf_freqs;
        for (double f : freqs) {
            bool lo = tune_both(f, 0.0, 80);
            const bool is_key = (std::abs(f - 1280e6) < 1e6 || std::abs(f - 2360e6) < 1e6);
            const auto& gains = (cfg_.profile == "full" && is_key) ? cfg_.tx_gains_full : cfg_.tx_gains_med;

            for (double g : gains) {
                usrp_->set_tx_gain(g, 0);
                usrp_->set_tx_gain(g, 1);
                usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
                usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(30));

                std::vector<std::vector<std::complex<float>>> rx;
                auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                        {&b0, &b1}, cfg_.cw_fft_size, rx);

                bool clipped = false;
                CwMetrics m0, m1;
                if (cap.ok) {
                    m0 = analyze_cw(rx[0], actual_rate_, t0, true, t1, true, cfg_.min_snr_db, cfg_.clip_threshold);
                    m1 = analyze_cw(rx[1], actual_rate_, t1, true, t0, true, cfg_.min_snr_db, cfg_.clip_threshold);
                    clipped = (m0.status == "CLIPPING" || m1.status == "CLIPPING");
                }

                auto r0 = base_row("matrix_2x2_split", "ch0_150k_xt450k", "MIMO_2x2", "cw_split",
                                   f, 0.0, 70, 0, 0, "TX/RX", "RX2");
                auto r1 = base_row("matrix_2x2_split", "ch1_450k_xt150k", "MIMO_2x2", "cw_split",
                                   f, 0.0, 70, 1, 1, "TX/RX", "RX2");
                fill_cw(r0, m0, cap, 0, lo);
                fill_cw(r1, m1, cap, 1, lo);
                write_csv_row(csv_, r0);
                write_csv_row(csv_, r1);

                if (cap.ok && (g == 50.0 || g == 45.0)) {
                    std::cout << std::fixed << std::setprecision(1)
                              << "  " << f / 1e6 << " MHz TX=" << g
                              << " | T0R0=" << m0.rx_power_dbfs << " T1R0=" << m0.crosstalk_dbfs
                              << " | T1R1=" << m1.rx_power_dbfs << " T0R1=" << m1.crosstalk_dbfs << "\n";
                }
                if (clipped) break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 4: Симметричный частотный проход по обоим каналам (7 частот)
    // -------------------------------------------------------------------------
    void exp_pair_rf_sweep_sym() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        const double tone = 225e3;
        auto b_tone = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, tone, cfg_.cw_tx_amp);
        auto b_zero = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, 0.0, 0.0f);

        const auto& freqs = (cfg_.profile == "quick") ? cfg_.matrix_rf_freqs : cfg_.all_rf_freqs;
        const std::vector<double> gains =
            (cfg_.profile == "quick") ? std::vector<double>{45.0} : cfg_.tx_gains_med;

        for (double f : freqs) {
            bool lo = tune_both(f, 0.0, 80);
            for (int active_tx = 0; active_tx < 2; ++active_tx) {
                for (double g : gains) {
                    usrp_->set_tx_gain(active_tx == 0 ? g : 0.0, 0);
                    usrp_->set_tx_gain(active_tx == 1 ? g : 0.0, 1);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));

                    const auto* p0 = (active_tx == 0) ? &b_tone : &b_zero;
                    const auto* p1 = (active_tx == 1) ? &b_tone : &b_zero;
                    std::vector<std::vector<std::complex<float>>> rx;
                    auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                            {p0, p1}, cfg_.cw_fft_size, rx);

                    // Логируем приём на ОБОИХ RX (и прямой TXk->RXk, и перекрёстный TXk->RX_other)
                    bool clipped = false;
                    for (int rx_ch = 0; rx_ch < 2; ++rx_ch) {
                        std::string sub = (rx_ch == active_tx) ? "direct" : "cross";
                        auto r = base_row("pair_rf_sweep_sym", sub, "MIMO_2x2", "cw_225k",
                                          f, 0.0, 70, active_tx, rx_ch, "TX/RX", "RX2");
                        CwMetrics m;
                        if (cap.ok) {
                            m = analyze_cw(rx[rx_ch], actual_rate_, tone, true, 0.0, false,
                                           cfg_.min_snr_db, cfg_.clip_threshold);
                            if (m.status == "CLIPPING") clipped = true;
                        }
                        fill_cw(r, m, cap, static_cast<size_t>(rx_ch), lo);
                        write_csv_row(csv_, r);
                    }
                    if (clipped) break;
                }
            }
            std::cout << "  " << std::fixed << std::setprecision(0) << f / 1e6 << " MHz: CH0+CH1 done\n";
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 5: Перекрёстный тест 4 разъёмов и ВЧ-ключа (RX2 <-> TX/RX)
    // -------------------------------------------------------------------------
    void exp_antenna_switch_matrix() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        const double tone = 225e3;
        auto b_tone = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, tone, cfg_.cw_tx_amp);
        const std::vector<std::string> toggle_seq = {"RX2", "TX/RX", "RX2", "TX/RX"};

        for (double f : cfg_.key_rf_freqs) {
            for (int dir = 0; dir < 2; ++dir) {
                const size_t tx_ch = static_cast<size_t>(dir);
                const size_t rx_ch = static_cast<size_t>(1 - dir);

                // Строго 1R1T перекрёстный режим: на rx_ch передатчик полностью выключен
                try {
                    make_streams({tx_ch}, {rx_ch});
                } catch (const std::exception& e) {
                    auto r = base_row("antenna_switch_matrix", "1R1T_cross_setup", "SISO_CROSS",
                                      "cw_225k", f, 0.0, 0, static_cast<int>(tx_ch),
                                      static_cast<int>(rx_ch), "TX/RX", "ERR");
                    r.status = "SETUP_ERR";
                    r.err_msg = e.what();
                    write_csv_row(csv_, r);
                    std::cerr << "  [WARN] Cross 1R1T setup failed (" << tx_ch << "->" << rx_ch
                              << "): " << e.what() << "\n";
                    continue;
                }

                bool lo = tune_both(f, 0.0, 80);
                usrp_->set_tx_antenna("TX/RX", tx_ch);
                usrp_->set_tx_gain(50.0, tx_ch);
                usrp_->set_tx_gain(0.0, rx_ch);
                usrp_->set_rx_gain(cfg_.default_rx_gain, rx_ch);

                for (size_t step = 0; step < toggle_seq.size(); ++step) {
                    const std::string& ant = toggle_seq[step];
                    usrp_->set_rx_antenna(ant, rx_ch);
                    std::this_thread::sleep_for(std::chrono::milliseconds(60));

                    std::vector<std::vector<std::complex<float>>> rx;
                    auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {tx_ch}, {rx_ch},
                                            {&b_tone}, cfg_.cw_fft_size, rx);

                    std::string sub = "toggle_" + std::to_string(step + 1) + "_" + ant;
                    auto r = base_row("antenna_switch_matrix", sub, "SISO_CROSS", "cw_225k",
                                      f, 0.0, 60, static_cast<int>(tx_ch), static_cast<int>(rx_ch),
                                      "TX/RX", ant);
                    CwMetrics m;
                    if (cap.ok) {
                        m = analyze_cw(rx[0], actual_rate_, tone, true, 0.0, false,
                                       cfg_.min_snr_db, cfg_.clip_threshold);
                    }
                    fill_cw(r, m, cap, 0, lo);
                    write_csv_row(csv_, r);

                    if (cap.ok && step < 2) {
                        std::cout << std::fixed << std::setprecision(1)
                                  << "  " << f / 1e6 << " MHz TX" << tx_ch << "->RX" << rx_ch
                                  << "(" << ant << "): " << m.rx_power_dbfs
                                  << " dBFS (RSSI=" << cap.hw_rssi[0] << ")\n";
                    }
                }
                safe_zero_tx();
                usrp_->set_rx_antenna("RX2", rx_ch);
            }
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 6: Изолированный 1-канальный режим (SISO) против 2-канального (MIMO)
    // -------------------------------------------------------------------------
    void exp_siso_vs_mimo() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        const double tone = 225e3;
        auto b_tone = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, tone, cfg_.cw_tx_amp);
        auto b_zero = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, 0.0, 0.0f);
        const std::vector<double> gains = {35.0, 50.0};

        for (double f : cfg_.key_rf_freqs) {
            // 6A: Чистый SISO (1R1T) отдельно для CH0 и CH1
            for (size_t ch = 0; ch < 2; ++ch) {
                make_streams({ch}, {ch});
                bool lo = tune_both(f, 0.0, 80);
                for (double g : gains) {
                    usrp_->set_tx_gain(g, ch);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, ch);
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));

                    std::vector<std::vector<std::complex<float>>> rx;
                    auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {ch}, {ch},
                                            {&b_tone}, cfg_.cw_fft_size, rx);
                    auto r = base_row("siso_vs_mimo", "siso_1r1t", "SISO_1x1", "cw_225k",
                                      f, 0.0, 70, static_cast<int>(ch), static_cast<int>(ch), "TX/RX", "RX2");
                    CwMetrics m;
                    if (cap.ok) {
                        m = analyze_cw(rx[0], actual_rate_, tone, true, 0.0, false,
                                       cfg_.min_snr_db, cfg_.clip_threshold);
                    }
                    fill_cw(r, m, cap, 0, lo);
                    write_csv_row(csv_, r);
                }
                safe_zero_tx();
            }

            // 6B: То же самое в режиме MIMO (2R2T), активен по одному TX для честного сравнения
            make_streams({0, 1}, {0, 1});
            bool lo = tune_both(f, 0.0, 80);
            for (size_t ch = 0; ch < 2; ++ch) {
                for (double g : gains) {
                    usrp_->set_tx_gain(ch == 0 ? g : 0.0, 0);
                    usrp_->set_tx_gain(ch == 1 ? g : 0.0, 1);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));

                    const auto* p0 = (ch == 0) ? &b_tone : &b_zero;
                    const auto* p1 = (ch == 1) ? &b_tone : &b_zero;
                    std::vector<std::vector<std::complex<float>>> rx;
                    auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                            {p0, p1}, cfg_.cw_fft_size, rx);
                    auto r = base_row("siso_vs_mimo", "mimo_2r2t_single_tx", "MIMO_2x2", "cw_225k",
                                      f, 0.0, 70, static_cast<int>(ch), static_cast<int>(ch), "TX/RX", "RX2");
                    CwMetrics m;
                    if (cap.ok) {
                        m = analyze_cw(rx[ch], actual_rate_, tone, true, 0.0, false,
                                       cfg_.min_snr_db, cfg_.clip_threshold);
                    }
                    fill_cw(r, m, cap, ch, lo);
                    write_csv_row(csv_, r);
                }
            }
            std::cout << "  " << std::fixed << std::setprecision(0) << f / 1e6
                      << " MHz: SISO vs MIMO done\n";
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 7: Задержки установления после скачка + непрерывный TX-поток
    // -------------------------------------------------------------------------
    void exp_settling_time() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        const double t0 = 150e3, t1 = 450e3;
        auto b0 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t0, cfg_.cw_tx_amp);
        auto b1 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t1, cfg_.cw_tx_amp);

        // 7A: Скачок через границу диапазона 2.2 ГГц (1280 -> 3120 и 3120 -> 1280)
        const std::vector<std::pair<double, double>> jumps = {{1280e6, 3120e6}, {3120e6, 1280e6}};
        for (const auto& jp : jumps) {
            tune_both(jp.first, 0.0, 100);
            // Резкий скачок на целевую частоту без пост-задержки
            bool lo = tune_both(jp.second, 0.0, 0);
            usrp_->set_tx_gain(50.0, 0);
            usrp_->set_tx_gain(50.0, 1);
            usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
            usrp_->set_rx_gain(cfg_.default_rx_gain, 1);

            auto t_jump = std::chrono::steady_clock::now();
            for (int target_ms : cfg_.settle_delays_ms) {
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t_jump)
                                   .count();
                if (target_ms > elapsed) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(target_ms - elapsed));
                }
                int actual_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t_jump)
                        .count());

                std::vector<std::vector<std::complex<float>>> rx;
                auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                        {&b0, &b1}, cfg_.cw_fft_size, rx, 0.02);

                CwMetrics m0, m1;
                if (cap.ok) {
                    m0 = analyze_cw(rx[0], actual_rate_, t0, true, t1, true, cfg_.min_snr_db, cfg_.clip_threshold);
                    m1 = analyze_cw(rx[1], actual_rate_, t1, true, t0, true, cfg_.min_snr_db, cfg_.clip_threshold);
                }
                std::string sub = "jump_to_" + std::to_string(static_cast<int>(jp.second / 1e6)) + "M";
                auto r0 = base_row("settling_time", sub, "MIMO_2x2", "cw_split",
                                   jp.second, 0.0, actual_ms, 0, 0, "TX/RX", "RX2");
                auto r1 = base_row("settling_time", sub, "MIMO_2x2", "cw_split",
                                   jp.second, 0.0, actual_ms, 1, 1, "TX/RX", "RX2");
                fill_cw(r0, m0, cap, 0, lo);
                fill_cw(r1, m1, cap, 1, lo);
                write_csv_row(csv_, r0);
                write_csv_row(csv_, r1);
            }
            std::cout << "  Jump -> " << static_cast<int>(jp.second / 1e6) << " MHz (20..1500 ms) done\n";
        }

        // 7B: Непрерывный TX-поток без стоп/старта пачек, смена усиления на лету (пауза 300 мс)
        const double f_cont = 2360e6;
        bool lo = tune_both(f_cont, 0.0, 120);
        usrp_->set_tx_gain(20.0, 0);
        usrp_->set_tx_gain(20.0, 1);
        usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
        usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
        drain_async(tx_stream_);

        std::atomic<bool> tx_running{true};
        std::thread tx_thread([&]() {
            try {
                uhd::tx_metadata_t md;
                md.start_of_burst = true;
                md.end_of_burst = false;
                md.has_time_spec = false;
                std::vector<const void*> ptrs = {b0.data(), b1.data()};
                while (tx_running.load(std::memory_order_relaxed)) {
                    tx_stream_->send(ptrs, b0.size(), md, 0.5);
                    md.start_of_burst = false;
                }
                md.end_of_burst = true;
                tx_stream_->send(ptrs, 0, md, 0.5);
            } catch (...) {
            }
        });

        {
            TxThreadGuard guard{tx_running, tx_thread};
            std::this_thread::sleep_for(std::chrono::milliseconds(250));

            for (double g : cfg_.tx_gains_full) {
                usrp_->set_tx_gain(g, 0);
                usrp_->set_tx_gain(g, 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));

                CaptureResult cap;
                cap.hw_rssi.assign(2, kNaN);
                std::vector<std::complex<float>> rx0(cfg_.cw_fft_size), rx1(cfg_.cw_fft_size);

                uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_NUM_SAMPS_AND_DONE);
                cmd.num_samps = cfg_.cw_fft_size;
                cmd.stream_now = false;
                cmd.time_spec = usrp_->get_time_now() + uhd::time_spec_t(0.04);
                rx_stream_->issue_stream_cmd(cmd);

                uhd::rx_metadata_t rx_md;
                size_t got = 0;
                cap.ok = true;
                while (got < cfg_.cw_fft_size) {
                    std::vector<void*> ptrs = {&rx0[got], &rx1[got]};
                    size_t n = rx_stream_->recv(ptrs, cfg_.cw_fft_size - got, rx_md, 1.5);
                    if (rx_md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE) {
                        cap.ok = false;
                        cap.err_msg = rx_md.strerror();
                        if (rx_md.error_code == uhd::rx_metadata_t::ERROR_CODE_OVERFLOW) ++cap.rx_overflows;
                        break;
                    }
                    got += n;
                }
                cap.hw_rssi[0] = read_hw_rssi(usrp_, 0);
                cap.hw_rssi[1] = read_hw_rssi(usrp_, 1);

                CwMetrics m0, m1;
                if (cap.ok) {
                    m0 = analyze_cw(rx0, actual_rate_, t0, true, t1, true, cfg_.min_snr_db, cfg_.clip_threshold);
                    m1 = analyze_cw(rx1, actual_rate_, t1, true, t0, true, cfg_.min_snr_db, cfg_.clip_threshold);
                }
                auto r0 = base_row("settling_time", "continuous_tx_300ms", "MIMO_2x2", "cw_split",
                                   f_cont, 0.0, 300, 0, 0, "TX/RX", "RX2");
                auto r1 = base_row("settling_time", "continuous_tx_300ms", "MIMO_2x2", "cw_split",
                                   f_cont, 0.0, 300, 1, 1, "TX/RX", "RX2");
                fill_cw(r0, m0, cap, 0, lo);
                fill_cw(r1, m1, cap, 1, lo);
                write_csv_row(csv_, r0);
                write_csv_row(csv_, r1);
                if (m0.status == "CLIPPING" || m1.status == "CLIPPING") break;
            }
        }
        wait_tx_acks(tx_stream_, 2);
        std::cout << "  Continuous TX sweep (2360 MHz, 300 ms hold) done\n";
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 8: Проход по RX gain (линейность МШУ и приёмного тракта)
    // -------------------------------------------------------------------------
    void exp_rx_gain_sweep() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        const double t0 = 150e3, t1 = 450e3;
        auto b0 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t0, cfg_.cw_tx_amp);
        auto b1 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t1, cfg_.cw_tx_amp);

        for (double f : cfg_.key_rf_freqs) {
            bool lo = tune_both(f, 0.0, 80);
            usrp_->set_tx_gain(40.0, 0);
            usrp_->set_tx_gain(40.0, 1);

            for (double rx_g : cfg_.rx_gains_sweep) {
                usrp_->set_rx_gain(rx_g, 0);
                usrp_->set_rx_gain(rx_g, 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(30));

                std::vector<std::vector<std::complex<float>>> rx;
                auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                        {&b0, &b1}, cfg_.cw_fft_size, rx);
                CwMetrics m0, m1;
                if (cap.ok) {
                    m0 = analyze_cw(rx[0], actual_rate_, t0, true, t1, true, cfg_.min_snr_db, cfg_.clip_threshold);
                    m1 = analyze_cw(rx[1], actual_rate_, t1, true, t0, true, cfg_.min_snr_db, cfg_.clip_threshold);
                }
                auto r0 = base_row("rx_gain_sweep", "tx40_fixed", "MIMO_2x2", "cw_split",
                                   f, 0.0, 70, 0, 0, "TX/RX", "RX2");
                auto r1 = base_row("rx_gain_sweep", "tx40_fixed", "MIMO_2x2", "cw_split",
                                   f, 0.0, 70, 1, 1, "TX/RX", "RX2");
                fill_cw(r0, m0, cap, 0, lo);
                fill_cw(r1, m1, cap, 1, lo);
                write_csv_row(csv_, r0);
                write_csv_row(csv_, r1);
                if (m0.status == "CLIPPING" || m1.status == "CLIPPING") break;
            }
            std::cout << "  " << static_cast<int>(f / 1e6) << " MHz: RX gain 10..60 dB done\n";
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 9: Тест высокой мощности TX и компрессии УМ (RX gain = 10 дБ)
    // -------------------------------------------------------------------------
    void exp_tx_high_power() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        const double t0 = 150e3, t1 = 450e3;
        auto b0 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t0, cfg_.cw_tx_amp);
        auto b1 = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, t1, cfg_.cw_tx_amp);

        for (double f : cfg_.key_rf_freqs) {
            bool lo = tune_both(f, 0.0, 80);
            usrp_->set_rx_gain(10.0, 0);
            usrp_->set_rx_gain(10.0, 1);

            for (double tx_g : cfg_.tx_high_gains) {
                usrp_->set_tx_gain(tx_g, 0);
                usrp_->set_tx_gain(tx_g, 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(30));

                std::vector<std::vector<std::complex<float>>> rx;
                auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                        {&b0, &b1}, cfg_.cw_fft_size, rx);
                CwMetrics m0, m1;
                if (cap.ok) {
                    m0 = analyze_cw(rx[0], actual_rate_, t0, true, t1, true, cfg_.min_snr_db, cfg_.clip_threshold);
                    m1 = analyze_cw(rx[1], actual_rate_, t1, true, t0, true, cfg_.min_snr_db, cfg_.clip_threshold);
                }
                auto r0 = base_row("tx_high_power", "rx10_compression", "MIMO_2x2", "cw_split",
                                   f, 0.0, 70, 0, 0, "TX/RX", "RX2");
                auto r1 = base_row("tx_high_power", "rx10_compression", "MIMO_2x2", "cw_split",
                                   f, 0.0, 70, 1, 1, "TX/RX", "RX2");
                fill_cw(r0, m0, cap, 0, lo);
                fill_cw(r1, m1, cap, 1, lo);
                write_csv_row(csv_, r0);
                write_csv_row(csv_, r1);
                if (m0.status == "CLIPPING" || m1.status == "CLIPPING") {
                    std::cout << "  [PROTECT] Clipping at TX=" << tx_g << " dB, stop ramp.\n";
                    break;
                }
            }
            std::cout << "  " << static_cast<int>(f / 1e6) << " MHz: TX 50..75 dB done\n";
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 10: Разнесение TX LO и RX LO (отделение сигнала от LO leakage и DC)
    // -------------------------------------------------------------------------
    void exp_lo_offset_check() {
        configure_rate_and_defaults(cfg_.base_sample_rate);
        make_streams({0, 1}, {0, 1});
        // TX LO = f, TX тон = +150 кГц -> RF = f + 150 кГц
        // RX LO = f - 450 кГц -> полезный тон в +600 кГц, TX LO leakage в +450 кГц, RX DC в 0 Гц
        const double tx_tone = 150e3;
        const double rx_lo_off = -450e3;
        const double rx_expected_sig = tx_tone - rx_lo_off; // +600 кГц
        const double rx_tx_lo_leak = -rx_lo_off;            // +450 кГц

        auto b_tone = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, tx_tone, cfg_.cw_tx_amp);
        auto b_zero = make_cw_buffer(cfg_.cw_fft_size, actual_rate_, 0.0, 0.0f);

        for (double f : cfg_.key_rf_freqs) {
            bool lo = tune_both(f, rx_lo_off, 80);
            for (int ch = 0; ch < 2; ++ch) {
                usrp_->set_tx_gain(ch == 0 ? 50.0 : 0.0, 0);
                usrp_->set_tx_gain(ch == 1 ? 50.0 : 0.0, 1);
                usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
                usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(30));

                const auto* p0 = (ch == 0) ? &b_tone : &b_zero;
                const auto* p1 = (ch == 1) ? &b_tone : &b_zero;
                std::vector<std::vector<std::complex<float>>> rx;
                auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                        {p0, p1}, cfg_.cw_fft_size, rx);

                auto r = base_row("lo_offset_check", "sig600k_txlo450k", "MIMO_2x2", "cw_150k",
                                  f, rx_lo_off, 70, ch, ch, "TX/RX", "RX2");
                CwMetrics m;
                if (cap.ok) {
                    // В поле crosstalk_dbfs здесь кладётся уровень просачивания TX LO (+450 кГц)
                    m = analyze_cw(rx[ch], actual_rate_, rx_expected_sig, true, rx_tx_lo_leak, true,
                                   cfg_.min_snr_db, cfg_.clip_threshold);
                }
                fill_cw(r, m, cap, static_cast<size_t>(ch), lo);
                write_csv_row(csv_, r);

                if (cap.ok) {
                    std::cout << std::fixed << std::setprecision(1)
                              << "  " << f / 1e6 << " MHz CH" << ch
                              << " | Sig=" << m.rx_power_dbfs << " dBFS | TX_LO_leak=" << m.crosstalk_dbfs
                              << " dBFS | IRR=" << m.irr_db << " dB\n";
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // ЭКСПЕРИМЕНТ 11: Широкополосный QPSK-OFDM и свип по ширине полосы
    // -------------------------------------------------------------------------
    void exp_bw_sweep_ofdm() {
        const auto& freqs = (cfg_.profile == "quick")
                                ? std::vector<double>{2360e6}
                                : cfg_.key_rf_freqs;

        // 11A: MIMO 2x2 свип полосы 1.92 -> 3.84 -> 7.68 -> 15.36 МГц
        for (double rate : cfg_.ofdm_mimo_rates) {
            if (cfg_.profile == "quick" && rate == 7.68e6) continue;
            configure_rate_and_defaults(rate);
            make_streams({0, 1}, {0, 1});

            for (double f : freqs) {
                bool lo = tune_both(f, 0.0, 80);
                for (int ch = 0; ch < 2; ++ch) {
                    usrp_->set_tx_gain(ch == 0 ? 48.0 : 0.0, 0);
                    usrp_->set_tx_gain(ch == 1 ? 48.0 : 0.0, 1);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, 0);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, 1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));

                    const auto* p0 = (ch == 0) ? &ofdm_.tx_buffer() : &ofdm_.zero_buffer();
                    const auto* p1 = (ch == 1) ? &ofdm_.tx_buffer() : &ofdm_.zero_buffer();
                    std::vector<std::vector<std::complex<float>>> rx;
                    auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {0, 1}, {0, 1},
                                            {p0, p1}, OfdmCodec::rx_capture_len(), rx);

                    auto r = base_row("bw_sweep_ofdm", "mimo_single_tx", "MIMO_2x2", "ofdm_qpsk",
                                      f, 0.0, 70, ch, ch, "TX/RX", "RX2");
                    OfdmMetrics m;
                    if (cap.ok) m = ofdm_.analyze(rx[ch], cfg_.clip_threshold);
                    fill_ofdm(r, m, cap, static_cast<size_t>(ch), lo);
                    write_csv_row(csv_, r);

                    if (cap.ok) {
                        std::cout << std::fixed << std::setprecision(1)
                                  << "  MIMO " << rate / 1e6 << " MSPS " << f / 1e6 << " MHz CH" << ch
                                  << " | Pwr=" << m.band_power_dbfs << " dBFS | EVM=" << m.evm_pct
                                  << "% | ACLR=" << m.aclr_db << " dB | Rip=" << m.ripple_db
                                  << " dB (" << m.status << ")\n";
                    } else {
                        std::cout << "  MIMO " << rate / 1e6 << " MSPS " << f / 1e6 << " MHz CH" << ch
                                  << " | ERR: " << cap.err_msg << "\n";
                    }
                }
            }
        }

        // 11B: SISO 1x1 на широких полосах (15.36 и 30.72 МГц — отделяем USB MIMO от аналоговой полосы)
        for (double rate : cfg_.ofdm_siso_rates) {
            if (!cfg_.run_siso_30m && rate > 20e6) continue;
            if (cfg_.profile == "quick" && rate > 20e6) continue;
            configure_rate_and_defaults(rate);

            for (size_t ch = 0; ch < 2; ++ch) {
                make_streams({ch}, {ch});
                for (double f : freqs) {
                    bool lo = tune_both(f, 0.0, 80);
                    usrp_->set_tx_gain(48.0, ch);
                    usrp_->set_rx_gain(cfg_.default_rx_gain, ch);
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));

                    std::vector<std::vector<std::complex<float>>> rx;
                    auto cap = capture_txrx(usrp_, tx_stream_, rx_stream_, {ch}, {ch},
                                            {&ofdm_.tx_buffer()}, OfdmCodec::rx_capture_len(), rx);

                    auto r = base_row("bw_sweep_ofdm", "siso_wideband", "SISO_1x1", "ofdm_qpsk",
                                      f, 0.0, 70, static_cast<int>(ch), static_cast<int>(ch), "TX/RX", "RX2");
                    OfdmMetrics m;
                    if (cap.ok) m = ofdm_.analyze(rx[0], cfg_.clip_threshold);
                    fill_ofdm(r, m, cap, 0, lo);
                    write_csv_row(csv_, r);

                    if (cap.ok) {
                        std::cout << std::fixed << std::setprecision(1)
                                  << "  SISO " << rate / 1e6 << " MSPS " << f / 1e6 << " MHz CH" << ch
                                  << " | Pwr=" << m.band_power_dbfs << " dBFS | EVM=" << m.evm_pct
                                  << "% | ACLR=" << m.aclr_db << " dB (" << m.status << ")\n";
                    } else {
                        std::cout << "  SISO " << rate / 1e6 << " MSPS " << f / 1e6 << " MHz CH" << ch
                                  << " | ERR: " << cap.err_msg << "\n";
                    }
                }
                safe_zero_tx();
            }
        }
        // Возврат базовой скорости
        configure_rate_and_defaults(cfg_.base_sample_rate);
    }

    const SuiteConfig& cfg_;
    std::string serial_;
    int repeat_id_;
    uhd::usrp::multi_usrp::sptr usrp_;
    std::ofstream& csv_;
    const OfdmCodec& ofdm_;

    uhd::tx_streamer::sptr tx_stream_;
    uhd::rx_streamer::sptr rx_stream_;
    double max_tx_gain_ = 89.75;
    double actual_rate_ = 1.92e6;
    double actual_bw_ = 1.92e6;
};

void write_passport(const std::string& path,
                    const SuiteConfig& cfg,
                    const uhd::device_addr_t& dev_info,
                    uhd::usrp::multi_usrp::sptr usrp) {
    std::ofstream f(path);
    if (!f.is_open()) return;
    f << "=== USRP B210 DIAGNOSTIC PASSPORT ===\n";
    f << "Timestamp     : " << now_iso8601() << "\n";
    f << "UHD Version   : " << uhd::get_version_string() << "\n";
    f << "Profile       : " << cfg.profile << "\n";
    f << "Repeats       : " << cfg.repeats << "\n";
    f << "PSU Mode      : " << cfg.psu_mode << "\n";
    f << "Antennas/Note : " << cfg.ant_note << "\n";
    f << "Base Rate Hz  : " << std::fixed << std::setprecision(0) << cfg.base_sample_rate << "\n";
    f << "MCR Hz        : " << cfg.master_clock_rate << "\n";
    f << "Device Found  : " << dev_info.to_string() << "\n\n";

    try {
        f << "--- USRP Pretty Print ---\n" << usrp->get_pp_string() << "\n";
    } catch (const std::exception& e) {
        f << "get_pp_string error: " << e.what() << "\n";
    }
    try {
        f << "--- RX0 Info ---\n";
        auto info = usrp->get_usrp_rx_info(0);
        for (const auto& k : info.keys()) f << "  " << k << " = " << info[k] << "\n";
    } catch (...) {
    }
    try {
        f << "--- Mboard Sensors ---\n";
        for (const auto& s : usrp->get_mboard_sensor_names(0)) {
            f << "  " << s << " = " << usrp->get_mboard_sensor(s, 0).to_pp_string() << "\n";
        }
    } catch (...) {
    }
    f.flush();
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --serial <SN>        Серийный номер B210 (если не указан — автопоиск)\n"
              << "  --out-dir <DIR>      Каталог для CSV и паспорта (по умолчанию './results_v2')\n"
              << "  --profile <full|quick> Режим: full (все 11 тестов) или quick (быстрый контроль)\n"
              << "  --repeats <N>        Число полных циклов с холодным ре-инитом (по умолчанию 2; quick -> 1)\n"
              << "  --psu <ext6v|usb>    Метка питания для таблицы (по умолчанию 'ext6v')\n"
              << "  --ant <TAG>          Метка антенн/заметка, напр. 'lte_std' или 'lte_swapped'\n"
              << "  --rx-gain <dB>       Базовый RX gain (по умолчанию 25.0)\n"
              << "  --base-rate <Hz>     Базовая частота дискретизации (1920000; для USB 2.0 -> 960000)\n"
              << "  --no-siso-30m        Отключить 30.72 МГц в SISO OFDM\n"
              << "  --help               Справка\n";
}

} // namespace

int main(int argc, char* argv[]) {
    SuiteConfig cfg;
    bool repeats_explicit = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--serial" && i + 1 < argc) {
            cfg.serial = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            cfg.out_dir = argv[++i];
        } else if (arg == "--profile" && i + 1 < argc) {
            cfg.profile = argv[++i];
        } else if (arg == "--repeats" && i + 1 < argc) {
            cfg.repeats = std::max(1, std::stoi(argv[++i]));
            repeats_explicit = true;
        } else if (arg == "--psu" && i + 1 < argc) {
            cfg.psu_mode = argv[++i];
        } else if ((arg == "--ant" || arg == "--note") && i + 1 < argc) {
            cfg.ant_note = argv[++i];
        } else if (arg == "--rx-gain" && i + 1 < argc) {
            cfg.default_rx_gain = std::stod(argv[++i]);
        } else if (arg == "--base-rate" && i + 1 < argc) {
            cfg.base_sample_rate = std::stod(argv[++i]);
        } else if (arg == "--no-siso-30m") {
            cfg.run_siso_30m = false;
        } else {
            std::cerr << "Неизвестный аргумент: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.profile == "quick" && !repeats_explicit) {
        cfg.repeats = 1;
    }

    // 1. Поиск устройства
    uhd::device_addr_t hint;
    hint["type"] = "b200";
    if (!cfg.serial.empty()) hint["serial"] = cfg.serial;

    auto devs = uhd::device::find(hint);
    if (devs.empty()) {
        std::cerr << "[ERROR] Платы USRP B210 не найдены.\n";
        return 1;
    }
    if (devs.size() > 1 && cfg.serial.empty()) {
        std::cerr << "[ERROR] Найдено несколько плат. Укажите --serial <SN>:\n";
        for (const auto& d : devs) {
            std::cerr << "  serial=" << d.get("serial", "UNKNOWN")
                      << " product=" << d.get("product", "UNKNOWN") << "\n";
        }
        return 1;
    }

    const uhd::device_addr_t found_dev = devs[0];
    const std::string target_serial = found_dev.get("serial", "UNKNOWN");
    const std::string stamp = now_filename_stamp();

    std::filesystem::create_directories(cfg.out_dir);
    const std::string base_name = "b210_" + target_serial + "_" + stamp + "_" +
                                  sanitize_csv(cfg.psu_mode) + "_" + sanitize_csv(cfg.ant_note);
    const std::string csv_path = (std::filesystem::path(cfg.out_dir) / (base_name + ".csv")).string();
    const std::string passport_path =
        (std::filesystem::path(cfg.out_dir) / (base_name + "_passport.txt")).string();

    std::ofstream csv(csv_path);
    if (!csv.is_open()) {
        std::cerr << "[ERROR] Не удалось создать файл: " << csv_path << "\n";
        return 1;
    }
    write_csv_header(csv);

    std::cout << "[INFO] USRP B210 serial=" << target_serial
              << " | profile=" << cfg.profile
              << " | repeats=" << cfg.repeats
              << " | psu=" << cfg.psu_mode
              << " | ant=" << cfg.ant_note << "\n"
              << "[INFO] CSV      : " << csv_path << "\n"
              << "[INFO] Passport : " << passport_path << "\n";

    const OfdmCodec ofdm;
    auto t_total_start = std::chrono::steady_clock::now();

    uhd::device_addr_t dev_addr;
    dev_addr["type"] = "b200";
    dev_addr["serial"] = target_serial;

    // 2. Цикл прогонов с полным холодным пересозданием multi_usrp между повторами
    for (int rep = 1; rep <= cfg.repeats; ++rep) {
        std::cout << "\n==========================================================\n"
                  << "[INFO] Старт прогона " << rep << " / " << cfg.repeats
                  << " (холодная инициализация UHD)...\n"
                  << "==========================================================\n";
        try {
            auto usrp = uhd::usrp::multi_usrp::make(dev_addr);
            if (usrp->get_tx_num_channels() < 2 || usrp->get_rx_num_channels() < 2) {
                std::cerr << "[ERROR] Требуется 2-канальная B210 (TX="
                          << usrp->get_tx_num_channels() << ", RX="
                          << usrp->get_rx_num_channels() << ").\n";
                return 1;
            }
            if (rep == 1) {
                write_passport(passport_path, cfg, found_dev, usrp);
            }

            {
                BoardDiagRunner runner(cfg, target_serial, rep, usrp, csv, ofdm);
                runner.run_all();
            }
            usrp.reset();
        } catch (const std::exception& e) {
            std::cerr << "[FATAL_REPEAT] Прогон " << rep << " завершился ошибкой: " << e.what() << "\n";
            CsvRow r;
            r.serial = target_serial;
            r.timestamp = now_iso8601();
            r.repeat_id = rep;
            r.psu_mode = cfg.psu_mode;
            r.ant_note = cfg.ant_note;
            r.test_name = "repeat_init";
            r.status = "INIT_ERR";
            r.err_msg = e.what();
            write_csv_row(csv, r);
        }

        if (rep < cfg.repeats) {
            std::cout << "\n[INFO] Пауза 1.5 с перед повторной инициализацией...\n";
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        }
    }

    auto elapsed_s = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::steady_clock::now() - t_total_start)
                         .count();

    std::cout << "\n[DONE] Все прогоны завершены за " << elapsed_s << " с.\n"
              << "       CSV      : " << csv_path << "\n"
              << "       Passport : " << passport_path << "\n";
    return 0;
}