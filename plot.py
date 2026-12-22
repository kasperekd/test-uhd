#!/usr/bin/env python3
"""Оперативная визуализация и экспресс-диагностика прогонов b210_diag_suite."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def pick_gain(sub: pd.DataFrame, preferred=(50.0, 45.0, 60.0, 40.0)) -> float | None:
    if sub.empty or "tx_gain_db" not in sub.columns:
        return None
    avail = sorted(sub["tx_gain_db"].dropna().unique())
    if not avail:
        return None
    for g in preferred:
        for a in avail:
            if abs(a - g) < 0.6:
                return float(a)
    return float(avail[len(avail) // 2])


def load_run_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"serial": str, "psu_mode": str, "ant_note": str})
    df["source_file"] = csv_path.name
    # Уникальный идентификатор прогона (учитывает контрольные прогоны с другими флагами)
    ser = df["serial"].iloc[0] if not df.empty else csv_path.stem
    psu = df["psu_mode"].iloc[0] if "psu_mode" in df.columns and not df.empty else ""
    ant = df["ant_note"].iloc[0] if "ant_note" in df.columns and not df.empty else ""
    tag = f"{ser}"
    if psu and psu != "ext6v":
        tag += f"_{psu}"
    if ant and ant != "lte_std":
        tag += f"_{ant}"
    df["run_tag"] = tag
    return df


def print_console_summary(df_all: pd.DataFrame) -> None:
    print("\n" + "=" * 98)
    print("ОПЕРАТИВНАЯ СВОДКА ПО ПРОГОНАМ (b210_diag_suite)")
    print("=" * 98)
    hdr = (
        f"{'Файл / Тег':<24} {'Rows':>4} {'Err':>3} {'O/U':>5} "
        f"{'CH0-CH1':>8} {'RX2-TXRX(0/1)':>15} {'SISO-MIMO':>10} "
        f"{'Settle':>8} {'RepΔ':>6} {'EVM%':>6}"
    )
    print(hdr)
    print("-" * 98)

    for fname, g in df_all.groupby("source_file", sort=False):
        tag = g["run_tag"].iloc[0][:24]
        n_rows = len(g)
        n_err = int(g["status"].isin(["RX_ERR", "EXP_ERR", "INIT_ERR", "SETUP_ERR"]).sum())
        n_ovf = int(g["rx_overflows"].fillna(0).sum())
        n_unf = int(g["tx_underflows"].fillna(0).sum())

        # 1. Разбаланс CH0 - CH1 по pair_rf_sweep_sym (direct, 1280/1960/2360 MHz)
        pr = g[(g["test_name"] == "pair_rf_sweep_sym") & (g["sub_mode"] == "direct") & (g["status"] == "OK")]
        g_ref = pick_gain(pr, (45.0, 50.0, 60.0))
        ch_diff = np.nan
        if g_ref is not None:
            pr_g = pr[np.isclose(pr["tx_gain_db"], g_ref) & (pr["rf_freq_hz"] <= 2.6e9)]
            p0 = pr_g[pr_g["rx_ch"] == 0]["rx_power_dbfs"].median()
            p1 = pr_g[pr_g["rx_ch"] == 1]["rx_power_dbfs"].median()
            ch_diff = p0 - p1

        # 2. Дельта антенного ключа RX2 - TX/RX для RX0 и RX1
        sw = g[(g["test_name"] == "antenna_switch_matrix") & (g["status"] == "OK")]
        sw_d = []
        for rch in (0, 1):
            s_ch = sw[sw["rx_ch"] == rch]
            p_rx2 = s_ch[s_ch["rx_ant"] == "RX2"]["rx_power_dbfs"].median()
            p_txrx = s_ch[s_ch["rx_ant"] == "TX/RX"]["rx_power_dbfs"].median()
            sw_d.append(p_rx2 - p_txrx)
        sw_str = f"{sw_d[0]:+5.1f}/{sw_d[1]:+5.1f}" if not (np.isnan(sw_d[0]) and np.isnan(sw_d[1])) else "   n/a"

        # 3. SISO - MIMO
        sm = g[(g["test_name"] == "siso_vs_mimo") & (g["status"] == "OK")]
        sm_g = pick_gain(sm, (50.0, 35.0))
        sm_diff = np.nan
        if sm_g is not None:
            sm_s = sm[np.isclose(sm["tx_gain_db"], sm_g)]
            p_siso = sm_s[sm_s["sub_mode"] == "siso_1r1t"]["rx_power_dbfs"].median()
            p_mimo = sm_s[sm_s["sub_mode"] == "mimo_2r2t_single_tx"]["rx_power_dbfs"].median()
            sm_diff = p_siso - p_mimo

        # 4. Дрейф settling_time: max |P(1500ms) - P(20ms)|
        st = g[(g["test_name"] == "settling_time") & (g["sub_mode"].str.startswith("jump_to_")) & (g["status"] == "OK")]
        settle_drift = np.nan
        if not st.empty:
            drifts = []
            for (_, _), sg in st.groupby(["sub_mode", "rx_ch"]):
                sg = sg.sort_values("settle_ms")
                if len(sg) >= 2:
                    drifts.append(sg["rx_power_dbfs"].iloc[-1] - sg["rx_power_dbfs"].iloc[0])
            if drifts:
                settle_drift = float(max(drifts, key=abs))

        # 5. Повторяемость между repeat 1 и repeat 2 (медиана модуля разности)
        rep_diff = np.nan
        if g["repeat_id"].nunique() >= 2:
            m2 = g[(g["test_name"] == "matrix_2x2_split") & (g["status"] == "OK")]
            if not m2.empty:
                piv = m2.pivot_table(
                    index=["rf_freq_hz", "rx_ch", "tx_gain_db"],
                    columns="repeat_id",
                    values="rx_power_dbfs",
                )
                if piv.shape[1] >= 2:
                    rep_diff = float((piv.iloc[:, 0] - piv.iloc[:, 1]).abs().median())

        # 6. Медианный OFDM EVM (%) на полосах <= 7.68 МГц
        ofdm = g[(g["test_name"] == "bw_sweep_ofdm") & (g["status"] == "OK") & (g["sample_rate_hz"] <= 8e6)]
        evm_med = float(ofdm["evm_pct"].median()) if not ofdm.empty else np.nan

        def fmt(v, w, sign=False):
            if pd.isna(v):
                return f"{'n/a':>{w}}"
            return f"{v:+{w}.1f}" if sign else f"{v:{w}.1f}"

        print(
            f"{tag:<24} {n_rows:>4d} {n_err:>3d} {f'{n_ovf}/{n_unf}':>5} "
            f"{fmt(ch_diff, 8, True)} {sw_str:>15} {fmt(sm_diff, 10, True)} "
            f"{fmt(settle_drift, 8, True)} {fmt(rep_diff, 6)} {fmt(evm_med, 6)}"
        )

        # Автоподсказки для немедленных действий в лаборатории
        hints = []
        if n_err > 0:
            hints.append(f"ошибки захвата ({n_err}) — проверь USB 3.0")
        if not np.isnan(sw_d[0]) and sw_d[0] < -10.0:
            hints.append(f"RX0: RX2 хуже TX/RX на {-sw_d[0]:.1f} дБ (ключ/разъём RX2)")
        if not np.isnan(sw_d[1]) and sw_d[1] < -10.0:
            hints.append(f"RX1: RX2 хуже TX/RX на {-sw_d[1]:.1f} дБ (ключ/разъём RX2)")
        if not np.isnan(settle_drift) and abs(settle_drift) > 3.0:
            hints.append(f"дрейф после скачка частоты {settle_drift:+.1f} дБ")
        if not np.isnan(sm_diff) and abs(sm_diff) > 3.0:
            hints.append(f"расхождение SISO vs MIMO ({sm_diff:+.1f} дБ) — проверь питание")
        if not np.isnan(rep_diff) and rep_diff > 3.0:
            hints.append(f"плавает между повторами ({rep_diff:.1f} дБ)")
        if hints:
            print("   -> [!] " + " | ".join(hints))

    print("=" * 98)


def plot_single_board(df: pd.DataFrame, out_path: Path, show: bool = False) -> None:
    import matplotlib.pyplot as plt

    tag = df["run_tag"].iloc[0]
    serial = df["serial"].iloc[0]
    reps = sorted(df["repeat_id"].dropna().unique())
    c0, c1 = "#1D4ED8", "#EA580C"

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    fig.suptitle(
        f"Экспресс-диагностика B210: {tag}  (SN={serial}, повторов: {len(reps)}, строк: {len(df)})",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Симметричный частотный проход (pair_rf_sweep_sym, direct) + пассивный шум
    ax = axes[0, 0]
    pr = df[(df["test_name"] == "pair_rf_sweep_sym") & (df["sub_mode"] == "direct")]
    g_ref = pick_gain(pr, (45.0, 50.0, 60.0))
    if g_ref is not None:
        sub = pr[np.isclose(pr["tx_gain_db"], g_ref)]
        for ch, col in [(0, c0), (1, c1)]:
            for rep in reps:
                d = sub[(sub["rx_ch"] == ch) & (sub["repeat_id"] == rep)].sort_values("rf_freq_hz")
                if not d.empty:
                    lbl = f"CH{ch} (rep {int(rep)})" if len(reps) <= 2 else (f"CH{ch}" if rep == reps[0] else None)
                    ls = "-" if rep == reps[0] else "--"
                    ax.plot(d["rf_freq_hz"] / 1e6, d["rx_power_dbfs"], ls, marker="o", ms=4.5, color=col, label=lbl)
    ns = df[df["test_name"] == "rx_noise_scan"]
    if not ns.empty:
        nf = ns.groupby("rf_freq_hz")["noise_floor_dbfs"].median().sort_index()
        ax.plot(nf.index / 1e6, nf.values, ":", color="#64748B", lw=1.4, label="Шум (RX-only)")
    ax.set_title(f"1. Симметричная АЧХ CH0 vs CH1 (TX={g_ref or 0:.0f} дБ)")
    ax.set_xlabel("Частота, МГц")
    ax.set_ylabel("RX power, дBFS")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.5)

    # 2. Тест ВЧ-ключа и 4 разъёмов (antenna_switch_matrix: RX2 vs TX/RX)
    ax = axes[0, 1]
    sw = df[df["test_name"] == "antenna_switch_matrix"]
    if not sw.empty:
        freqs = sorted(sw["rf_freq_hz"].dropna().unique())
        labels, rx2_vals, txrx_vals = [], [], []
        for f in freqs:
            for rch in (0, 1):
                s_sub = sw[(sw["rf_freq_hz"] == f) & (sw["rx_ch"] == rch)]
                labels.append(f"{f/1e6:.0f}M\n→RX{rch}")
                rx2_vals.append(s_sub[s_sub["rx_ant"] == "RX2"]["rx_power_dbfs"].median())
                txrx_vals.append(s_sub[s_sub["rx_ant"] == "TX/RX"]["rx_power_dbfs"].median())
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, rx2_vals, width=w, color="#2563EB", label="Приём на RX2")
        ax.bar(x + w / 2, txrx_vals, width=w, color="#16A34A", label="Приём на TX/RX")
        for i, (v1, v2) in enumerate(zip(rx2_vals, txrx_vals)):
            if not (pd.isna(v1) or pd.isna(v2)):
                top = max(v1, v2)
                ax.text(i, top + 1.5, f"Δ={v1-v2:+.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(min(-95, np.nanmin(rx2_vals + txrx_vals) - 8), 5)
    ax.set_title("2. ВЧ-ключ (RX2 vs TX/RX, перекрёст 1R1T)")
    ax.set_ylabel("RX power, дBFS")
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(fontsize=8)

    # 3. SISO vs MIMO (проверка 1-канального режима и питания)
    ax = axes[0, 2]
    sm = df[df["test_name"] == "siso_vs_mimo"]
    sm_g = pick_gain(sm, (50.0, 35.0))
    if sm_g is not None:
        sm_s = sm[np.isclose(sm["tx_gain_db"], sm_g)]
        freqs = sorted(sm_s["rf_freq_hz"].dropna().unique())
        labels, v_siso, v_mimo = [], [], []
        for f in freqs:
            for ch in (0, 1):
                s_c = sm_s[(sm_s["rf_freq_hz"] == f) & (sm_s["rx_ch"] == ch)]
                labels.append(f"{f/1e6:.0f}M\nCH{ch}")
                v_siso.append(s_c[s_c["sub_mode"] == "siso_1r1t"]["rx_power_dbfs"].median())
                v_mimo.append(s_c[s_c["sub_mode"] == "mimo_2r2t_single_tx"]["rx_power_dbfs"].median())
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, v_siso, width=w, color="#7C3AED", label="SISO (1R1T)")
        ax.bar(x + w / 2, v_mimo, width=w, color="#0D9488", label="MIMO (2R2T)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(min(-90, np.nanmin(v_siso + v_mimo) - 8), 5)
    ax.set_title(f"3. SISO vs MIMO (TX={sm_g or 0:.0f} дБ)")
    ax.set_ylabel("RX power, дBFS")
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(fontsize=8)

    # 4. Задержки установления после скачка частоты (settling_time)
    ax = axes[1, 0]
    st = df[(df["test_name"] == "settling_time") & (df["sub_mode"].str.startswith("jump_to_"))]
    if not st.empty:
        for sub_m, ls in [("jump_to_3120M", "-"), ("jump_to_1280M", "--")]:
            for ch, col in [(0, c0), (1, c1)]:
                d = st[(st["sub_mode"] == sub_m) & (st["rx_ch"] == ch)].groupby("settle_ms")["rx_power_dbfs"].median()
                if not d.empty:
                    lbl = f"{sub_m.replace('jump_to_', '→')} CH{ch}"
                    ax.plot(d.index, d.values, ls, marker="s", ms=4.5, color=col, label=lbl)
    ax.set_title("4. Установление после скачка (20…1500 мс)")
    ax.set_xlabel("Задержка после перестройки, мс")
    ax.set_ylabel("RX power, дBFS")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.5)

    # 5. Линейность TX / RX gain и тест компрессии (2360 МГц)
    ax = axes[1, 1]
    m2 = df[(df["test_name"] == "matrix_2x2_split") & (np.isclose(df["rf_freq_hz"], 2360e6))]
    rxg = df[(df["test_name"] == "rx_gain_sweep") & (np.isclose(df["rf_freq_hz"], 2360e6))]
    txh = df[(df["test_name"] == "tx_high_power") & (np.isclose(df["rf_freq_hz"], 2360e6))]
    for ch, col in [(0, c0), (1, c1)]:
        d_tx = m2[m2["rx_ch"] == ch].groupby("tx_gain_db")["rx_power_dbfs"].median()
        if not d_tx.empty:
            ax.plot(d_tx.index, d_tx.values, "-", marker="o", ms=4, color=col, label=f"TX sweep CH{ch}")
        d_rx = rxg[rxg["rx_ch"] == ch].groupby("rx_gain_db")["rx_power_dbfs"].median()
        if not d_rx.empty:
            ax.plot(d_rx.index, d_rx.values, ":", marker="^", ms=4, color=col, label=f"RX sweep CH{ch}")
        d_hi = txh[txh["rx_ch"] == ch].groupby("tx_gain_db")["rx_power_dbfs"].median()
        if not d_hi.empty:
            ax.plot(d_hi.index, d_hi.values, "--", marker="D", ms=4, color=col, label=f"TX high(RX10) CH{ch}")
    ax.set_title("5. Линейность TX/RX и компрессия (2360 МГц)")
    ax.set_xlabel("Усиление (TX или RX), дБ")
    ax.set_ylabel("RX power, дBFS")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7, ncol=2)

    # 6. Широкополосный QPSK-OFDM (EVM % по ширине полосы)
    ax = axes[1, 2]
    ofdm = df[df["test_name"] == "bw_sweep_ofdm"]
    if not ofdm.empty:
        for smode, ls, mk in [("MIMO_2x2", "-", "o"), ("SISO_1x1", "--", "s")]:
            for ch, col in [(0, c0), (1, c1)]:
                d = (
                    ofdm[(ofdm["stream_mode"] == smode) & (ofdm["rx_ch"] == ch) & (ofdm["status"] == "OK")]
                    .groupby("sample_rate_hz")["evm_pct"]
                    .median()
                    .sort_index()
                )
                if not d.empty:
                    ax.plot(d.index / 1e6, d.values, ls, marker=mk, ms=5, color=col, label=f"{smode[:4]} CH{ch}")
        # Отметим точки с ошибкой захвата (NO_SYNC / RX_ERR)
        errs = ofdm[ofdm["status"] != "OK"]
        if not errs.empty:
            ax.text(
                0.02, 0.96, f"Сбои/NO_SYNC: {len(errs)} из {len(ofdm)}",
                transform=ax.transAxes, va="top", fontsize=8, color="#DC2626",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
            )
    ax.set_title("6. Широкополосный QPSK-OFDM (EVM %)")
    ax.set_xlabel("Полоса / Sample Rate, МГц")
    ax.set_ylabel("EVM, % (ниже = лучше)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"[OK] Карточка платы сохранена: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_batch_comparison(df_all: pd.DataFrame, out_path: Path, ref_serial: str | None, show: bool = False) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    runs = list(dict.fromkeys(df_all["run_tag"].tolist()))
    if len(runs) < 2:
        return

    # Выбор эталонного прогона (по --ref или с максимальной суммарной мощностью CH0+CH1)
    pr_all = df_all[(df_all["test_name"] == "pair_rf_sweep_sym") & (df_all["sub_mode"] == "direct")]
    g_pr = pick_gain(pr_all, (45.0, 50.0, 60.0))

    ref_tag = None
    if ref_serial:
        for r in runs:
            if ref_serial in r:
                ref_tag = r
                break
    if ref_tag is None and g_pr is not None:
        scores = (
            pr_all[np.isclose(pr_all["tx_gain_db"], g_pr)]
            .groupby("run_tag")["rx_power_dbfs"]
            .median()
        )
        if not scores.empty:
            ref_tag = str(scores.idxmax())
    if ref_tag is None:
        ref_tag = runs[0]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
    fig.suptitle(f"Сравнение партии USRP B210 (прогонов: {len(runs)}, эталон: {ref_tag})", fontsize=13, fontweight="bold")

    # 1. Тепловая карта отклонений по ключевым частотам (CH0 и CH1, pair_rf_sweep_sym)
    ax = axes[0, 0]
    key_freqs = [950e6, 1280e6, 1960e6, 2360e6, 2580e6, 3120e6]
    cols_spec = [(0, f) for f in key_freqs] + [(1, f) for f in key_freqs]
    mat = np.full((len(runs), len(cols_spec)), np.nan)
    if g_pr is not None:
        sub = pr_all[np.isclose(pr_all["tx_gain_db"], g_pr)]
        piv = sub.pivot_table(index="run_tag", columns=["rx_ch", "rf_freq_hz"], values="rx_power_dbfs", aggfunc="median")
        for i, r in enumerate(runs):
            for j, (ch, f) in enumerate(cols_spec):
                if r in piv.index and (ch, f) in piv.columns and ref_tag in piv.index:
                    mat[i, j] = piv.loc[r, (ch, f)] - piv.loc[ref_tag, (ch, f)]
    norm = mcolors.TwoSlopeNorm(vmin=-45, vcenter=-5, vmax=6)
    im = ax.imshow(mat, cmap="RdYlGn", norm=norm, aspect="auto")
    ax.set_xticks(range(len(cols_spec)))
    ax.set_xticklabels([f"C{ch}\n{f/1e6:.0f}" for ch, f in cols_spec], fontsize=7.5)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels(runs, fontsize=8)
    ax.axvline(len(key_freqs) - 0.5, color="black", lw=1.6)
    for i in range(len(runs)):
        for j in range(len(cols_spec)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v < -28 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Δ к эталону, дБ")
    ax.set_title("1. Отклонение от эталона (pair_rf_sweep_sym, дБ)")

    # 2. Локализация дефектного порта по матрице 2x2 на 2360 МГц
    ax = axes[0, 1]
    m2 = df_all[(df_all["test_name"] == "matrix_2x2_split") & (np.isclose(df_all["rf_freq_hz"], 2360e6))]
    g_m2 = pick_gain(m2, (50.0, 45.0, 60.0))
    if g_m2 is not None:
        sub = m2[np.isclose(m2["tx_gain_db"], g_m2)]
        p_sig = sub.pivot_table(index="run_tag", columns="rx_ch", values="rx_power_dbfs", aggfunc="median")
        p_xt = sub.pivot_table(index="run_tag", columns="rx_ch", values="crosstalk_dbfs", aggfunc="median")
        if ref_tag in p_sig.index and 0 in p_sig.columns and 1 in p_sig.columns:
            for r in runs:
                if r not in p_sig.index or r not in p_xt.index:
                    continue
                d00 = p_sig.loc[r, 0] - p_sig.loc[ref_tag, 0]
                d10 = p_xt.loc[r, 0] - p_xt.loc[ref_tag, 0]
                d01 = p_xt.loc[r, 1] - p_xt.loc[ref_tag, 1]
                d11 = p_sig.loc[r, 1] - p_sig.loc[ref_tag, 1]
                tx_d = 0.5 * ((d00 - d10) + (d01 - d11))
                rx_d = 0.5 * ((d00 - d01) + (d10 - d11))
                col = "#16A34A" if (abs(tx_d) < 4 and abs(rx_d) < 4) else "#DC2626"
                ax.scatter(tx_d, rx_d, s=70, color=col, edgecolors="black", zorder=4)
                ax.annotate(r[-10:], (tx_d, rx_d), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_title("2. Локализация порта 2×2 (2360 МГц)")
    ax.set_xlabel("ΔTX0 − ΔTX1, дБ  [←TX0 | TX1→]")
    ax.set_ylabel("ΔRX0 − ΔRX1, дБ  [↓RX0 | RX1↑]")
    ax.grid(True, alpha=0.35)

    # 3. Дельта ВЧ-ключа (RX2 - TX/RX) по всей партии
    ax = axes[1, 0]
    sw = df_all[(df_all["test_name"] == "antenna_switch_matrix") & (df_all["status"] == "OK")]
    if not sw.empty:
        d_ch0, d_ch1 = [], []
        for r in runs:
            sr = sw[sw["run_tag"] == r]
            for ch, arr in [(0, d_ch0), (1, d_ch1)]:
                sc = sr[sr["rx_ch"] == ch]
                arr.append(sc[sc["rx_ant"] == "RX2"]["rx_power_dbfs"].median() -
                           sc[sc["rx_ant"] == "TX/RX"]["rx_power_dbfs"].median())
        y = np.arange(len(runs))
        h = 0.36
        ax.barh(y - h / 2, d_ch0, height=h, color="#1D4ED8", label="RX0 (RX2 − TX/RX)")
        ax.barh(y + h / 2, d_ch1, height=h, color="#EA580C", label="RX1 (RX2 − TX/RX)")
        ax.axvline(0, color="black", lw=0.9)
        ax.axvline(-10, color="#DC2626", lw=0.9, ls="--", label="Порог дефекта RX2 (−10 дБ)")
        ax.set_yticks(y)
        ax.set_yticklabels(runs, fontsize=8)
        ax.invert_yaxis()
    ax.set_title("3. Диагностика входа RX2 vs TX/RX (отрицат. = слаб RX2)")
    ax.set_xlabel("RX2 − TX/RX, дБ")
    ax.grid(True, axis="x", alpha=0.35)
    ax.legend(fontsize=7.5)

    # 4. Медианный OFDM EVM (%) по платам и каналам (полосы <= 7.68 МГц)
    ax = axes[1, 1]
    ofdm = df_all[(df_all["test_name"] == "bw_sweep_ofdm") & (df_all["status"] == "OK") & (df_all["sample_rate_hz"] <= 8e6)]
    if not ofdm.empty:
        e0 = [ofdm[(ofdm["run_tag"] == r) & (ofdm["rx_ch"] == 0)]["evm_pct"].median() for r in runs]
        e1 = [ofdm[(ofdm["run_tag"] == r) & (ofdm["rx_ch"] == 1)]["evm_pct"].median() for r in runs]
        y = np.arange(len(runs))
        h = 0.36
        ax.barh(y - h / 2, e0, height=h, color="#1D4ED8", label="CH0 EVM %")
        ax.barh(y + h / 2, e1, height=h, color="#EA580C", label="CH1 EVM %")
        ax.set_yticks(y)
        ax.set_yticklabels(runs, fontsize=8)
        ax.invert_yaxis()
    ax.set_title("4. Широкополосный OFDM: медианный EVM % (≤ 7.68 МГц)")
    ax.set_xlabel("EVM, % (ниже = лучше)")
    ax.grid(True, axis="x", alpha=0.35)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"[OK] Сводка по партии сохранена: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Оперативный разбор CSV от b210_diag_suite")
    parser.add_argument("target", type=Path, help="Один CSV-файл или папка с b210_*.csv")
    parser.add_argument("--ref", type=str, default=None, help="Серийник эталонной платы (напр. 000000038)")
    parser.add_argument("--latest", action="store_true", help="Построить детальную карточку только для последнего CSV")
    parser.add_argument("--all-cards", action="store_true", help="Построить детальные карточки для всех CSV в папке")
    parser.add_argument("--show", action="store_true", help="Открыть графики в окне")
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")

    if args.target.is_file():
        files = [args.target]
        out_dir = args.target.parent
    else:
        files = sorted(args.target.glob("b210_*.csv"), key=lambda p: p.stat().st_mtime)
        out_dir = args.target

    if not files:
        raise SystemExit(f"[ERROR] Файлы b210_*.csv не найдены в {args.target}")

    dfs = [load_run_df(f) for f in files]
    df_all = pd.concat(dfs, ignore_index=True)

    print_console_summary(df_all)

    if args.target.is_file() or args.latest:
        last_path, last_df = files[-1], dfs[-1]
        plot_single_board(last_df, out_dir / f"{last_path.stem}_quickcheck.png", show=args.show)
    elif args.all_cards:
        for f, d in zip(files, dfs):
            plot_single_board(d, out_dir / f"{f.stem}_quickcheck.png", show=False)

    if len(files) >= 2:
        plot_batch_comparison(df_all, out_dir / "batch_v2_summary.png", ref_serial=args.ref, show=args.show)


if __name__ == "__main__":
    main()