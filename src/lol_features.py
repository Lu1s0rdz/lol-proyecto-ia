"""Funciones compartidas por 04_clustering.py y 05_comparacion_algoritmos.py (features por jugador-partida)."""
import numpy as np
import pandas as pd

RANDOM_STATE = 42
ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
ETIQ = {"TOP": "Top", "JUNGLE": "Jungle", "MIDDLE": "Mid", "BOTTOM": "Bot", "UTILITY": "Sup"}   # solo para gráficas y tablas de reporte
FEATURES = ["GoldPerMin", "kills_min", "deaths_min", "assists_min", "cs_min", "vision_min",
            "dmg_dealt_min", "dmg_taken_min", "turret_takedowns_min", "kill_participation"]
PROHIBIDAS = {"Win", "GameDuration", "RankFk", "SummonerFk"} | {f"item{i}" for i in range(1, 7)}
assert not PROHIBIDAS & set(FEATURES)


def cargar(proc):
    """Lee players_clean y matches_clean, excluye PosibleAFK y construye las features."""
    p = pd.read_parquet(proc / "players_clean.parquet")
    m = pd.read_parquet(proc / "matches_clean.parquet", columns=["MatchId", "BlueKills", "RedKills"])
    p = p.merge(m, left_on="MatchFk", right_on="MatchId", how="left", validate="m:1")
    assert p.BlueKills.notna().all()
    n_total = len(p)
    p = p[~p.PosibleAFK].copy()
    minutos = p.GameDuration / 60
    p["kills_min"] = p.kills / minutos
    p["deaths_min"] = p.deaths / minutos
    p["assists_min"] = p.assists / minutos
    p["cs_min"] = p.MinionsKilled / minutos
    p["vision_min"] = p.visionScore / minutos
    p["dmg_dealt_min"] = p.DmgDealt / minutos
    p["dmg_taken_min"] = p.DmgTaken / minutos
    p["turret_takedowns_min"] = p.TurretDmgDealt / minutos   # TurretDmgDealt es un conteo de torres (verificado)
    p["team_kills"] = np.where(p.Side == "Blue", p.BlueKills, p.RedKills)
    n_tk0 = int((p.team_kills == 0).sum())
    kp = ((p.kills + p.assists) / p.team_kills.replace(0, np.nan)).fillna(0.0)   # regla 1: team_kills == 0 -> 0
    n_clip = int(((kp < 0) | (kp > 1)).sum())
    p["kill_participation"] = kp.clip(0, 1)                                       # regla 2: salvaguarda
    assert p[FEATURES].notna().all().all() and np.isfinite(p[FEATURES].to_numpy()).all()
    info = {"filas_total": n_total, "filas_sin_afk": len(p), "team_kills_cero": n_tk0, "kp_recortadas": n_clip}
    return p, info


def seleccionar_features(p, umbral=0.85):
    """Descarta, por rol y solo con train, la variable más redundante de cada par con |r| > umbral."""
    feats_rol, descartes, corr_rol = {}, [], {}
    for rol in ROLES:
        tr = p[(p.Lane == rol) & (p.split_jugador == "train")]
        corr_rol[rol] = tr[FEATURES].corr()
        feats = list(FEATURES)
        while True:
            cm = np.abs(tr[feats].corr().to_numpy()).copy()
            np.fill_diagonal(cm, 0)
            mx = cm.max()
            if mx <= umbral:
                break
            i, j = np.unravel_index(cm.argmax(), cm.shape)
            quitar = feats[i] if cm[i].mean() >= cm[j].mean() else feats[j]
            descartes.append({"rol": rol, "par": f"{feats[i]} ~ {feats[j]}", "r_abs": round(float(mx), 3), "descartada": quitar})
            feats.remove(quitar)
        feats_rol[rol] = feats
    return feats_rol, pd.DataFrame(descartes, columns=["rol", "par", "r_abs", "descartada"]), corr_rol
