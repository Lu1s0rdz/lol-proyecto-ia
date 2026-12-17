# %% [markdown]
# # 04 · Clustering por rol (K-Means) — Hito 2 ajustado: k = 3 baseline, k = 4 sensibilidad
# Unidad principal: jugador-partida (`SummonerMatchId`), sin `PosibleAFK`, un modelo por `Lane`.
# El scaler y K-Means se ajustan con `split_jugador == "train"` y se evalúan en `split_jugador == "test"` (jugadores nuevos).
#
# **Motivo de usar k = 3 y no k = 2:** con k = 2 todos los roles separan solamente rendimiento bueno contra malo
# (un cluster con todas las métricas altas y otro con todas bajas), aunque k = 2 tenga la mayor silueta.
# Con k = 3 y k = 4 aparecen estilos de juego. Por eso k = 3 es el baseline y k = 4 el análisis de sensibilidad.

# %%
import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

SRC = Path(os.environ.get("LOL_SRC", Path(__file__).parent if "__file__" in globals() else Path.cwd()))
sys.path.insert(0, str(SRC))
from lol_features import ROLES, ETIQ, FEATURES, RANDOM_STATE, cargar, seleccionar_features

K_RANGO = range(2, 7)
K_BASE, K_SENS = 3, 4
MUESTRA_SIL = 10_000          # muestra fija para la silueta
UMBRAL_CORR = 0.85
MIN_PARTIDAS_CUENTA = 10      # mínimo de partidas por cuenta y rol para medir consistencia

try:
    RAIZ = next(q for q in [Path.cwd(), *Path.cwd().parents] if (q / "data").is_dir())
except StopIteration:
    RAIZ = Path.cwd()
PROC = Path(os.environ.get("LOL_PROC", RAIZ / "data" / "processed"))
OUT = Path(os.environ.get("LOL_OUT", RAIZ / "hito2_salida"))
(OUT / "figures").mkdir(parents=True, exist_ok=True)

def guardar(fig, nombre):
    fig.savefig(OUT / "figures" / f"{nombre}.png", dpi=150, bbox_inches="tight")
    if "get_ipython" in globals():
        plt.show()
    plt.close(fig)

# %% [markdown]
# ## 1. Datos y features
# No se usan como features: `Win`, `GameDuration` crudo, `item1`–`item6`, rango ni `SummonerFk`.

# %%
p, info = cargar(PROC)
print(f"filas: {info['filas_total']:,} -> {info['filas_sin_afk']:,} sin PosibleAFK")
print(f"kill_participation: team_kills==0 -> {info['team_kills_cero']} filas imputadas a 0 | recortadas: {info['kp_recortadas']}")
print(p.groupby("Lane").size().to_dict(), "| train/test:", p.split_jugador.value_counts().to_dict())

# %% [markdown]
# ## 2. Correlaciones y descarte (|r| > 0.85, solo train)

# %%
feats_rol, descartes_df, corr_rol = seleccionar_features(p, UMBRAL_CORR)
for rol in ROLES:
    c = corr_rol[rol].abs().where(~np.eye(len(FEATURES), dtype=bool)).stack().sort_values(ascending=False)
    print(f"{ETIQ[rol]:<7} max |r| = {c.iloc[0]:.3f} ({c.index[0][0]} ~ {c.index[0][1]}) | features usadas: {len(feats_rol[rol])}")
print(descartes_df.to_string(index=False) if len(descartes_df) else f"Ninguna variable con |r| > {UMBRAL_CORR}")

fig, axs = plt.subplots(2, 3, figsize=(17, 10))
for ax, rol in zip(axs.ravel(), ROLES):
    c = corr_rol[rol]
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
    for a in range(len(FEATURES)):
        for b in range(len(FEATURES)):
            ax.text(b, a, f"{c.iat[a, b]:.1f}", ha="center", va="center", fontsize=6)
    ax.set_title(f"{ETIQ[rol]} · correlación (train)")
axs.ravel()[-1].axis("off")
fig.colorbar(im, ax=axs.ravel()[-1], fraction=0.5)
guardar(fig, "corr_por_rol")

# %% [markdown]
# ## 3. K-Means por rol, k = 2..6 (diagnóstico) con k = 3 y k = 4 como modelos principales

# %%
filas, asign, modelos = [], [], {}
rng = np.random.RandomState(RANDOM_STATE)
for rol in ROLES:
    d = p[p.Lane == rol]
    tr, te = d[d.split_jugador == "train"], d[d.split_jugador == "test"]
    feats = feats_rol[rol]
    sc = StandardScaler().fit(tr[feats])
    Xtr, Xte = sc.transform(tr[feats]), sc.transform(te[feats])
    i_tr = rng.choice(len(Xtr), min(MUESTRA_SIL, len(Xtr)), replace=False)
    i_te = rng.choice(len(Xte), min(MUESTRA_SIL, len(Xte)), replace=False)
    a = pd.DataFrame({"SummonerMatchId": np.concatenate([tr.SummonerMatchId.to_numpy(), te.SummonerMatchId.to_numpy()]),
                      "Lane": rol, "split_jugador": ["train"] * len(tr) + ["test"] * len(te)})
    for k in K_RANGO:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xtr)
        lab_tr, lab_te = km.labels_, km.predict(Xte)
        km2 = KMeans(n_clusters=k, n_init=10, random_state=7).fit(Xtr)
        filas.append({
            "rol": rol, "etiqueta": ETIQ[rol], "k": k, "n_train": len(Xtr), "n_test": len(Xte),
            "inercia": km.inertia_,
            "silueta_train": silhouette_score(Xtr[i_tr], lab_tr[i_tr]),
            "silueta_test": silhouette_score(Xte[i_te], lab_te[i_te]),
            "min_cluster_pct_train": np.bincount(lab_tr).min() / len(lab_tr) * 100,
            "ari_otra_semilla": adjusted_rand_score(lab_tr, km2.labels_),
        })
        a[f"cluster_k{k}"] = np.concatenate([lab_tr, lab_te])
        modelos[(rol, k)] = (km, sc, feats)
    asign.append(a)

met = pd.DataFrame(filas)
met["mejora_inercia_pct"] = met.groupby("rol").inercia.transform(lambda s: -s.pct_change() * 100)
k_mayor_silueta = met.loc[met.groupby("rol").silueta_train.idxmax()].set_index("rol").k.to_dict()
pd.set_option("display.width", 220)
print(met.round(3).to_string(index=False))
print("k con mayor silueta (train), solo informativo:", k_mayor_silueta, "-> k elegido:", {r: K_BASE for r in ROLES})

# %% [markdown]
# ## 4. Codo y silueta

# %%
fig, axs = plt.subplots(1, 5, figsize=(20, 3.6))
for ax, rol in zip(axs, ROLES):
    s = met[met.rol == rol]
    ax.plot(s.k, s.inercia, marker="o", color="#257de0")
    ax.axvline(K_BASE, color="#f47230", linestyle="--", linewidth=1)
    ax.set_title(f"{ETIQ[rol]} · codo"); ax.set_xlabel("k"); ax.set_xticks(list(K_RANGO))
axs[0].set_ylabel("inercia (train)")
guardar(fig, "codo_por_rol")

fig, axs = plt.subplots(1, 5, figsize=(20, 3.6), sharey=True)
for ax, rol in zip(axs, ROLES):
    s = met[met.rol == rol]
    ax.plot(s.k, s.silueta_train, marker="o", label="train (muestra)", color="#257de0")
    ax.plot(s.k, s.silueta_test, marker="s", label="test (muestra)", color="#f47230")
    ax.axvline(K_BASE, color="#999999", linestyle="--", linewidth=1)
    ax.set_title(f"{ETIQ[rol]} · silueta"); ax.set_xlabel("k"); ax.set_xticks(list(K_RANGO))
axs[0].set_ylabel("coeficiente de silueta"); axs[0].legend()
guardar(fig, "silueta_por_rol")

# %% [markdown]
# ## 5. Perfil de los clusters (centroides en z-score) para k = 3 y k = 4

# %%
perfiles = {}
for k in (K_BASE, K_SENS):
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    for ax, rol in zip(axs.ravel(), ROLES):
        km, sc, feats = modelos[(rol, k)]
        cen = pd.DataFrame(km.cluster_centers_, columns=feats)
        cen.index = [f"C{i}" for i in range(k)]
        cen["pct_train"] = np.bincount(km.labels_) / len(km.labels_) * 100
        perfiles[(rol, k)] = cen
        z = cen.drop(columns="pct_train")
        im = ax.imshow(z, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
        ax.set_xticks(range(len(feats)), feats, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(k), [f"C{i} ({cen.pct_train.iloc[i]:.0f}%)" for i in range(k)])
        for a_ in range(k):
            for b_ in range(len(feats)):
                ax.text(b_, a_, f"{z.iat[a_, b_]:.1f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{ETIQ[rol]} · k={k} (z-score)")
    axs.ravel()[-1].axis("off")
    fig.colorbar(im, ax=axs.ravel()[-1], fraction=0.5)
    guardar(fig, f"perfil_centroides_k{k}")

# %% [markdown]
# ## 6. Consistencia por cuenta (`SummonerFk`) frente a un baseline aleatorio
# Para cada cuenta y rol con al menos 10 partidas se mide qué proporción de sus partidas cae en su cluster dominante.
# El baseline baraja las etiquetas dentro del rol (misma distribución de clusters, sin relación con la cuenta).

# %%
asg = pd.concat(asign, ignore_index=True).merge(p[["SummonerMatchId", "SummonerFk"]], on="SummonerMatchId")

def dominante(df, c):
    return df.groupby("SummonerFk")[c].agg(lambda s: s.value_counts(normalize=True).iloc[0])

cons = []
for k in (K_BASE, K_SENS):
    rs = np.random.RandomState(RANDOM_STATE)
    for rol in ROLES:
        d = asg[asg.Lane == rol][["SummonerFk", f"cluster_k{k}"]].rename(columns={f"cluster_k{k}": "c"})
        d["c_azar"] = rs.permutation(d.c.to_numpy())
        n = d.groupby("SummonerFk").size()
        ok = n[n >= MIN_PARTIDAS_CUENTA].index
        d = d[d.SummonerFk.isin(ok)]
        obs, azar = dominante(d, "c"), dominante(d, "c_azar")
        cons.append({"rol": rol, "etiqueta": ETIQ[rol], "k": k, "cuentas": len(ok), "share_dominante_obs": obs.mean(),
                     "share_dominante_azar": azar.mean(), "diferencia_pp": (obs.mean() - azar.mean()) * 100})
cons = pd.DataFrame(cons)
print(cons.round(3).to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for ax, k in zip(axs, (K_BASE, K_SENS)):
    s = cons[cons.k == k]
    x = np.arange(len(ROLES))
    ax.bar(x - 0.2, s.share_dominante_obs, 0.4, label="observado", color="#257de0")
    ax.bar(x + 0.2, s.share_dominante_azar, 0.4, label="azar", color="#bbbbbb")
    for xi, (o_, a_) in enumerate(zip(s.share_dominante_obs, s.share_dominante_azar)):
        ax.text(xi, max(o_, a_) + 0.01, f"+{(o_ - a_) * 100:.1f} pp", ha="center", fontsize=8)
    ax.set_xticks(x, [ETIQ[r] for r in ROLES]); ax.set_title(f"Consistencia por cuenta · k={k}")
axs[0].set_ylabel("% de partidas en el cluster dominante"); axs[0].legend()
guardar(fig, f"consistencia_por_cuenta_k{K_BASE}")

perfil_cuenta = p.groupby("SummonerFk").agg(partidas=("SummonerMatchId", "size"),
                                            rol_principal=("Lane", lambda s: s.value_counts().index[0]),
                                            pct_rol_principal=("Lane", lambda s: s.value_counts(normalize=True).iloc[0]),
                                            **{f: (f, "mean") for f in FEATURES}).reset_index()

# %% [markdown]
# ## 7. Guardar

# %%
met.to_csv(OUT / "metricas_k_por_rol.csv", index=False)
descartes_df.to_csv(OUT / "correlaciones_descartadas.csv", index=False)
cons.to_csv(OUT / "consistencia_por_cuenta_k3_k4.csv", index=False)
perfil_cuenta.to_csv(OUT / "perfil_por_cuenta.csv", index=False)
for (rol, k), cen in perfiles.items():
    cen.to_csv(OUT / f"centroides_{rol}_k{k}.csv")
asg.drop(columns="SummonerFk").to_parquet(OUT / "asignaciones_cluster.parquet", index=False)
resumen = {**info, "features": FEATURES, "features_por_rol": feats_rol, "k_baseline": K_BASE, "k_sensibilidad": K_SENS,
           "k_mayor_silueta_informativo": {r: int(k) for r, k in k_mayor_silueta.items()}, "random_state": RANDOM_STATE}
(OUT / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
print(sorted(f.name for f in OUT.rglob("*") if f.is_file()))
