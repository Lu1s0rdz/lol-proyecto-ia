# %% [markdown]
# # 02 · Datos a los minutos 5, 10 y 15
# Una fila por partida y minuto, vista desde el equipo azul, para predecir si gana.

# %%
from pathlib import Path
import numpy as np
import pandas as pd

# Busca la carpeta principal del proyecto (la que contiene data/)
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
PROC = RAIZ / "data" / "processed"
CORTES = [5, 10, 15]
LAG = 3                                   # minutos hacia atrás para medir la racha
MINUTOS = sorted(set(CORTES) | {k - LAG for k in CORTES})
SEED, N_FOLDS, SUAVIZADO = 42, 5, 20      # SUAVIZADO evita extremos en campeones poco jugados

OBJ = ["Kills", "Towers", "Inhibitors", "Dragons", "Voidgrubs",
       "DragonsFire", "DragonsWater", "DragonsEarth", "DragonsAir", "DragonsChemtech", "DragonsHextech"]
cols_tl = ["MatchId", "Side", "Minute", "TeamGoldDiff"] + [f"Team{o}" for o in OBJ] + [f"Enemy{o}" for o in OBJ]

tl = pd.read_parquet(PROC / "timeline_clean", columns=cols_tl, filters=[("Minute", "in", MINUTOS)])
CAMPEONES = [f"{l}{i}Champ" for l in "BR" for i in range(1, 6)]
matches = pd.read_parquet(PROC / "matches_clean.parquet", columns=["MatchId", "BlueWin", "RankFk", "PatchMajor", "Region", "split"] + CAMPEONES)
print(tl.shape)

# %% [markdown]
# ## 1. Una fila por partida, vista desde el equipo azul

# %%
# Junta a los compañeros del mismo equipo en una sola fila
equipo = tl.groupby(["MatchId", "Side", "Minute"], as_index=False).max()

# Pasa los datos a "azul" y "rojo"
azul = equipo.Side == "Blue"
snap = pd.DataFrame({"MatchId": equipo.MatchId, "Minute": equipo.Minute, "LadoRastreado": equipo.Side})
for o in OBJ:
    snap[f"Blue{o}"] = np.where(azul, equipo[f"Team{o}"], equipo[f"Enemy{o}"])
    snap[f"Red{o}"]  = np.where(azul, equipo[f"Enemy{o}"], equipo[f"Team{o}"])
snap["GoldDiff"] = np.where(azul, equipo.TeamGoldDiff, -equipo.TeamGoldDiff)   # oro azul menos oro rojo

# Si hay datos de los dos equipos, se queda la fila del azul
n_lados = snap.groupby(["MatchId", "Minute"]).LadoRastreado.transform("nunique")
snap["LadoRastreado"] = np.where(n_lados == 2, "Ambos", snap.LadoRastreado)
snap = (snap.sort_values(["MatchId", "Minute", "LadoRastreado"])
            .drop_duplicates(["MatchId", "Minute"], keep="first"))
print(snap.groupby("Minute").size().to_dict())

# %% [markdown]
# ## 2. Diferencias entre equipos

# %%
for o in ["Kills", "Towers", "Dragons", "Voidgrubs", "Inhibitors"]:
    snap[f"{o}Diff"] = snap[f"Blue{o}"] - snap[f"Red{o}"]

# %% [markdown]
# ## 3. Racha: cuánto cambió la ventaja en los últimos 3 minutos

# %%
previo = snap[["MatchId", "Minute", "GoldDiff", "KillsDiff"]].copy()
previo["Minute"] += LAG
snap = snap[snap.Minute.isin(CORTES)].merge(previo, on=["MatchId", "Minute"], how="left", suffixes=("", "_prev"))
snap["GoldDiffDelta3"] = snap.GoldDiff - snap.GoldDiff_prev
snap["KillsDiffDelta3"] = snap.KillsDiff - snap.KillsDiff_prev
snap = snap.drop(columns=["GoldDiff_prev", "KillsDiff_prev"])
print("sin minuto previo:", int(snap.GoldDiffDelta3.isna().sum()))

# %% [markdown]
# ## 4. Fuerza del draft
# Compara qué tan buenos son los campeones de cada equipo, usando solo partidas de entrenamiento.

# %%
from sklearn.model_selection import KFold

# Porcentaje de victorias de cada campeón
def tabla_winrate(partidas):
    largo = pd.concat([pd.DataFrame({"Champ": partidas[c], "gana": partidas.BlueWin if c[0] == "B" else 1 - partidas.BlueWin})
                       for c in CAMPEONES])
    g = largo.groupby("Champ").gana.agg(["sum", "size"])
    return (g["sum"] + 0.5 * SUAVIZADO) / (g["size"] + SUAVIZADO)

# Fuerza del equipo azul menos la del rojo
def draft_diff(partidas, wr):
    v = {c: partidas[c].map(wr).fillna(0.5) - 0.5 for c in CAMPEONES}
    return sum(v[c] for c in CAMPEONES if c[0] == "B") - sum(v[c] for c in CAMPEONES if c[0] == "R")

tr = matches[matches.split == "train"].sort_values("MatchId").reset_index(drop=True)
te = matches[matches.split == "test"]
draft = pd.Series(index=matches.MatchId, dtype=float)
# En entrenamiento se calcula por partes para no usar el resultado de la misma partida
for fit_idx, oof_idx in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(tr):
    draft[tr.MatchId.iloc[oof_idx].to_numpy()] = draft_diff(tr.iloc[oof_idx], tabla_winrate(tr.iloc[fit_idx])).to_numpy()
draft[te.MatchId.to_numpy()] = draft_diff(te, tabla_winrate(tr)).to_numpy()
tabla_winrate(tr).rename("winrate_suavizado").to_frame().to_csv(PROC / "champion_winrate_train.csv")
matches["DraftDiff"] = matches.MatchId.map(draft)

# %% [markdown]
# ## 5. Agregar rango, parche, región y draft

# %%
snap = snap.merge(matches, on="MatchId", how="inner")
snap = snap.sort_values(["Minute", "MatchId"]).reset_index(drop=True)
assert not snap.duplicated(["MatchId", "Minute"]).any()

resumen = snap.groupby("Minute").agg(partidas=("MatchId", "size"), victoria_azul=("BlueWin", "mean"),
                                     train=("split", lambda s: (s == "train").sum()), test=("split", lambda s: (s == "test").sum()))
print(resumen.round(3))
print("\nLado rastreado:", snap[snap.Minute == 10].LadoRastreado.value_counts().to_dict())

# %% [markdown]
# ## 6. Modelo de referencia
# Regresión logística simple para saber qué resultado hay que superar.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

base = ["GoldDiff", "KillsDiff", "TowersDiff", "DragonsDiff", "VoidgrubsDiff", "InhibitorsDiff"] + \
       [f"{s}{o}" for s in ["Blue", "Red"] for o in OBJ if o.startswith("Dragons") and o != "Dragons"]
conjuntos = {"base": base, "+momentum": base + ["GoldDiffDelta3", "KillsDiffDelta3"],
             "+momentum+draft": base + ["GoldDiffDelta3", "KillsDiffDelta3", "DraftDiff"]}
filas = []
for k in CORTES:
    d = snap[snap.Minute == k].dropna(subset=["GoldDiffDelta3"])
    tr_, te_ = d[d.split == "train"], d[d.split == "test"]
    fila = {"minuto": k, "regla oro": ((te_.GoldDiff > 0) == (te_.BlueWin == 1)).mean()}
    for nombre, feats in conjuntos.items():
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr_[feats], tr_.BlueWin)
        fila[nombre] = lr.score(te_[feats], te_.BlueWin)
    filas.append(fila)
print("Accuracy en test (regresión logística):")
print(pd.DataFrame(filas).set_index("minuto").round(3))

# %% [markdown]
# ## 7. Guardar

# %%
snap.to_parquet(PROC / "snapshots.parquet", index=False)
print(snap.shape, "→", PROC / "snapshots.parquet")
print(list(snap.columns))
