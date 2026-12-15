# %% [markdown]
# # 01 · Limpieza de datos
# Lee los CSV originales, los limpia y guarda las tablas limpias en `data/processed/`.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split, GroupShuffleSplit, GroupKFold

# Busca la carpeta principal del proyecto (la que contiene data/)
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
RAW = RAIZ / "data" / "raw" if (RAIZ / "data" / "raw" / "MatchTbl.csv").exists() else RAIZ / "data"
OUT = RAIZ / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
MIN_DURATION_S = 300   # partidas de menos de 5 min se consideran canceladas

# Lee un CSV de la carpeta de datos
def leer(nombre, **kw):
    return pd.read_csv(RAW / f"{nombre}.csv", encoding="utf-8-sig", **kw)

# Guarda cuántas filas quita cada paso
log = []
def registrar(tabla, regla, antes, despues, marcadas=0):
    log.append({"tabla": tabla, "regla": regla, "antes": antes, "despues": despues,
                "eliminadas": antes - despues, "marcadas": marcadas})
    extra = f"  [marcadas: {marcadas:,}]" if marcadas else ""
    print(f"{tabla:<12} {regla:<60} {antes:>9,} -> {despues:>9,}  (-{antes - despues:,}){extra}")

# %% [markdown]
# ## 1. Cargar tablas

# %%
match   = leer("MatchTbl")
team    = leer("TeamMatchTbl")
sm      = leer("SummonerMatchTbl")
stats   = leer("MatchStatsTbl")
champ   = leer("ChampionTbl")
rank    = leer("RankTbl")
items   = leer("ItemTbl")
for n, d in [("MatchTbl", match), ("TeamMatchTbl", team), ("SummonerMatchTbl", sm), ("MatchStatsTbl", stats)]:
    print(f"{n:<18} {d.shape}  nulos={int(d.isna().sum().sum())}  duplicados={int(d.duplicated().sum())}")

# %% [markdown]
# ### Catálogo de ítems
# Los ítems sin nombre se marcan como "Desconocido".

# %%
usados = pd.unique(stats[[f"item{i}" for i in range(1, 7)]].to_numpy().ravel())
faltan = sorted(set(usados) - set(items.ItemID) - {0})
items_clean = pd.concat([items, pd.DataFrame({"ItemID": faltan})], ignore_index=True)
sin_nombre = items_clean.ItemName.isna()
items_clean.loc[sin_nombre, "ItemName"] = "Desconocido (" + items_clean.loc[sin_nombre, "ItemID"].astype(str) + ")"
registrar("items", f"rellenar nombres vacíos ({sorted(items_clean.ItemID[sin_nombre])})", len(items), len(items_clean) - len(faltan), int(sin_nombre.sum()))

# %% [markdown]
# ## 2. Partidas válidas
# Se quitan partidas canceladas, sin ganador claro o de la temporada anterior.

# %%
m = match.merge(team, left_on="MatchId", right_on="MatchFk", how="inner").drop(columns="MatchFk")
registrar("partidas", "MatchTbl con fila en TeamMatchTbl", len(match), len(m))

n = len(m); m = m[m.GameDuration >= MIN_DURATION_S]
registrar("partidas", f"quitar remakes (GameDuration < {MIN_DURATION_S} s)", n, len(m))

n = len(m); m = m[(m.BlueWin + m.RedWin) == 1]
registrar("partidas", "quitar partidas sin ganador único", n, len(m))

n = len(m); m = m[m.Patch.str.split(".").str[0] == "16"]
registrar("partidas", "quitar temporada 15 (parches 15.x)", n, len(m))

m = m.assign(
    Region=m.MatchId.str.split("_").str[0],
    RankName=m.RankFk.map(dict(zip(rank.RankId, rank.RankName))),
    PatchMajor=m.Patch.str.split(".").str[:2].str.join("."),
    PartidaCorta=m.GameDuration < 15 * 60,   # terminó antes del minuto 15
)
partidas_validas = set(m.MatchId)

# %% [markdown]
# ## 3. Jugadores
# Cada partida trae solo 1 o 2 jugadores; se identifica en qué equipo jugó cada uno.

# %%
p = sm.merge(stats, left_on="SummonerMatchId", right_on="SummonerMatchFk", how="inner").drop(columns=["SummonerMatchFk", "MatchStatsId"])
registrar("jugadores", "SummonerMatch con fila en MatchStats", len(sm), len(p))

n = len(p); p = p[p.MatchFk.isin(partidas_validas)]
registrar("jugadores", "solo partidas válidas", n, len(p))

# Equipo de cada jugador según su campeón
cols_b = [f"B{i}Champ" for i in range(1, 6)]
cols_r = [f"R{i}Champ" for i in range(1, 6)]
lados = p[["SummonerMatchId", "MatchFk", "ChampionFk"]].merge(m[["MatchId", "BlueWin"] + cols_b + cols_r], left_on="MatchFk", right_on="MatchId")
en_blue = lados[cols_b].eq(lados.ChampionFk, axis=0).any(axis=1)
en_red  = lados[cols_r].eq(lados.ChampionFk, axis=0).any(axis=1)
lados["Side"] = np.select([en_blue & ~en_red, en_red & ~en_blue], ["Blue", "Red"], default="?")
lados["WinEsperado"] = np.where(lados.Side == "Blue", lados.BlueWin, 1 - lados.BlueWin)
p = p.merge(lados[["SummonerMatchId", "Side", "WinEsperado"]], on="SummonerMatchId")

n = len(p); p = p[p.Side != "?"]
registrar("jugadores", "lado identificable por campeón", n, len(p))
n = len(p); p = p[p.Win == p.WinEsperado].drop(columns="WinEsperado")
registrar("jugadores", "Win coincide con el ganador de TeamMatchTbl", n, len(p))
n = len(p); p = p[p.Lane != "UNKNOWN"]
registrar("jugadores", "quitar Lane = UNKNOWN", n, len(p))

# Nombre del campeón, duración y oro por minuto
p = p.merge(champ.rename(columns={"ChampionId": "ChampionFk"}), on="ChampionFk", how="left")
p = p.merge(m[["MatchId", "GameDuration"]], left_on="MatchFk", right_on="MatchId").drop(columns="MatchId")
p["GoldPerMin"] = p.TotalGold / (p.GameDuration / 60)

# Revisa que no haya valores imposibles
for col in ["TotalGold", "DmgDealt", "DmgTaken", "visionScore", "MinionsKilled", "kills", "deaths", "assists", "GoldPerMin"]:
    assert (p[col] >= 0).all(), col
assert p.GoldPerMin.between(100, 1500).all()

# Marca jugadores que casi no jugaron (posible abandono)
p["PosibleAFK"] = (p.GoldPerMin < 200) | ((p.DmgDealt < 1000) & (p.GameDuration > 900))
registrar("jugadores", "marcar PosibleAFK (oro/min < 200 o daño < 1000 en > 15 min)", len(p), len(p), int(p.PosibleAFK.sum()))
jugadores_validos = set(p.SummonerMatchId)

# %% [markdown]
# ## 4. Timeline minuto a minuto
# Se lee por partes porque el archivo es grande y se guardan solo los jugadores válidos.

# %%
clave = p.set_index("SummonerMatchId")[["MatchFk", "Side"]]
dest = OUT / "timeline_clean"   # se guarda en varias partes dentro de esta carpeta
dest.mkdir(exist_ok=True)
for viejo in dest.glob("part-*.parquet"):
    viejo.unlink()
antes = despues = 0
for i, bloque in enumerate(pd.read_csv(RAW / "MatchTimelineTbl.csv", encoding="utf-8-sig", chunksize=500_000)):
    antes += len(bloque)
    bloque = bloque[bloque.SummonerMatchFk.isin(jugadores_validos)]
    bloque = bloque.join(clave, on="SummonerMatchFk").rename(columns={"MatchFk": "MatchId"})
    num = bloque.select_dtypes("number").columns
    bloque[num] = bloque[num].astype("int32")
    pq.write_table(pa.Table.from_pandas(bloque, preserve_index=False),
                   dest / f"part-{i:02d}.parquet", compression="zstd")
    despues += len(bloque)
registrar("timeline", "solo jugadores válidos (quita huérfanos y partidas excluidas)", antes, despues)

# %% [markdown]
# ### Revisión del timeline
# Comprueba que no falten minutos y que los totales coincidan con las estadísticas finales.

# %%
tl = pd.read_parquet(dest).sort_values(["SummonerMatchFk", "Minute"])
assert not tl.duplicated(["SummonerMatchFk", "Minute"]).any()
g = tl.groupby("SummonerMatchFk").Minute
assert (g.size() == g.max() + 1).all(), "hay minutos faltantes"
acum = ["Xp", "Kills", "Deaths", "Assists", "MinionsKilled", "TeamKills", "TeamTowers", "TeamDragons", "EnemyKills", "EnemyTowers", "EnemyDragons"]
bajadas = (tl.groupby("SummonerMatchFk")[acum].diff() < 0).sum()
print("acumulados que bajan:", bajadas[bajadas > 0].to_dict() or "ninguno")
ult = tl.groupby("SummonerMatchFk").tail(1).merge(p[["SummonerMatchId", "TotalGold", "kills"]], left_on="SummonerMatchFk", right_on="SummonerMatchId", suffixes=("", "_fin"))
print("oro final = MatchStats:", round((ult.TotalGold == ult.TotalGold_fin).mean(), 4), "| kills final = MatchStats:", round((ult.Kills == ult.kills).mean(), 4))
s = tl[tl.Minute.isin([5, 10, 15])]
b = s[s.Side == "Blue"].groupby(["MatchId", "Minute"])[["TeamTowers", "TeamDragons", "TeamGoldDiff"]].first()
r = s[s.Side == "Red"].groupby(["MatchId", "Minute"])[["EnemyTowers", "EnemyDragons", "TeamGoldDiff"]].first()
j = b.join(r, lsuffix="_b", rsuffix="_r", how="inner")
print("partidas con ambos lados:", j.index.get_level_values(0).nunique(),
      "| espejo torres/dragones/oro:", (j.TeamTowers == j.EnemyTowers).mean(), (j.TeamDragons == j.EnemyDragons).mean(), (j.TeamGoldDiff_b == -j.TeamGoldDiff_r).mean())
del tl, s

# %% [markdown]
# ## 5. División entrenamiento / prueba por partida
# 80 % entrenamiento y 20 % prueba, con la misma proporción de victorias en ambos.

# %%
ids_ord = m.sort_values("MatchId")
train_ids, test_ids = train_test_split(ids_ord.MatchId.to_numpy(), test_size=TEST_SIZE,
                                       random_state=SEED, stratify=ids_ord.BlueWin.to_numpy())
split = pd.DataFrame({"MatchId": np.concatenate([train_ids, test_ids]),
                      "split": ["train"] * len(train_ids) + ["test"] * len(test_ids)})
m = m.merge(split, on="MatchId")
p = p.merge(split, left_on="MatchFk", right_on="MatchId").drop(columns="MatchId")
print(split.split.value_counts().to_dict())
print("Winrate Blue  train / test:", m.groupby("split").BlueWin.mean().round(4).to_dict())

# %% [markdown]
# ## 6. División por jugador
# Para regresión y clustering: un mismo jugador nunca está en entrenamiento y prueba a la vez.

# %%
p = p.sort_values("SummonerMatchId").reset_index(drop=True)
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
tr_idx, te_idx = next(gss.split(p, groups=p.SummonerFk))
p["split_jugador"] = "train"
p.loc[te_idx, "split_jugador"] = "test"
p["fold_jugador"] = -1
for k, (_, va_idx) in enumerate(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(p, groups=p.SummonerFk)):
    p.loc[va_idx, "fold_jugador"] = k
assert p.groupby("SummonerFk").split_jugador.nunique().max() == 1
assert p.groupby("SummonerFk").fold_jugador.nunique().max() == 1
split_jug = p[["SummonerMatchId", "SummonerFk", "MatchFk", "split_jugador", "fold_jugador"]]
print("split_jugador:", p.split_jugador.value_counts().to_dict(),
      "| jugadores test:", p.loc[p.split_jugador == "test", "SummonerFk"].nunique())
print("filas por fold:", p.fold_jugador.value_counts().sort_index().to_dict())

# %% [markdown]
# ## 7. Guardar

# %%
m.to_parquet(OUT / "matches_clean.parquet", index=False)
p.to_parquet(OUT / "players_clean.parquet", index=False)
split.to_parquet(OUT / "split_matchid.parquet", index=False)
split_jug.to_parquet(OUT / "split_jugadores.parquet", index=False)
# Copias en CSV para abrir en Excel
m.to_csv(OUT / "matches_clean.csv", index=False)
p.to_csv(OUT / "players_clean.csv", index=False)
split.to_csv(OUT / "split_matchid.csv", index=False)
items_clean.to_csv(OUT / "items_clean.csv", index=False)
pd.DataFrame(log).to_csv(OUT / "limpieza_log.csv", index=False)
for f in sorted(OUT.iterdir()):
    tam = sum(x.stat().st_size for x in f.glob("*")) if f.is_dir() else f.stat().st_size
    print(f"{f.name:<28} {tam / 1e6:8.1f} MB")
print(f"\nPartidas: {len(m):,} | jugadores-partida: {len(p):,} | filas de timeline: {despues:,}")
