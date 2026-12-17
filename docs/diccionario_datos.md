# Diccionario de datos (Hitos 1–2, verificado)

Generado a partir de `players_clean.parquet` y `matches_clean.parquet`, producidos en Colab con los scripts de Michelle sin modificar (`origin/main` @ `f708bba`). Los tipos, rangos y conteos son los observados. Las descripciones marcadas con (?) son inferidas por el nombre de la columna y deben confirmarse con Michelle o con la fuente del dataset de Kaggle.

Ubicación en Drive: `MyDrive/LoL_Proyecto_IA_Samsung/data/processed/`.
Dataset: `nathansmallcalder/league-of-legends-ranked-post-match-and-timeline`.

## Cobertura general

- 76,081 partidas limpias, 111,274 filas jugador-partida y 1,132 invocadores distintos.
- Cada invocador aparece en unas 98 partidas (mínimo 5, máximo 100).
- Cada partida trae entre 1 y 8 jugadores rastreados (53,456 partidas con 1, 14,147 con 2, 5,495 con 3).
- Casi todas son de rango Master o superior y de la región EUW. Hay 3 regiones en total.
- La temporada es la 16 (parches 16.x), con 18 parches mayores.
- `GameDuration` está en **segundos** (mínimo 300, mediana 1628, máximo 3485).

## `players_clean.parquet` (111,274 filas × 41 columnas, sin nulos)

Una fila por jugador-partida.

| Columna | Tipo | Descripción |
|---|---|---|
| SummonerMatchId | int64 | ID único de la fila (clave primaria). **Unidad principal de clustering (jugador-partida)** para cruzar 1 a 1 con regresión. |
| SummonerFk | int64 | ID del invocador, de 1 a 1132. Usado para el `split_jugador`, `fold_jugador` y el análisis complementario de consistencia por cuenta. |
| MatchFk | object | ID de la partida, por ejemplo `EUW1_7984342599`. Une con `matches_clean.MatchId`. |
| ChampionFk | int64 | ID del campeón jugado (173 distintos). |
| ChampionName | object | Nombre del campeón. |
| EnemyChampionFk | int64 | Campeón rival directo (?). |
| Lane | object | Rol: `UTILITY` 24,041, `BOTTOM` 22,159, `MIDDLE` 22,155, `TOP` 21,549, `JUNGLE` 21,370. |
| Side | object | Lado derivado por los scripts: `Red` 59,536 o `Blue` 51,738. |
| Win | int64 | 1 si ganó, 0 si perdió. Coincide con el ganador de `TeamMatchTbl`. |
| kills / deaths / assists | int64 | Bajas, muertes y asistencias de la partida. |
| MinionsKilled | int64 | Súbditos eliminados. |
| DmgDealt | int64 | Daño infligido (a campeones, según el EDA). |
| DmgTaken | int64 | Daño recibido. |
| TurretDmgDealt | int64 | **Es un conteo de torres, no daño** (verificado). Enteros de 0 a 13, mediana 2. Correlación de 0.733 con las torres destruidas por su equipo y de −0.365 con las del rival. Solo en 26 de 111,274 filas supera las torres del equipo (máximo de equipo: 17). Se interpreta como *turret takedowns* (torres en las que participó o que destruyó). La columna **no se renombra** en los `.parquet`. Solo en las features de modelado se llamará `turret_takedowns_min`. |
| TotalGold | int64 | Oro total ganado. |
| visionScore | int64 | Puntuación de visión. |
| DragonKills / BaronKills | int64 | Dragones (0–6) y barones (0–4) que consiguió el jugador (?). |
| item1 … item6 | int64 | ID de ítem final (0 = vacío). |
| PrimaryKeyStone, PrimarySlot1–3, SecondarySlot1–2 | int64 | IDs de runas. |
| SummonerSpell1 / SummonerSpell2 | int64 | IDs de hechizos de invocador. |
| CurrentMasteryPoints | int64 | Puntos de maestría con el campeón (0 a 15.6 M). |
| GameDuration | int64 | Duración en **segundos**. |
| GoldPerMin | float64 | `TotalGold / (GameDuration / 60)`. Rango 163–1029. |
| PosibleAFK | bool | Oro por minuto < 200, o daño < 1000 con la partida de más de 15 min. Son 13 filas `True` (todas en `split_jugador == 'train'`, 0 en `test`); se excluyen en clustering (`111,261` filas útiles). |
| split | object | Split por **partida** (80/20 estratificado por `BlueWin`, semilla 42): train 88,938 y test 22,336 filas. |
| split_jugador | object | Split por **invocador** (`GroupShuffleSplit`, 20 % test, semilla 42): train 89,052 y test 22,222 filas. |
| fold_jugador | int64 | Fold 0–4 de `GroupKFold` por invocador. Un invocador siempre cae en el mismo fold. |

Notas:
- `split` y `split_jugador` **no coinciden**. Para clustering conviene usar `split_jugador` y `fold_jugador`.
- No hay columnas por minuto ni porcentajes de equipo. Hay que derivarlas.

## `matches_clean.parquet` (76,081 filas × 35 columnas, sin nulos)

Una fila por partida.

| Columna | Descripción |
|---|---|
| MatchId | Clave primaria. |
| Patch, PatchMajor | Parche completo (49 valores) y parche mayor, por ejemplo `16.17` (18 valores). |
| QueueType | Siempre `CLASSIC`. |
| RankFk, RankName | Rango numérico (5–10) y su nombre. |
| GameDuration | Duración en segundos. |
| TeamID | ID de la fila en `TeamMatchTbl`. |
| B1Champ…B5Champ, R1Champ…R5Champ | Campeones de los equipos azul y rojo. |
| BlueKills, RedKills | **Kills totales del equipo**. |
| Blue/Red + BaronKills, RiftHeraldKills, DragonKills, TowerKills, VoidgrubKills | Objetivos del equipo. |
| BlueWin, RedWin | 1 si ganó ese equipo. |
| Region | Región (3 valores) tomada del prefijo de `MatchId`. |
| PartidaCorta | `True` si duró menos de 15 min. |
| split | train o test por partida. |

## Métricas derivables para clustering

| Métrica | ¿Se puede? | Cómo |
|---|---|---|
| Por minuto (kills, muertes, asistencias, oro, daño, visión, súbditos) | Sí | Dividir entre `GameDuration / 60`. |
| `kill_participation` | **Sí, validada** | `(kills + assists) / team_kills`, con `team_kills = BlueKills` si `Side == 'Blue'` y `RedKills` si es `Red`, uniendo `players_clean.MatchFk` con `matches_clean.MatchId`. Ver regla de manejo abajo. |
| % del daño o del oro del equipo | **No** | Solo hay 1 a 8 jugadores rastreados por partida, y se desconocen los totales del equipo. |
| Winrate | Sí | `Win` promedio por invocador. |

Limitación: hay solo 1,132 invocadores, y cada partida trae entre 1 y 8 jugadores rastreados.

## Validación de `kill_participation` (resultados)

Sobre las 111,274 filas, antes de excluir `PosibleAFK`:

| Comprobación | Resultado |
|---|---|
| `team_kills == 0` | 34 filas (todas con 0 kills y 0 asistencias, partidas de 300 a 920 s) |
| `kill_participation > 1` | 0 |
| `kill_participation < 0` | 0 |
| `kills > team_kills` | 0 |
| Distribución (111,240 válidas) | media 0.482, mediana 0.486, p1 0.094, p99 0.833, máximo 1.0 |

**Regla de manejo:**
1. Si `team_kills == 0`, `kill_participation = 0`. El jugador tiene 0 kills y 0 asistencias, así que 0 es el valor coherente. Son 34 filas.
2. No hay valores mayores que 1 ni negativos. Como salvaguarda, el código aplica un `clip(0, 1)` y registra cuántas filas recorta (hoy 0).
3. El conteo de filas por regla se deja en el log de cada corrida.

## Mapeo visual de `Lane` (solo para gráficas y reportes)

La columna `Lane` **no se modifica** en los `.parquet`. Se unifica un solo formato de etiquetas visuales para gráficas, tablas y reportes de clustering:

| Valor en `Lane` (original) | Etiqueta en gráficas y tablas de reporte |
|---|---|
| `TOP` | Top |
| `JUNGLE` | Jungle |
| `MIDDLE` | Mid |
| `BOTTOM` | Bot |
| `UTILITY` | Sup |

## Features de clustering (`src/lol_features.py`)

Se calculan en memoria a partir de `players_clean.parquet` y `matches_clean.parquet` (sin modificar los `.parquet` originales), excluyendo `PosibleAFK == True` (111,261 filas: 89,039 `train`, 22,222 `test`):

- Tasas por minuto (dividiendo entre `GameDuration / 60`): `GoldPerMin` (existente), `kills_min`, `deaths_min`, `assists_min`, `cs_min` (`MinionsKilled`), `vision_min` (`visionScore`), `dmg_dealt_min`, `dmg_taken_min`, `turret_takedowns_min` (`TurretDmgDealt`, conteo de torres).
- Participación en kills: `kill_participation` (con regla `team_kills == 0 -> 0` y salvaguarda `clip(0, 1)`).
- Excluidas explícitamente como entradas: `Win`, `GameDuration` crudo, `item1`–`item6`, rango (`RankFk`) y `SummonerFk`.
- Filtro de colinealidad (`|r| > 0.85` en `train`): en `JUNGLE` se descarta `GoldPerMin` (`r = 0.858` con `kills_min`), quedando 9 features en Jungle y 10 en los demás roles.
