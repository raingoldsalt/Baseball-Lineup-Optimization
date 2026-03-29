from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from markov import apply_event, bo_to_ctx4
except Exception as e:
    raise SystemExit(f"could not import apply_event or bo_to_ctx4 from markov.py: {e}")

PROBS = Path("data/derived/event_probs_by_context.csv")
TEMP = Path("data/Temp.csv")
OPS_HAND = Path("data/derived/player_ops_by_hand.csv")

EVENTS = ["1B", "2B", "3B", "HR", "uBB", "IBB", "HBP", "SF", "SH", "SO", "OUT", "GDP"]
BASE_STATES = ["BE", "RO1", "RISPx", "BL"]

DIR = Path("data/derived")
DIR.mkdir(parents=True, exist_ok=True)

SLOTS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"]
PICK_ORDER = ["DH", "1B", "RF", "LF", "SS", "3B", "C", "CF", "2B"]

TOPK_ORDERS_DEFAULT = 5
N_MH_RUNS_DEFAULT = 40
MH_STEPS_SHALLOW_DEFAULT = 300
MH_EVAL_NGAMES_SHALLOW_DEFAULT = 300
FINAL_NGAMES_DEFAULT = 10_000
BASE_SEED_DEFAULT = 7
MH_TEMP_DEFAULT = 0.02


def default_input(prompt: str, default: str) -> str:
    s = input(f"{prompt} [default={default}]: ").strip()
    return s if s != "" else default


def sample_event(
    *,
    outs: int,
    bo: str,
    ev_probs: Dict[str, float],
    rng: np.random.Generator,
) -> str:
    _ = outs
    _ = bo
    p = np.array([float(ev_probs.get(e, 0.0)) for e in EVENTS], dtype=float)
    s = float(p.sum())
    if (not np.isfinite(s)) or s <= 0:
        return "OUT"
    p = p / s
    idx = int(rng.choice(len(EVENTS), p=p))
    return EVENTS[idx]


def build_probs_by_state_for_player(g: pd.DataFrame) -> dict[tuple[int, str], dict[str, float]]:
    probs_by_state: dict[tuple[int, str], dict[str, float]] = {}

    gg = g.groupby(["outs", "context"], as_index=False).mean(numeric_only=True)

    for _, row in gg.iterrows():
        outs = int(row["outs"])
        ctx = str(row["context"])
        if outs not in (0, 1, 2) or ctx not in BASE_STATES:
            continue

        ev: Dict[str, float] = {}
        for e in EVENTS:
            v = float(row.get(e, 0.0))
            if (not np.isfinite(v)) or v < 0:
                v = 0.0
            ev[e] = v

        s = sum(ev.values())
        if s > 0:
            for e in EVENTS:
                ev[e] /= s
        else:
            ev = {e: 0.0 for e in EVENTS}
            ev["OUT"] = 1.0

        probs_by_state[(outs, ctx)] = ev

    return probs_by_state


def simulate_one_game(
    lineup_probs: list[dict[tuple[int, str], dict[str, float]]],
    batter_idx_start: int,
    *,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, int]:
    runs_game = 0
    inning_runs = np.zeros(9, dtype=int)

    batter_idx = batter_idx_start
    n = len(lineup_probs)

    for inning in range(9):
        outs = 0
        bo = "000"
        runs_inning = 0

        while outs < 3:
            probs_by_state = lineup_probs[batter_idx]
            batter_idx = (batter_idx + 1) % n

            ctx = bo_to_ctx4(bo)
            ev_probs = probs_by_state.get((outs, ctx))
            if ev_probs is None:
                outs += 1
                continue

            e = sample_event(outs=outs, bo=bo, ev_probs=ev_probs, rng=rng)
            outs2, bo2, add_runs = apply_event(outs, bo, e, rng=rng)

            runs_inning += int(add_runs)
            outs = outs2
            if outs < 3:
                bo = bo2

        inning_runs[inning] = runs_inning
        runs_game += runs_inning

    return runs_game, inning_runs, batter_idx


def simulate_many_games(
    lineup_probs: list[dict[tuple[int, str], dict[str, float]]],
    n_games: int,
    seed: int,
    *,
    reset_batter_each_game: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    runs = np.empty(n_games, dtype=int)
    inning_runs = np.empty((n_games, 9), dtype=int)

    batter_idx = 0
    for i in range(n_games):
        if reset_batter_each_game:
            batter_idx = 0
        r, inn, batter_idx = simulate_one_game(lineup_probs, batter_idx, rng=rng)
        runs[i] = r
        inning_runs[i, :] = inn

    mean_runs = float(runs.mean())
    se_runs = float(runs.std(ddof=1) / np.sqrt(n_games))
    ci95_runs = (mean_runs - 1.96 * se_runs, mean_runs + 1.96 * se_runs)

    inning_mean = inning_runs.mean(axis=0).astype(float)
    inning_ci95: List[Tuple[float, float]] = []
    inning_p0: List[float] = []
    for j in range(9):
        col = inning_runs[:, j].astype(float)
        se = float(col.std(ddof=1) / np.sqrt(n_games))
        inning_ci95.append((float(inning_mean[j] - 1.96 * se), float(inning_mean[j] + 1.96 * se)))
        inning_p0.append(float((inning_runs[:, j] == 0).mean()))

    return {
        "n_games": n_games,
        "runs": runs,
        "inning_runs": inning_runs,
        "mean_runs": mean_runs,
        "mean_runs_per_game": mean_runs,
        "ci95_mean": ci95_runs,
        "ci95_runs": ci95_runs,
        "inning_mean": inning_mean,
        "inning_ci95": inning_ci95,
        "inning_p0": inning_p0,
        "reset_batter_each_game": reset_batter_each_game,
    }


def load_temp_raw_and_team_map(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    temp = pd.read_csv(path, dtype={"ID": str})
    temp = temp.rename(columns={"ID": "player_id"})
    temp["player_id"] = temp["player_id"].astype(str)

    if "Teams" not in temp.columns:
        raise SystemExit("Temp.csv must contain 'Teams'.")

    temp_raw = temp.drop_duplicates(subset=["player_id"], keep="first").copy()

    team_map = temp_raw[["player_id", "Teams"]].copy()
    team_map["Teams"] = team_map["Teams"].fillna("").astype(str)
    team_map["team"] = team_map["Teams"].str.split(",")
    team_map = team_map.explode("team", ignore_index=True)
    team_map["team"] = team_map["team"].fillna("").astype(str).str.strip()
    team_map = team_map[team_map["team"] != ""].copy()
    team_map = team_map[["player_id", "team"]]

    return temp_raw, team_map


def _to_int(x) -> int:
    v = pd.to_numeric(x, errors="coerce")
    if pd.isna(v):
        return 0
    return int(v)


def build_position_innings(temp_raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in temp_raw.itertuples(index=False):
        pid = getattr(r, "player_id")

        ppos = str(getattr(r, "pposition", "")).strip().upper()
        pin = getattr(r, "pinning", 0)
        rows.append((pid, ppos, _to_int(pin)))

        for k in range(1, 7):
            spos_col = f"sposition{k}"
            inn_col = "sinning" if k == 1 else f"sinning{k}"
            spos = str(getattr(r, spos_col, "")).strip().upper()
            inn = getattr(r, inn_col, 0)
            rows.append((pid, spos, _to_int(inn)))

    df = pd.DataFrame(rows, columns=["player_id", "pos", "innings"])
    df = df[df["pos"].isin(SLOTS)].copy()
    df = df.groupby(["player_id", "pos"], as_index=False)["innings"].sum()
    return df


def ops_by_hand(season: str, hand: str, player_ids: Set[str]) -> pd.DataFrame:
    if not OPS_HAND.exists():
        print("player_ops_by_hand.csv not found; using fallback OPS.")
        return pd.DataFrame(columns=["player_id", "OPS_file", "PA_ops"])

    ops = pd.read_csv(OPS_HAND, dtype={"season": str, "player_id": str, "hand": str})
    ops["season"] = ops["season"].astype(str)
    ops["player_id"] = ops["player_id"].astype(str)
    ops["hand"] = ops["hand"].astype(str).str.upper()

    ops = ops[(ops["season"] == str(season)) & (ops["hand"] == str(hand).upper())]
    ops = ops[ops["player_id"].isin(player_ids)].copy()
    if len(ops) == 0:
        return pd.DataFrame(columns=["player_id", "OPS_file", "PA_ops"])

    need = ["PA", "AB_est", "H", "TB", "BB_total", "HBP", "SF"]
    for c in need:
        if c not in ops.columns:
            raise SystemExit(f"{OPS_HAND} missing column: {c}")

    agg = ops.groupby(["player_id"], as_index=False)[need].sum().rename(columns={"PA": "PA_ops"})

    agg_obp = (agg["AB_est"] + agg["BB_total"] + agg["HBP"] + agg["SF"]).replace(0, np.nan)
    agg_slg = agg["AB_est"].replace(0, np.nan)

    obp = (agg["H"] + agg["BB_total"] + agg["HBP"]) / agg_obp
    slg = agg["TB"] / agg_slg
    agg["OPS_file"] = (obp + slg).fillna(0.0)

    return agg[["player_id", "OPS_file", "PA_ops"]]


def compute_ops_fallback_from_probs(sub: pd.DataFrame) -> pd.DataFrame:
    need = ["player_id", "PA", "1B", "2B", "3B", "HR", "uBB", "IBB", "HBP", "SF", "SH"]
    missing = [c for c in need if c not in sub.columns]
    if missing:
        raise SystemExit(f"sub missing columns for OPS fallback: {', '.join(missing)}")

    tmp = sub[need].copy()
    tmp["PA"] = pd.to_numeric(tmp["PA"], errors="coerce").fillna(0).astype(float)

    for e in ["1B", "2B", "3B", "HR", "uBB", "IBB", "HBP", "SF", "SH"]:
        tmp[e] = pd.to_numeric(tmp[e], errors="coerce").fillna(0.0).astype(float) * tmp["PA"]

    agg = tmp.groupby("player_id", as_index=False)[["PA", "1B", "2B", "3B", "HR", "uBB", "IBB", "HBP", "SF", "SH"]].sum()

    agg["BB_total"] = agg["uBB"] + agg["IBB"]
    agg["H"] = agg["1B"] + agg["2B"] + agg["3B"] + agg["HR"]
    agg["TB"] = agg["1B"] + 2 * agg["2B"] + 3 * agg["3B"] + 4 * agg["HR"]

    agg["AB_est"] = agg["PA"] - (agg["BB_total"] + agg["HBP"] + agg["SF"] + agg["SH"])
    agg["AB_est"] = agg["AB_est"].clip(lower=0)

    agg_obp = (agg["AB_est"] + agg["BB_total"] + agg["HBP"] + agg["SF"]).replace(0, np.nan)
    agg_slg = agg["AB_est"].replace(0, np.nan)

    obp = (agg["H"] + agg["BB_total"] + agg["HBP"]) / agg_obp
    slg = agg["TB"] / agg_slg
    agg["OPS_fallback"] = (obp + slg).fillna(0.0)

    return agg[["player_id", "OPS_fallback"]]


def build_rankings_by_slot(
    sub: pd.DataFrame,
    temp_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, Dict[str, List[str]]]:
    season = str(sub["season"].iloc[0])
    hand = str(sub["hand"].iloc[0]).upper()

    base_players = sub.groupby(["player_id", "player_name"], as_index=False)["PA"].sum().rename(columns={"PA": "PA_total"})
    base_players["player_id"] = base_players["player_id"].astype(str)

    players = base_players.merge(temp_raw, on="player_id", how="left", validate="1:1")

    if "pposition" in players.columns:
        players["pposition"] = players["pposition"].fillna("").astype(str).str.strip().str.upper()
        before = len(players)
        players = players[players["pposition"] != "P"].copy()
        after = len(players)

    ids = set(players["player_id"].astype(str).tolist())

    ops_file = ops_by_hand(season, hand, ids)
    ops_fb = compute_ops_fallback_from_probs(sub)

    players = players.merge(ops_file, on="player_id", how="left")
    players = players.merge(ops_fb, on="player_id", how="left")

    players["OPS"] = players["OPS_file"].where(players["OPS_file"].notna(), players["OPS_fallback"]).fillna(0.0)
    players["OPS_source"] = np.where(players["OPS_file"].notna(), "file", "fallback")
    players["PA_ops"] = players["PA_ops"].fillna(players["PA_total"]).fillna(0)

    pos_inn = build_position_innings(temp_raw)
    pos_inn = pos_inn.merge(players[["player_id", "OPS", "PA_ops"]], on="player_id", how="left")
    pos_inn = pos_inn[pos_inn["player_id"].isin(players["player_id"])].copy()

    rank_by_slot: Dict[str, List[str]] = {}

    for slot in [s for s in SLOTS if s != "DH"]:
        d = pos_inn[pos_inn["pos"] == slot].copy()
        d = d.sort_values(["innings", "OPS", "PA_ops"], ascending=False)
        rank_by_slot[slot] = d["player_id"].drop_duplicates().tolist()

    dh_inn = pos_inn[pos_inn["pos"] == "DH"].copy()
    dh_inn = dh_inn.sort_values(["innings", "OPS", "PA_ops"], ascending=False)
    dh_list = dh_inn["player_id"].drop_duplicates().tolist()

    if len(dh_list) == 0:
        dh = players.copy()
        dh = dh.sort_values(["OPS", "PA_ops"], ascending=False)
        dh_list = dh["player_id"].drop_duplicates().tolist()

    rank_by_slot["DH"] = dh_list

    return players, rank_by_slot


def greedy_assign_from_rankings(rank_by_slot: Dict[str, List[str]], *, pick_order: List[str]) -> Dict[str, str]:
    used: Set[str] = set()
    assign: Dict[str, str] = {}

    for slot in pick_order:
        chosen = None
        for pid in rank_by_slot.get(slot, []):
            if pid not in used:
                chosen = pid
                break
        if chosen is None:
            raise SystemExit(f"no available candidate for slot {slot}")
        assign[slot] = chosen
        used.add(chosen)

    for s in SLOTS:
        if s not in assign:
            raise SystemExit(f"missing slot in assignment: {s}")
    return assign


def build_probs_cache(sub: pd.DataFrame, candidate_ids: Set[str]) -> Dict[str, dict]:
    cache: Dict[str, dict] = {}
    for pid in candidate_ids:
        g = sub[sub["player_id"] == pid]
        cache[pid] = build_probs_by_state_for_player(g)
    return cache


def lineup_probs_from_order(order: List[str], cache: Dict[str, dict]) -> List[dict]:
    return [cache[pid] for pid in order]


def evaluate_order_mean_runs(order: List[str], *, cache: Dict[str, dict], n_games: int, seed: int) -> dict:
    lp = lineup_probs_from_order(order, cache)
    return simulate_many_games(lp, n_games=n_games, seed=seed, reset_batter_each_game=True)


def mh_optimize_batting_order(
    init_order: List[str],
    *,
    cache: Dict[str, dict],
    n_games_eval: int,
    seed_eval: int,
    steps: int,
    temp: float,
    rng: np.random.Generator,
) -> tuple[List[str], float]:
    order = init_order[:]
    score = float(evaluate_order_mean_runs(order, cache=cache, n_games=n_games_eval, seed=seed_eval)["mean_runs_per_game"])

    best_order = order[:]
    best_score = score

    n = len(order)
    for _ in range(steps):
        i, j = rng.integers(0, n, size=2)
        while j == i:
            j = rng.integers(0, n)

        prop = order[:]
        prop[i], prop[j] = prop[j], prop[i]

        prop_score = float(evaluate_order_mean_runs(prop, cache=cache, n_games=n_games_eval, seed=seed_eval)["mean_runs_per_game"])
        delta = prop_score - score

        if delta >= 0 or (rng.random() < np.exp(delta / max(temp, 1e-9))):
            order = prop
            score = prop_score
            if score > best_score:
                best_score = score
                best_order = order[:]

    return best_order, best_score


def make_initial_order_from_slots(assign: Dict[str, str], pick_order: List[str]) -> List[str]:
    return [assign[s] for s in pick_order]


def make_initial_order_ops_desc(assign: Dict[str, str], players: pd.DataFrame) -> List[str]:
    lookup = players.set_index("player_id")
    ids = list(assign.values())
    tmp = []
    for pid in ids:
        ops = float(lookup.loc[pid, "OPS"]) if pid in lookup.index else 0.0
        tmp.append((pid, ops))
    tmp.sort(key=lambda x: x[1], reverse=True)
    return [pid for pid, _ in tmp]


def print_assignment(assign: Dict[str, str], players: pd.DataFrame, title: str, *, pick_order: List[str]):
    lookup = players.set_index("player_id")
    print(title)
    for slot in pick_order:
        pid = assign.get(slot, "")
        if pid not in lookup.index:
            print(f"  {slot:>2}: id={pid}")
            continue
        r = lookup.loc[pid]
        nm = r.get("player_name", "")
        pa = int(r.get("PA_ops", 0))
        ops = float(r.get("OPS", 0.0))
        src = r.get("OPS_source", "")
        ppos = r.get("pposition", "")
        print(f"  {slot:>2}: {nm} (id={pid})  PA={pa}  OPS={ops:.3f}  src={src}  ppos={ppos}")


def print_order(order: List[str], players: pd.DataFrame, title: str):
    lookup = players.set_index("player_id")
    print(title)
    for i, pid in enumerate(order, start=1):
        nm = lookup.loc[pid, "player_name"] if pid in lookup.index else ""
        ops = float(lookup.loc[pid, "OPS"]) if pid in lookup.index else 0.0
        print(f"  {i:>2}. {nm} (id={pid})  OPS={ops:.3f}")


def summarize_power_placement(
    top_orders: List[List[str]],
    players: pd.DataFrame,
    chosen_ids: Set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lookup = players.set_index("player_id")

    lineup_df = players[players["player_id"].isin(chosen_ids)].copy()
    lineup_df = lineup_df.sort_values("OPS", ascending=False).reset_index(drop=True)

    top3 = lineup_df.head(3)["player_id"].tolist()

    rows = []
    for rnk, pid in enumerate(top3, start=1):
        pos_counts = {pos: 0 for pos in range(1, 10)}
        for order in top_orders:
            p = order.index(pid) + 1
            pos_counts[p] += 1

        name = str(lookup.loc[pid, "player_name"]) if pid in lookup.index else ""
        opsv = float(lookup.loc[pid, "OPS"]) if pid in lookup.index else 0.0
        rows.append(
            {"ops_rank": rnk, "player_id": pid, "player_name": name, "OPS": opsv, **{f"bat{p}": pos_counts[p] for p in range(1, 10)}}
        )
    top_ops_pos_summary = pd.DataFrame(rows)

    slot_cols = [str(i) for i in range(1, 10)]
    freq = {pid: {c: 0 for c in slot_cols} for pid in chosen_ids}
    for order in top_orders:
        for i, pid in enumerate(order, start=1):
            freq[pid][str(i)] += 1

    slot_freq = pd.DataFrame(
        [{"player_id": pid, "player_name": (lookup.loc[pid, "player_name"] if pid in lookup.index else ""), **freq[pid]} for pid in chosen_ids]
    )
    slot_freq = slot_freq.merge(lineup_df[["player_id", "OPS"]], on="player_id", how="left")
    slot_freq = slot_freq.sort_values("OPS", ascending=False).drop(columns=["OPS"]).reset_index(drop=True)

    return top_ops_pos_summary, slot_freq


def save_histogram_runs(runs: np.ndarray, mean_runs: float, out_png: Path, title: str):
    plt.figure()
    plt.hist(runs, bins=range(int(runs.min()), int(runs.max()) + 2), edgecolor="black")
    plt.axvline(mean_runs, linewidth=2)
    plt.title(title)
    plt.xlabel("Runs per 9-inning game")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def save_inning_mean_plot(inning_mean: np.ndarray, inning_ci95: List[Tuple[float, float]], out_png: Path, title: str):
    x = np.arange(1, 10)
    y = inning_mean
    yerr_sym = np.array([(inning_ci95[i - 1][1] - inning_ci95[i - 1][0]) / 2 for i in x])

    plt.figure()
    plt.errorbar(x, y, yerr=yerr_sym, marker="o", linestyle="-", capsize=3)
    plt.title(title)
    plt.xlabel("Inning")
    plt.ylabel("Mean runs")
    plt.xticks(x)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    season = "2025"
    team_input = default_input("Team? (e.g., NYM, LAD, or ARI)", "ARI")
    team = None if team_input.upper() == "ALL" else team_input.upper()
    hand = default_input("Opposing pitcher type? (L/R)", "L").upper()

    df = pd.read_csv(PROBS, dtype={"season": str, "player_id": str, "hand": str})
    df["hand"] = df["hand"].astype(str).str.upper()
    df["player_id"] = df["player_id"].astype(str)

    sub = df[(df["season"] == season) & (df["hand"] == hand)].copy()
    if len(sub) == 0:
        raise SystemExit(f"no rows found for season={season}, hand={hand}")

    temp_raw, team_map = load_temp_raw_and_team_map(TEMP)
    if team is not None:
        eligible_ids = team_map.loc[team_map["team"] == team, "player_id"].unique().tolist()
        sub = sub[sub["player_id"].isin(eligible_ids)].copy()
        if len(sub) == 0:
            raise SystemExit(f"no rows found for team={team}")

    print()
    print(f"season={season}, hand={hand}, team={(team or 'ALL')}")
    print()

    players, rank_by_slot = build_rankings_by_slot(sub, temp_raw)
    assign = greedy_assign_from_rankings(rank_by_slot, pick_order=PICK_ORDER)

    print_assignment(assign, players, "[FIXED LINEUP] slot -> player:", pick_order=PICK_ORDER)
    print()

    chosen_ids = set(assign.values())
    cache = build_probs_cache(sub, chosen_ids)

    init_pick = make_initial_order_from_slots(assign, PICK_ORDER)
    init_ops = make_initial_order_ops_desc(assign, players)

    rng_master = np.random.default_rng(BASE_SEED_DEFAULT)
    seed_eval_shallow = BASE_SEED_DEFAULT + 100_000

    cand: Dict[Tuple[str, ...], float] = {}

    for r in range(1, N_MH_RUNS_DEFAULT + 1):
        init = init_pick[:] if (r % 2 == 1) else init_ops[:]
        rng_init = np.random.default_rng(int(rng_master.integers(0, 2**31 - 1)))
        if r > 2:
            rng_init.shuffle(init)

        rng_run = np.random.default_rng(int(rng_master.integers(0, 2**31 - 1)))
        best_order, best_score = mh_optimize_batting_order(
            init,
            cache=cache,
            n_games_eval=MH_EVAL_NGAMES_SHALLOW_DEFAULT,
            seed_eval=seed_eval_shallow,
            steps=MH_STEPS_SHALLOW_DEFAULT,
            temp=MH_TEMP_DEFAULT,
            rng=rng_run,
        )
        key = tuple(best_order)
        if (key not in cand) or (best_score > cand[key]):
            cand[key] = float(best_score)

        if r == 1 or r % 10 == 0 or r == N_MH_RUNS_DEFAULT:
            print(f"[STAGE1] run {r}/{N_MH_RUNS_DEFAULT}  best_mh_est={best_score:.4f}  unique_orders={len(cand)}")

    cand_sorted = sorted(cand.items(), key=lambda kv: kv[1], reverse=True)
    topk = cand_sorted[: min(TOPK_ORDERS_DEFAULT, len(cand_sorted))]

    print()
    print(f"[STAGE1] top {len(topk)} candidate orders by mh_est (shallow):")
    for i, (order_t, sc) in enumerate(topk, start=1):
        print(f"  {i}. mh_est={sc:.4f}  order={','.join(order_t)}")

    seed_eval_final = BASE_SEED_DEFAULT + 200_000
    rows = []
    for i, (order_t, mh_est) in enumerate(topk, start=1):
        order = list(order_t)
        out_final = evaluate_order_mean_runs(
            order,
            cache=cache,
            n_games=FINAL_NGAMES_DEFAULT,
            seed=seed_eval_final,
        )

        rows.append(
            {
                "rank_stage1": i,
                "mh_est_shallow": float(mh_est),
                "final_mean": float(out_final["mean_runs_per_game"]),
                "final_ci95_lo": float(out_final["ci95_mean"][0]),
                "final_ci95_hi": float(out_final["ci95_mean"][1]),
                "order": ",".join(order),
                "assignment": ",".join([f"{s}:{assign[s]}" for s in PICK_ORDER]),
            }
        )  
        print(
            f"[STAGE2] {i}/{len(topk)}  "
            f"final_mean={out_final['mean_runs_per_game']:.4f}"
        )

    res_df = pd.DataFrame(rows).sort_values("final_mean", ascending=False).reset_index(drop=True)

    best_order = res_df.iloc[0]["order"].split(",")
    print()
    print_order(best_order, players, "[BEST ORDER among TOP-K] (by final_mean):")
    print()
    print(
        res_df[["mh_est_shallow", "final_mean", "final_ci95_lo", "final_ci95_hi"]].head(len(topk)).to_string(index=False)
    )
    print()

    print("=== ANALYSIS ===")

    top_orders = [row["order"].split(",") for _, row in res_df.iterrows()]
    top_ops_pos_summary, slot_freq = summarize_power_placement(top_orders, players, chosen_ids)

    print("[A] OPS top-3 placement frequency across TOP-K orders:")
    print(top_ops_pos_summary.to_string(index=False))
    print()

    print("[A] Player batting-slot frequency across TOP-K orders (counts):")
    print(slot_freq.to_string(index=False))
    print()

    lp_best = lineup_probs_from_order(best_order, cache)
    det = simulate_many_games(
        lp_best,
        n_games=FINAL_NGAMES_DEFAULT,
        seed=BASE_SEED_DEFAULT + 300_000,
        reset_batter_each_game=True,
    )

    inning_rows = []
    for inn in range(1, 10):
        lo, hi = det["inning_ci95"][inn - 1]
        inning_rows.append(
            {
                "inning": inn,
                "mean_runs": float(det["inning_mean"][inn - 1]),
                "ci95_lo": float(lo),
                "ci95_hi": float(hi),
                "p_zero_runs": float(det["inning_p0"][inn - 1]),
            }
        )
    inning_df = pd.DataFrame(inning_rows)

    print(f"[2] Inning profile for BEST order (n_games={FINAL_NGAMES_DEFAULT}, reset_batter_each_game=True):")
    print(inning_df.to_string(index=False))
    print()
    print(f"[2] Total runs mean = {det['mean_runs']:.4f}, 95% CI = ({det['ci95_runs'][0]:.4f}, {det['ci95_runs'][1]:.4f})")
    print()

    tag_team = team if team is not None else "ALL"
    tag = f"season{season}_hand{hand}_team{tag_team}"

    hist_dir = DIR / "Hist"
    inn_dir = DIR / "Inn"
    fixed_team_dir = DIR / "Fixed" / tag_team

    hist_dir.mkdir(parents=True, exist_ok=True)
    inn_dir.mkdir(parents=True, exist_ok=True)
    fixed_team_dir.mkdir(parents=True, exist_ok=True)

    out_hist = hist_dir / f"runs_hist_best_{tag}.png"
    out_inn = inn_dir / f"inning_mean_best_{tag}.png"

    save_histogram_runs(det["runs"], det["mean_runs"], out_hist, title=f"Runs per game (BEST order) | {tag} | n={FINAL_NGAMES_DEFAULT}")
    save_inning_mean_plot(
        det["inning_mean"],
        det["inning_ci95"],
        out_inn,
        title=f"Inning-by-inning mean runs (BEST order) | {tag} | n={FINAL_NGAMES_DEFAULT}",
    )

    out_ops = fixed_team_dir / f"top_ops_placement_{tag}.csv"
    out_freq = fixed_team_dir / f"slot_frequency_topk_{tag}.csv"
    out_inning = fixed_team_dir / f"inning_profile_best_{tag}.csv"
    out_csv = fixed_team_dir / f"fixed9_topk_orders_{tag}.csv"

    top_ops_pos_summary.to_csv(out_ops, index=False, encoding="utf-8-sig")
    slot_freq.to_csv(out_freq, index=False, encoding="utf-8-sig")
    inning_df.to_csv(out_inning, index=False, encoding="utf-8-sig")
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("Saved main TOP-K results:")
    print(" -", out_csv)


if __name__ == "__main__":
    main()