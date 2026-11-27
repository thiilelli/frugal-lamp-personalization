# run_model.py — fait tourner UN modèle sur UNE tâche, pour une liste de conditions.
# Lancé dans un processus séparé par le notebook, avec CUDA_VISIBLE_DEVICES=0 ou 1
# (un modèle par GPU). Écrit les résultats au fur et à mesure : on peut relancer
# après une coupure, les utilisateurs déjà faits sont sautés.

import argparse, os, sys, time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamp_lib as L


def append_rows(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def done_ids(path):
    if not os.path.exists(path):
        return set(), None
    df = pd.read_csv(path, dtype={"user_id": str})
    engine = df["engine"].iloc[0] if len(df) and "engine" in df else None
    return set(df["user_id"].astype(str)), engine


def check_engine(path, existing_engine, engine_name):
    if existing_engine is not None and existing_engine != engine_name:
        raise RuntimeError(f"{path} a été produit avec {existing_engine}, pas {engine_name}. "
                           "Le protocole exige le même moteur pour toutes les conditions d'un modèle.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, choices=list(L.MODELS))
    ap.add_argument("--conditions", required=True, help="ex: k0,bm25_k16,sum")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "transformers"])
    ap.add_argument("--latency_n", type=int, default=0, help="nb d'utilisateurs mesurés en batch 1")
    args = ap.parse_args()

    L.set_seeds()
    W, task, mkey = args.work_dir, args.task, args.model
    conds = args.conditions.split(",")
    meta = L.load_json(f"{W}/prepared/{task}.json")
    users, tags = meta["users"], meta.get("tags")
    ranks = L.load_json(f"{W}/rankings/{task}.json")
    max_new = L.TASKS[task]["max_new_tokens"]
    for c in conds:
        if c not in L.ALL_CONDITIONS + ["rand_k4", "rand_k16"]:
            raise ValueError("condition inconnue : " + c)
        if L.parse_condition(c)[0] == "ctr" and ranks[users[0]["id"]]["ctr"] is None:
            raise ValueError("classement Contriever absent : relancer la section retrieval")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(L.TOKENIZER_NAME)
    engine = L.make_engine(L.MODELS[mkey], prefer=args.engine)
    print(f"[{task} | {mkey}] moteur = {engine.name}", flush=True)
    # échauffement (pas compté) : un prompt court et un long, pour que les noyaux
    # Triton soient compilés avant les mesures (pic de compilation vu au pilote 1)
    engine.generate([L.to_chat(tok, "Hello")], 4)
    engine.generate([L.to_chat(tok, "word " * 3000)] * 4, 8)

    for sub in ["results", "summaries", "latency", "throughput"]:
        os.makedirs(f"{W}/{sub}", exist_ok=True)
    tp_path = f"{W}/throughput/{task}__{mkey}.csv"
    lat_path = f"{W}/latency/{task}__{mkey}.csv"
    lat_done = set()
    if os.path.exists(lat_path):
        lat_done = set(pd.read_csv(lat_path)["condition"])

    def measure_latency(label, prompts, ids, max_tokens, rp=1.0):
        """Latence en batch 1 sur les premiers utilisateurs (coût secondaire, section 7)."""
        if args.latency_n <= 0 or label in lat_done:
            return
        rows = []
        for uid, p in list(zip(ids, prompts))[: args.latency_n]:
            t0 = time.perf_counter()
            (_, n_out), = engine.generate([p], max_tokens, rp)
            rows.append(dict(task=task, model=mkey, engine=engine.name, condition=label,
                             user_id=uid, latency_s=round(time.perf_counter() - t0, 4),
                             n_input_tokens=L.count_tokens(tok, p), n_output_tokens=n_out))
        append_rows(lat_path, rows)

    # ---- 1) Résumés (seulement si une condition "sum..." est demandée) ----
    summaries = {}
    if any(c.startswith("sum") for c in conds):
        s_path = f"{W}/summaries/{task}__{mkey}.csv"
        have, eng = done_ids(s_path)
        check_engine(s_path, eng, engine.name)
        todo = [u for u in users if u["id"] not in have]
        for i in range(0, len(todo), L.CHUNK):
            chunk = todo[i:i + L.CHUNK]
            prompts = [L.to_chat(tok, L.build_summary_message(task, u, ranks[u["id"]])) for u in chunk]
            t0 = time.perf_counter()
            outs = engine.generate(prompts, L.SUMMARY_MAX_TOKENS, L.SUMMARY_REPETITION_PENALTY)
            dt = time.perf_counter() - t0
            rows = []
            for u, p, (txt, n_out) in zip(chunk, prompts, outs):
                rows.append(dict(task=task, model=mkey, engine=engine.name, user_id=u["id"],
                                 summary=txt.strip(), summary_mode=ranks[u["id"]]["summary_mode"],
                                 n_input_tokens=L.count_tokens(tok, p), n_output_tokens=n_out,
                                 batch_time_s=round(dt / len(chunk), 4)))
            append_rows(s_path, rows)
            n_tok = sum(r["n_input_tokens"] for r in rows)
            append_rows(tp_path, [dict(condition="summary_build", n=len(rows), seconds=round(dt, 3),
                                       input_tokens=n_tok, tokens_per_s=round(n_tok / dt, 1))])
            print(f"  résumés {len(have) + i + len(chunk)}/{len(users)}  ({n_tok / dt:.0f} tok/s)", flush=True)
        prompts = [L.to_chat(tok, L.build_summary_message(task, u, ranks[u["id"]])) for u in users]
        measure_latency("summary_build", prompts, [u["id"] for u in users], L.SUMMARY_MAX_TOKENS,
                        L.SUMMARY_REPETITION_PENALTY)
        sdf = pd.read_csv(s_path, dtype={"user_id": str}, keep_default_na=False)
        summaries = dict(zip(sdf["user_id"], sdf["summary"]))

    # ---- 2) Conditions de prédiction ----
    for cond in conds:
        retriever, k, _ = L.parse_condition(cond)
        r_path = f"{W}/results/{task}__{mkey}__{cond}.csv"
        have, eng = done_ids(r_path)
        check_engine(r_path, eng, engine.name)
        todo = [u for u in users if u["id"] not in have]
        print(f"[{cond}] déjà faits : {len(have)}, à faire : {len(todo)}", flush=True)
        for i in range(0, len(todo), L.CHUNK):
            chunk = todo[i:i + L.CHUNK]
            prompts = [L.to_chat(tok, L.build_user_message(task, u, ranks[u["id"]], cond,
                                                           summaries.get(u["id"]))) for u in chunk]
            n_in = [L.count_tokens(tok, p) for p in prompts]
            if max(n_in) + max_new > L.MAX_MODEL_LEN:
                raise ValueError(f"prompt trop long ({max(n_in)} tokens) pour {cond}")
            t0 = time.perf_counter()
            outs = engine.generate(prompts, max_new)
            dt = time.perf_counter() - t0
            rows = []
            for u, n, (txt, n_out) in zip(chunk, n_in, outs):
                pred, valid, score = L.score_one(task, txt, u["gold"], tags)
                row = dict(task=task, model=mkey, engine=engine.name, condition=cond,
                           retriever=retriever or "", k=k, user_id=u["id"], raw_output=txt,
                           prediction=pred, gold=u["gold"], valid=bool(valid), score=score,
                           n_input_tokens=n, n_output_tokens=n_out,
                           batch_time_s=round(dt / len(chunk), 4))
                row.update(L.extra_scores(task, pred, u["gold"], raw=txt))
                rows.append(row)
            append_rows(r_path, rows)
            append_rows(tp_path, [dict(condition=cond, n=len(rows), seconds=round(dt, 3),
                                       input_tokens=sum(n_in),
                                       tokens_per_s=round(sum(n_in) / dt, 1))])
            print(f"  {cond} {len(have) + i + len(chunk)}/{len(users)}  ({sum(n_in) / dt:.0f} tok/s)",
                  flush=True)
        prompts = [L.to_chat(tok, L.build_user_message(task, u, ranks[u["id"]], cond,
                                                       summaries.get(u["id"]))) for u in users]
        measure_latency(cond, prompts, [u["id"] for u in users], max_new)
    print("TERMINÉ", flush=True)


if __name__ == "__main__":
    main()
