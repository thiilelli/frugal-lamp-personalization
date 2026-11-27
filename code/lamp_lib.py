# lamp_lib.py — bibliothèque du projet « Frugal LLM Personalization »
# Toutes les fonctions utilisées par le notebook et par run_model.py.
# Protocole de référence : claude/etape2_protocole.md (v2).

import json, os, re, random, time, urllib.request
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# 1. CONSTANTES DU PROTOCOLE (ne pas modifier sans noter un écart, section 11)
# ---------------------------------------------------------------------------
SEED = 42
MIN_PROFILE = 16          # filtre : au moins 16 items de profil
MAX_ITEM_TOKENS = 256     # troncature de chaque item (tokenizer Qwen2.5)
MAX_QUERY_TOKENS = 512    # troncature de la requête
KS = [1, 2, 4, 8, 16]     # valeurs de k (k=0 = condition "k0")
SUMMARY_ITEMS = 16        # nombre d'items donnés au modèle pour écrire le résumé
SUMMARY_MAX_TOKENS = 160  # longueur max du résumé
SUMMARY_REPETITION_PENALTY = 1.1  # résumés seulement (boucles de répétition au pilote 1)
MAX_MODEL_LEN = 6144      # longueur max de contexte demandée à vLLM
CHUNK = 50                # on écrit le CSV tous les 50 utilisateurs

MODELS = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "3B":   "Qwen/Qwen2.5-3B-Instruct",
}
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # même tokenizer pour les 3 tailles
CONTRIEVER_NAME = "facebook/contriever"

BASE_URL = "https://ciir.cs.umass.edu/downloads/LaMP/time"
TASKS = {
    # text = champ texte de l'item (indexé + tronqué) ; label = champ réponse de l'item
    # marker = ce qui sépare l'instruction LaMP de la requête dans "input"
    "LaMP_2": dict(url=f"{BASE_URL}/LaMP_2/new/dev", text="description", label="tag",
                   marker="description:", max_new_tokens=8),
    "LaMP_3": dict(url=f"{BASE_URL}/LaMP_3/dev", text="text", label="score",
                   marker="review:", max_new_tokens=4),
    "LaMP_5": dict(url=f"{BASE_URL}/LaMP_5/dev", text="abstract", label="title",
                   marker="paper:", max_new_tokens=32),
}

ALL_CONDITIONS = (["k0"] + [f"bm25_k{k}" for k in KS] + [f"ctr_k{k}" for k in KS]
                  + ["sum", "sum_bm25_k1"])


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 2. CHARGEMENT DE LaMP
# ---------------------------------------------------------------------------
def download_task(task, data_dir):
    """Télécharge dev_questions.json et dev_outputs.json (une seule fois)."""
    out = os.path.join(data_dir, task)
    os.makedirs(out, exist_ok=True)
    for name in ["dev_questions.json", "dev_outputs.json"]:
        path = os.path.join(out, name)
        if not os.path.exists(path):
            url = f"{TASKS[task]['url']}/{name}"
            print("Téléchargement", url)
            urllib.request.urlretrieve(url, path)
    return out


def load_task(task, data_dir):
    """Renvoie une liste d'exemples {id, input, profile, gold}.
    Vérifie que les champs attendus existent ; sinon, s'arrête en affichant
    les vrais noms de champs (pour corriger TASKS)."""
    d = download_task(task, data_dir)
    questions = load_json(os.path.join(d, "dev_questions.json"))
    outputs = load_json(os.path.join(d, "dev_outputs.json"))
    golds = outputs["golds"] if isinstance(outputs, dict) else outputs
    gold_by_id = {str(g["id"]): g["output"] for g in golds}
    cfg = TASKS[task]
    first = questions[0]
    item_keys = set(first["profile"][0].keys())
    missing = {cfg["text"], cfg["label"]} - item_keys
    if missing or "input" not in first:
        raise KeyError(f"{task}: champs manquants {missing}. Champs exemple: {list(first)}; "
                       f"champs item: {sorted(item_keys)}")
    data = []
    for q in questions:
        data.append(dict(id=str(q["id"]), input=q["input"], profile=q["profile"],
                         gold=gold_by_id[str(q["id"])]))
    return data


def describe_task(data, task):
    """Petit résumé lisible pour vérifier le format (section 12 du protocole)."""
    ex = data[0]
    sizes = [len(x["profile"]) for x in data]
    info = dict(task=task, n_dev=len(data),
                example_keys=sorted(ex.keys()),
                item_keys=sorted(ex["profile"][0].keys()),
                items_have_date=all("date" in it for it in ex["profile"]),
                input_example=ex["input"][:400],
                gold_example=ex["gold"],
                profile_size_mean=float(np.mean(sizes)),
                profile_size_median=float(np.median(sizes)))
    if task == "LaMP_2":
        info["tags_from_input"] = parse_lamp2_tags(ex["input"])
        info["distinct_gold_tags"] = sorted({x["gold"] for x in data})
    return info


def parse_lamp2_tags(text):
    """Lit la liste des tags écrite dans l'instruction LaMP-2 : 'tags: [a, b, ...]'."""
    m = re.search(r"tags:\s*\[(.*?)\]", text, flags=re.S)
    if not m:
        return None
    return [t.strip().strip("'\"") for t in m.group(1).split(",") if t.strip()]


def split_input(inp, marker):
    """Sépare l'instruction LaMP (préfixe) de la requête (texte après le marqueur)."""
    i = inp.rfind(marker)
    if i < 0:
        return "", inp.strip(), False
    return inp[: i + len(marker)], inp[i + len(marker):].strip(), True


# ---------------------------------------------------------------------------
# 3. SÉLECTION DES UTILISATEURS (filtre >= 16 items + tirage aléatoire)
# ---------------------------------------------------------------------------
N_TUNING = 20  # utilisateurs de mise au point (pilotes), exclus de l'évaluation


def select_users(data, n, seed=SEED, role="eval"):
    """role="tuning" : les 20 utilisateurs de mise au point (identiques au pilote 1).
    role="eval"   : n utilisateurs tirés parmi les éligibles RESTANTS (disjoints du jeu de mise au point)."""
    sizes = np.array([len(x["profile"]) for x in data])
    eligible = [x for x in data if len(x["profile"]) >= MIN_PROFILE]
    tuning = random.Random(seed).sample(eligible, min(N_TUNING, len(eligible)))
    if role == "tuning":
        chosen = tuning
    elif role == "low8":   # analyse secondaire : profils de 8 à 15 items (exclus du filtre principal)
        low = [x for x in data if 8 <= len(x["profile"]) < MIN_PROFILE]
        chosen = random.Random(seed + 2).sample(low, min(n, len(low)))
        print(f"{len(low)} utilisateurs ont 8 à 15 items ; {len(chosen)} retenus")
    else:
        t_ids = {x["id"] for x in tuning}
        rest = [x for x in eligible if x["id"] not in t_ids]
        if len(rest) < n:
            print(f"ATTENTION : seulement {len(rest)} utilisateurs éligibles hors mise au point (< {n})")
        chosen = random.Random(seed + 1).sample(rest, min(n, len(rest)))
    elig_sizes = np.array([len(x["profile"]) for x in eligible])
    stats = dict(n_dev=len(data), n_eligible=len(eligible),
                 n_excluded=len(data) - len(eligible),
                 pct_excluded=round(100 * (len(data) - len(eligible)) / len(data), 2),
                 n_tuning_reserved=len(tuning), role=role, n_sampled=len(chosen),
                 profile_size_before=dict(mean=float(sizes.mean()),
                                          median=float(np.median(sizes)),
                                          min=int(sizes.min()), max=int(sizes.max())),
                 profile_size_after=dict(mean=float(elig_sizes.mean()),
                                         median=float(np.median(elig_sizes)),
                                         min=int(elig_sizes.min()), max=int(elig_sizes.max()))
                 if len(eligible) else None)
    return chosen, stats


# ---------------------------------------------------------------------------
# 4. TRONCATURE (une seule fois, avec le tokenizer Qwen2.5)
# ---------------------------------------------------------------------------
def truncate_text(tok, text, max_tokens):
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, False, len(ids)
    return tok.decode(ids[:max_tokens]), True, max_tokens


def prepare_users(users, task, tok):
    """Construit la version « propre » de chaque utilisateur :
    requête tronquée, items tronqués (texte), label inchangé.
    Renvoie (liste préparée, statistiques de troncature)."""
    cfg = TASKS[task]
    n_items = n_trunc = n_q_trunc = n_no_marker = 0
    item_tokens = []
    prepared = []
    for u in users:
        prefix, query, found = split_input(u["input"], cfg["marker"])
        n_no_marker += (not found)
        query, qt, _ = truncate_text(tok, query, MAX_QUERY_TOKENS)
        n_q_trunc += qt
        items = []
        for it in u["profile"]:
            txt, t, ntok = truncate_text(tok, str(it[cfg["text"]]), MAX_ITEM_TOKENS)
            n_items += 1
            n_trunc += t
            item_tokens.append(ntok)
            items.append(dict(text=txt, label=str(it[cfg["label"]]), date=it.get("date")))
        prepared.append(dict(id=u["id"], prefix=prefix, query=query,
                             gold=str(u["gold"]), items=items))
    stats = dict(task=task, n_users=len(users), n_items=n_items, n_items_truncated=n_trunc,
                 pct_items_truncated=round(100 * n_trunc / max(n_items, 1), 2),
                 item_text_tokens_mean=float(np.mean(item_tokens)) if item_tokens else 0,
                 n_queries_truncated=n_q_trunc, n_queries_without_marker=n_no_marker)
    return prepared, stats


# ---------------------------------------------------------------------------
# 5. RETRIEVAL : BM25, Contriever, aléatoire, et choix des items du résumé
# ---------------------------------------------------------------------------
def _words(text):
    return re.findall(r"\w+", text.lower())


def bm25_rank(query, docs, top=max(KS)):
    from rank_bm25 import BM25Okapi
    corpus = [_words(d) or ["_vide_"] for d in docs]
    scores = BM25Okapi(corpus).get_scores(_words(query))
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))  # égalité -> ordre d'origine
    return order[:top]


class Contriever:
    """Encodeur facebook/contriever : moyenne des vecteurs de tokens (mean pooling)."""
    def __init__(self, device):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(CONTRIEVER_NAME)
        self.model = AutoModel.from_pretrained(CONTRIEVER_NAME).to(device).eval()

    def encode(self, texts, bs=64):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = self.tok(texts[i:i + bs], padding=True, truncation=True,
                             max_length=512, return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1)).float().cpu())
        return torch.cat(out).numpy()

    def rank(self, query, docs, top=max(KS)):
        q = self.encode([query])[0]
        D = self.encode(docs)
        scores = D @ q
        order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
        return order[:top]


def summary_items(user, seed=SEED):
    """16 items les plus récents si les items ont une date, sinon 16 au hasard (graine fixe)."""
    items = user["items"]
    dates = [it.get("date") for it in items]
    if all(d is not None for d in dates):
        import pandas as pd
        parsed = pd.to_datetime(pd.Series(dates), errors="coerce")
        if parsed.notna().all():
            order = sorted(range(len(items)), key=lambda i: (parsed[i], i), reverse=True)
            return order[:SUMMARY_ITEMS], "recency"
    rng = random.Random(f"{seed}-{user['id']}")
    return rng.sample(range(len(items)), min(SUMMARY_ITEMS, len(items))), "random"


def compute_rankings(prepared, contriever=None, seed=SEED):
    """Pour chaque utilisateur : top-16 BM25, top-16 Contriever, 16 aléatoires,
    items du résumé. Calculé une seule fois, partagé par tous les modèles."""
    out = {}
    for u in prepared:
        docs = [it["text"] for it in u["items"]]
        rng = random.Random(f"rand-{seed}-{u['id']}")
        s_idx, s_mode = summary_items(u, seed)
        out[u["id"]] = dict(
            bm25=bm25_rank(u["query"], docs),
            ctr=contriever.rank(u["query"], docs) if contriever else None,
            rand=rng.sample(range(len(docs)), min(max(KS), len(docs))),
            summary=s_idx, summary_mode=s_mode)
    return out


# ---------------------------------------------------------------------------
# 6. PROMPTS
# ---------------------------------------------------------------------------
SYSTEM = "You are a helpful assistant."

SUMMARY_INSTR = {
    "LaMP_2": ("Describe this user's movie tagging habits: which kinds of movies they "
               "associate with which tags."),
    "LaMP_3": ("Describe how this user rates products: their typical scores and what "
               "leads them to give high or low scores."),
    "LaMP_5": ("Describe this author's style for paper titles: typical length, "
               "structure and frequent words."),
}


def format_item(task, it):
    if task == "LaMP_2":
        return f'- the tag for the movie "{it["text"]}" is "{it["label"]}"'
    if task == "LaMP_3":
        return f'- {it["label"]} is the score for "{it["text"]}"'
    if task == "LaMP_5":
        return f'- "{it["label"]}" is the title for "{it["text"]}"'
    raise ValueError(task)


def parse_condition(cond):
    """'bm25_k4' -> ('bm25', 4, False) ; 'sum_bm25_k1' -> ('bm25', 1, True) ; 'k0' -> (None, 0, False)."""
    use_sum = cond.startswith("sum")
    m = re.search(r"(bm25|ctr|rand)_k(\d+)$", cond)
    if m:
        return m.group(1), int(m.group(2)), use_sum
    return None, 0, use_sum


def build_user_message(task, user, ranking, cond, summary=None):
    retriever, k, use_sum = parse_condition(cond)
    parts = []
    if use_sum:
        if summary is None:
            raise ValueError("résumé manquant pour " + user["id"])
        parts.append("Here is a summary of this user's past behaviour:\n" + summary.strip())
    if k > 0:
        idx = ranking[retriever][:k]   # du plus pertinent au moins pertinent
        lines = [format_item(task, user["items"][i]) for i in idx]
        parts.append("Here are some past examples from this user's history:\n" + "\n".join(lines))
    parts.append(user["prefix"] + " " + user["query"] if user["prefix"] else user["query"])
    return "\n\n".join(parts)


def build_summary_message(task, user, ranking):
    lines = [format_item(task, user["items"][i]) for i in ranking["summary"]]
    return ("Below are past examples from one user's history:\n" + "\n".join(lines) + "\n\n"
            + SUMMARY_INSTR[task]
            + " Do not copy or quote the examples. Write one short paragraph of at most 80 words.")


def to_chat(tok, user_msg):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def count_tokens(tok, prompt):
    return len(tok.encode(prompt, add_special_tokens=False))


# ---------------------------------------------------------------------------
# 7. MOTEURS DE GÉNÉRATION : vLLM (prioritaire) ou transformers (repli)
# ---------------------------------------------------------------------------
class VLLMEngine:
    name = "vllm"

    def __init__(self, model_name):
        from vllm import LLM
        self.llm = LLM(model=model_name, dtype="float16", seed=SEED,
                       max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.85)

    def generate(self, prompts, max_new_tokens, repetition_penalty=1.0):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                            repetition_penalty=repetition_penalty)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outs]


class HFEngine:
    name = "transformers"

    def __init__(self, model_name, token_budget=24000):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16).to("cuda").eval()
        self.token_budget = token_budget  # nb max de tokens (padding compris) par lot

    def generate(self, prompts, max_new_tokens, repetition_penalty=1.0):
        torch = self.torch
        lens = [len(self.tok.encode(p, add_special_tokens=False)) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: lens[i])
        results = [None] * len(prompts)
        i = 0
        while i < len(order):
            j = i
            while j < len(order) and (j - i + 1) * (lens[order[j]] + max_new_tokens) <= self.token_budget:
                j += 1
            j = max(j, i + 1)
            batch = order[i:j]
            enc = self.tok([prompts[b] for b in batch], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          repetition_penalty=repetition_penalty,
                                          pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for b, row in zip(batch, new):
                ids = [t for t in row.tolist() if t != self.tok.pad_token_id]
                if self.tok.eos_token_id in ids:
                    ids = ids[: ids.index(self.tok.eos_token_id)]
                results[b] = (self.tok.decode(ids, skip_special_tokens=True), len(ids))
            i = j
        return results


def make_engine(model_name, prefer="vllm"):
    if prefer == "vllm":
        try:
            return VLLMEngine(model_name)
        except Exception as e:  # installation ou chargement impossible -> repli
            print("vLLM indisponible, repli sur transformers :", repr(e)[:300])
    return HFEngine(model_name)


# ---------------------------------------------------------------------------
# 8. MÉTRIQUES (par exemple) — l'agrégation et les IC sont faits à l'étape 6
# ---------------------------------------------------------------------------
def _norm(s):
    s = s.strip().lower()
    s = s.strip(" \t\n\"'`.:;,!")
    return re.sub(r"\s+", " ", s)


_ROUGE = None


def score_one(task, pred, gold, tags=None):
    """Renvoie (prédiction normalisée, valide, score).
    LaMP_2 : score = 1/0 (exact) ; LaMP_3 : score = erreur absolue ; LaMP_5 : ROUGE-L F."""
    global _ROUGE
    if task == "LaMP_2":
        p = _norm(pred)
        valid = p in {_norm(t) for t in tags}
        return p, valid, float(valid and p == _norm(gold))
    if task == "LaMP_3":
        m = re.search(r"[1-5]", pred)
        valid = m is not None
        p = int(m.group(0)) if valid else 3          # règle fixée : invalide -> 3
        return p, valid, float(abs(p - float(gold)))
    if task == "LaMP_5":
        _init_rouge()
        p = clean_title(pred)
        valid = len(p) > 0
        return p, valid, float(_ROUGE.score(gold, p)["rougeL"].fmeasure)
    raise ValueError(task)


def _init_rouge():
    global _ROUGE
    if _ROUGE is None:
        from rouge_score import rouge_scorer
        _ROUGE = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)


_TITLE_PREFIX = re.compile(r"^\s*(?:paper\s+)?title\s*[:\-–]\s*", flags=re.I)


def clean_title(raw):
    """LaMP-5 : garde seulement le titre. Règle fixe, la même pour tous les modèles :
    1) retire le gras markdown (** ou __) ; 2) garde la première ligne non vide ;
    3) retire un préfixe « Title: » ; 4) retire guillemets et espaces autour."""
    t = str(raw).replace("**", "").replace("__", "")
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    t = lines[0] if lines else ""
    t = _TITLE_PREFIX.sub("", t)
    return t.strip().strip("\"'“”‘’`").strip()


def extra_scores(task, pred, gold, raw=None):
    """Métriques secondaires par exemple. LaMP_5 : ROUGE-1 (titre nettoyé) et, pour
    comparaison avec le script officiel LaMP, ROUGE-1/L sur la sortie brute (espaces retirés)."""
    if task == "LaMP_5":
        _init_rouge()
        out = dict(rouge1=float(_ROUGE.score(gold, str(pred))["rouge1"].fmeasure))
        if raw is not None:
            r = _ROUGE.score(gold, str(raw).strip())
            out.update(rouge1_raw=float(r["rouge1"].fmeasure), rougeL_raw=float(r["rougeL"].fmeasure))
        return out
    return {}


def summarize_condition(task, rows, tags=None):
    """Résumé rapide d'une condition (pour le rapport du pilote)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    res = dict(n=len(df), invalid_rate=round(1 - df["valid"].mean(), 4),
               mean_input_tokens=round(df["n_input_tokens"].mean(), 1),
               mean_output_tokens=round(df["n_output_tokens"].mean(), 1))
    if task == "LaMP_2":
        from sklearn.metrics import f1_score
        res["accuracy"] = round(df["score"].mean(), 4)
        preds = [p if p in tags else "__invalid__" for p in df["prediction"].astype(str)]
        res["f1_macro"] = round(f1_score(df["gold"].astype(str).str.lower(), preds,
                                         labels=[t.lower() for t in tags], average="macro",
                                         zero_division=0), 4)
    elif task == "LaMP_3":
        res["mae"] = round(df["score"].mean(), 4)
        res["rmse"] = round(float(np.sqrt((df["score"] ** 2).mean())), 4)
    else:
        res["rougeL"] = round(df["score"].mean(), 4)
        res["rouge1"] = round(df["rouge1"].mean(), 4)
    return res
