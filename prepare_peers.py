"""Run collect_filings.py first, then python prepare_peers.py MODEL TOKENIZER.

Install pandas, scikit-learn, tokenizers and onnxruntime locally.
Download onnx/model_quint8_avx2.onnx and tokenizer.json from
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
"""
import hashlib
import re
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tokenizers import Tokenizer

DATA = Path(__file__).parent / "data"


def embed_batch(descriptions, tokenizer, session):
    # Keep every overflow passage, including the end of long business sections.
    passages = []
    owners = []
    for index, text in enumerate(descriptions):
        first = tokenizer.encode(text)
        parts = [first] + first.overflowing
        passages.extend(parts)
        owners.extend([index] * len(parts))
    vectors = []
    for start in range(0, len(passages), 32):
        batch = passages[start:start + 32]
        width = max(len(item.ids) for item in batch)
        for item in batch:
            item.pad(width)
        ids = np.array([item.ids for item in batch], dtype=np.int64)
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        tokens = session.run(None, dict(input_ids=ids, attention_mask=mask,
                                        token_type_ids=np.zeros_like(ids)))[0]
        # Average real token vectors, excluding padding, then normalize for cosine similarity.
        vectors.append((tokens * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None])
    pooled = np.zeros((len(descriptions), vectors[0].shape[1]), dtype=np.float32)
    np.add.at(pooled, owners, normalize(np.vstack(vectors)))
    return normalize(pooled)


def embed(descriptions, model, vocabulary):
    # Reuse completed vectors when a collection is interrupted or new filings arrive.
    version = hashlib.sha256(Path(model).read_bytes() + Path(vocabulary).read_bytes()).hexdigest()
    folder = Path.home() / ".cache" / "roe-vectors" / version
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / (hashlib.sha256(t.encode()).hexdigest() + ".npy") for t in descriptions]
    pending = {p: t for p, t in zip(paths, descriptions) if not p.exists()}
    tokenizer = Tokenizer.from_file(vocabulary)
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    items = list(pending)
    for start in range(0, len(items), 32):
        batch = items[start:start + 32]
        vectors = embed_batch([pending[p] for p in batch], tokenizer, session)
        for path, vector in zip(batch, vectors):
            temporary = path.with_suffix(".tmp.npy")
            np.save(temporary, vector)
            temporary.replace(path)
    return np.stack([np.load(p) for p in paths])


def business_text(text):
    # Strip introductory issuer names and common boilerplate that can create false matches.
    text = text.lower().replace("together with its subsidiaries,", "")
    text = re.sub(r"^.{1,100}?\s+(?=operates |engages |designs |provides |develops |manufactures |is a |offers |owns |focuses |sells |distributes )", "", text)
    text = re.sub(r"^.{1,80}?\b(?:inc|corp|corporation|ltd|plc|limited)\b[., ]+", "", text)
    text = re.sub(r"\s+(?:primarily )?in (?:the )?(?:united states|americas|north america|canada|europe|asia pacific)\b[^.]*", "", text)
    return re.sub(r"\b(?:internationally|worldwide|company|operates|segments|engages)\b", "", text)


def prepare(model, vocabulary, *tickers):
    companies = pd.read_csv(DATA / "companies.csv.gz", dtype=str).fillna("")
    if tickers:
        companies = companies[companies.tic.isin(tickers)].copy()
    cache = Path.home() / ".cache" / "roe-filings-v2"
    records = []
    for row in companies.itertuples():
        path = cache / (row.gvkey + ".json")
        record = dict(source="Compustat", filed="", url="", description=business_text(row.busdesc))
        if path.exists():
            record = json.loads(path.read_text(encoding="utf8"))
        record["gvkey"] = row.gvkey
        records.append(record)
    profiles = pd.DataFrame(records).set_index("gvkey")
    profiles["words"] = profiles.description.str.split().str.len()
    companies = companies.join(profiles, on="gvkey").query("words > 0").sort_values("gvkey")
    keys = companies.gvkey.to_numpy()
    descriptions = companies.description.tolist()
    words = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                            dtype=np.float32).fit_transform(descriptions)
    meanings = embed(descriptions, model, vocabulary)
    batches = []
    # Compare text-only and industry-weighted rankings on the same candidate universe.
    review = {"NVDA", "IBM", "AAPL", "META", "KO", "F", "NVT", "TGT", "AMD"}
    tickers_by_row = companies.tic.to_numpy()
    # Score in blocks so we never store the full company-by-company matrix.
    for start in range(0, len(keys), 128):
        block = slice(start, start + 128)
        lexical = (words[block] @ words.T).toarray()
        semantic = meanings[block] @ meanings.T
        # Give partial credit for each shared level of the GICS hierarchy.
        codes = companies.gsubind
        industry = np.zeros_like(lexical)
        for length in (2, 4, 6, 8):
            prefix = codes.str[:length].to_numpy()
            industry += .25 * ((prefix[block, None] == prefix) & (prefix != ""))
        scores = .4 * lexical + .4 * semantic + .2 * industry
        rows = np.arange(len(scores))
        scores[rows, start + rows] = -np.inf
        best = np.argsort(-scores, axis=1, kind="stable")[:, :25]
        for offset, ticker in enumerate(tickers_by_row[block]):
            if ticker in review:
                text_scores = lexical[offset] + semantic[offset]
                text_scores[start + offset] = -np.inf
                plain = np.argsort(-text_scores)[:5]
                print(ticker, "text", tickers_by_row[plain], "weighted", tickers_by_row[best[offset, :5]], flush=True)
        rows = rows[:, None]
        batches.append(pd.DataFrame({
            "gvkey": np.repeat(keys[block], best.shape[1]), "peer": keys[best].ravel(),
            "tfidf": lexical[rows, best].ravel(), "bert": semantic[rows, best].ravel(),
            "gics": industry[rows, best].ravel(),
            "score": scores[rows, best].ravel(),
        }))
    if tickers:
        results = pd.concat(batches)
        names = companies.set_index("gvkey").tic
        for key, group in results.groupby("gvkey"):
            print(names[key], group.peer.head(5).map(names).tolist())
        return
    profiles.drop(columns="description").to_csv(DATA / "profiles.csv.gz")
    output = DATA / "competitors.csv.gz"
    temporary = output.with_suffix(".tmp.gz")
    pd.concat(batches).to_csv(temporary, index=False, float_format="%.5f")
    temporary.replace(output)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
