"""Refresh offline with python prepare_peers.py MODEL TOKENIZER.

Install pandas, scikit-learn, tokenizers and onnxruntime locally.
Download onnx/model_quint8_avx2.onnx and tokenizer.json from
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
"""
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tokenizers import Tokenizer

DATA = Path(__file__).parent / "data"


def embed(descriptions, model, vocabulary):
    tokenizer = Tokenizer.from_file(vocabulary)
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    vectors = []
    for start in range(0, len(descriptions), 64):
        batch = tokenizer.encode_batch(descriptions[start:start + 64])
        ids = np.array([item.ids for item in batch], dtype=np.int64)
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        tokens = session.run(None, dict(input_ids=ids, attention_mask=mask,
                                        token_type_ids=np.zeros_like(ids)))[0]
        # Average real token vectors, excluding padding, then normalize for cosine similarity.
        vectors.append((tokens * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None])
    return normalize(np.vstack(vectors).astype(np.float32))


def business_text(text):
    # Strip introductory issuer names and common boilerplate that can create false matches.
    text = text.lower().replace("together with its subsidiaries,", "")
    text = re.sub(r"^.{1,100}?\s+(?=operates |engages |designs |provides |develops |manufactures |is a |offers |owns |focuses |sells |distributes )", "", text)
    text = re.sub(r"^.{1,80}?\b(?:inc|corp|corporation|ltd|plc|limited)\b[., ]+", "", text)
    text = re.sub(r"\s+(?:primarily )?in (?:the )?(?:united states|americas|north america|canada|europe|asia pacific)\b[^.]*", "", text)
    return re.sub(r"\b(?:internationally|worldwide|company|operates|segments|engages)\b", "", text)


def prepare(model, vocabulary):
    companies = pd.read_csv(DATA / "companies.csv.gz", dtype=str).fillna("")
    companies = companies[companies.busdesc.str.strip().ne("")].sort_values("gvkey")
    keys = companies.gvkey.to_numpy()
    descriptions = companies.busdesc.map(business_text).tolist()
    words = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                            dtype=np.float32).fit_transform(descriptions)
    meanings = embed(descriptions, model, vocabulary)
    batches = []
    # Score in blocks so we never store the full company-by-company matrix.
    for start in range(0, len(keys), 128):
        block = slice(start, start + 128)
        lexical = (words[block] @ words.T).toarray()
        semantic = meanings[block] @ meanings.T
        scores = (lexical + semantic) / 2
        rows = np.arange(len(scores))
        scores[rows, start + rows] = -np.inf
        best = np.argsort(-scores, axis=1, kind="stable")[:, :25]
        rows = rows[:, None]
        batches.append(pd.DataFrame({
            "gvkey": np.repeat(keys[block], best.shape[1]), "peer": keys[best].ravel(),
            "tfidf": lexical[rows, best].ravel(), "bert": semantic[rows, best].ravel(),
            "score": scores[rows, best].ravel(),
        }))
    output = DATA / "competitors.csv.gz"
    temporary = output.with_suffix(".tmp.gz")
    pd.concat(batches).to_csv(temporary, index=False, float_format="%.5f")
    temporary.replace(output)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
