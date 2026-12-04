"""The page store, the page system's loading, the FAISS baseline and gold-path recall.

Protocol: notes/protocol.md, tenth note of 2026-11-30.
  * A page: the kb.txt triples touching one anchor entity, sorted by (relation id, anchor as head
    before anchor as tail, other entity id), cut into consecutive pages of at most 64. A self-loop
    (head = tail) touches its anchor once and is stored once.
  * The store keeps, as .npy arrays: page anchors, page offsets, the pages' triples (kb.txt ids), each
    entity's first page, a relation mask per page, the entity states and the rank-r factors U, V.
  * A step is (relation, +1 forward / -1 backward); x_0 = psi_topic, x_j = U_{s_j} x_{j-1}, with U_r^T
    for a backward step (the model's score is ||U_r psi_h - psi_t||, U_r orthogonal).
  * Page loading, FAISS keys and queries, and recall: as the note defines them; see each function.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PAGE_SIZE = 64
# qtype entity type -> relation; every label step has `movie` on one side (tenth note).
TYPE_RELATION = {"actor": "starred_actors", "director": "directed_by", "writer": "written_by",
                 "year": "release_year", "genre": "has_genre", "language": "in_language", "tag": "has_tags",
                 "tags": "has_tags", "imdbrating": "has_imdb_rating", "imdbvotes": "has_imdb_votes"}
ARRAYS = ("anchor", "offsets", "triples", "entity_pages", "relation_mask", "states", "U", "V")
QUERY_SETS = ("a", "b", "c")       # x_0 only; x_0..x_{h-1}; x_0..x_h


# ---------------------------------------------------------------------------- labels and steps

def label_steps(label: str, relations: list[str]) -> list[tuple[int, int]]:
    """`movie_to_actor_to_movie` -> [(starred_actors, +1), (starred_actors, -1)]."""
    rid = {r: i for i, r in enumerate(relations)}
    types = label.split("_to_")
    steps = []
    for a, b in zip(types, types[1:]):
        if a == "movie" and b != "movie":
            steps.append((rid[TYPE_RELATION[b]], +1))
        elif b == "movie" and a != "movie":
            steps.append((rid[TYPE_RELATION[a]], -1))
        else:
            raise ValueError(f"{label}: step {a}->{b} has no movie side")
    if not steps:
        raise ValueError(f"{label}: no steps")
    return steps


# ---------------------------------------------------------------------------- building the store

def build_pages(triples: np.ndarray, num_entities: int, num_relations: int, page_size: int = PAGE_SIZE) -> dict:
    """Page arrays from (n, 3) id triples; every entity must touch at least one triple."""
    triples = np.asarray(triples, dtype=np.int64)
    h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
    loop = h == t
    anchor = np.concatenate([h, t[~loop]])
    rel = np.concatenate([r, r[~loop]])
    role = np.concatenate([np.zeros(len(h), np.int64), np.ones(int((~loop).sum()), np.int64)])
    other = np.concatenate([t, h[~loop]])
    rows = np.concatenate([triples, triples[~loop]])
    order = np.lexsort((other, role, rel, anchor))
    anchor, rel, rows = anchor[order], rel[order], rows[order]
    counts = np.bincount(anchor, minlength=num_entities)
    if (counts == 0).any():
        raise ValueError(f"{int((counts == 0).sum())} entities touch no triple")
    pages_per = -(-counts // page_size)
    entity_pages = np.concatenate([[0], np.cumsum(pages_per)])
    first_slot = np.concatenate([[0], np.cumsum(counts)])[:-1]
    pos = np.arange(len(anchor)) - first_slot[anchor]
    page = entity_pages[anchor] + pos // page_size
    n_pages = int(entity_pages[-1])
    sizes = np.bincount(page, minlength=n_pages)
    mask = np.zeros(n_pages, dtype=np.int64)
    np.bitwise_or.at(mask, page, np.left_shift(1, rel))
    if num_relations > 63:
        raise ValueError("the relation mask holds at most 63 relations")
    return dict(anchor=np.repeat(np.arange(num_entities), pages_per).astype(np.int32),
                offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                triples=rows.astype(np.int32), entity_pages=entity_pages.astype(np.int64),
                relation_mask=mask)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_store(out: Path, arrays: dict, meta: dict) -> dict:
    """Write each array as .npy and a manifest with their raw sha256; refuses an existing store."""
    out = Path(out)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out / 'manifest.json'} exists: the store is written once")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ARRAYS:
        path = out / f"{name}.npy"
        np.save(path, np.ascontiguousarray(arrays[name]))
        files[name] = dict(file=path.name, shape=list(arrays[name].shape), dtype=str(arrays[name].dtype),
                           bytes=path.stat().st_size, sha256=file_sha256(path))
    manifest = dict(meta, arrays=files, bytes_on_disk=sum(f["bytes"] for f in files.values()))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    return manifest


@dataclass
class PageStore:
    anchor: np.ndarray
    offsets: np.ndarray
    triples: np.ndarray
    entity_pages: np.ndarray
    relation_mask: np.ndarray
    states: np.ndarray
    U: np.ndarray
    V: np.ndarray
    manifest: dict

    @property
    def num_pages(self) -> int:
        return len(self.anchor)

    def page(self, p: int) -> np.ndarray:
        return self.triples[self.offsets[p]:self.offsets[p + 1]]

    def union(self, pages) -> np.ndarray:
        pages = list(pages)
        if not pages:
            return np.zeros((0, 3), dtype=self.triples.dtype)
        return np.concatenate([self.page(p) for p in pages])

    def pages_of(self, e: int) -> range:
        return range(int(self.entity_pages[e]), int(self.entity_pages[e + 1]))

    def pages_with(self, e: int, r: int) -> list[int]:
        """e's pages holding a triple of relation r, in page order."""
        return [p for p in self.pages_of(e) if (int(self.relation_mask[p]) >> r) & 1]

    def rotations(self) -> np.ndarray:
        """(R, n_blocks, b, b) orthogonal blocks, from the frozen rtvm.rotations code."""
        import torch

        from rtvm.rotations import cayley, lowrank_skew
        with torch.no_grad():
            return cayley(lowrank_skew(torch.from_numpy(np.array(self.U)), torch.from_numpy(np.array(self.V)))).numpy()


def read_store(path: Path, verify: bool = True) -> PageStore:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    arrays = {}
    for name in ARRAYS:
        f = path / manifest["arrays"][name]["file"]
        if verify and file_sha256(f) != manifest["arrays"][name]["sha256"]:
            raise ValueError(f"{f} does not match {path / 'manifest.json'}")
        arrays[name] = np.load(f, mmap_mode="r")
    return PageStore(**arrays, manifest=manifest)


# ---------------------------------------------------------------------------- predicted states

def predicted_states(states: np.ndarray, rotations: np.ndarray, topic: int, steps) -> np.ndarray:
    """(h + 1, d): x_0 = psi_topic, x_j = U_{s_j} x_{j-1} (U^T for a backward step)."""
    n_blocks, b = rotations.shape[1], rotations.shape[-1]
    x = np.asarray(states[topic], dtype=np.float64)
    out = [x]
    for r, direction in steps:
        R = rotations[r].astype(np.float64)
        if direction < 0:
            R = R.transpose(0, 2, 1)
        x = np.einsum("nij,nj->ni", R, x.reshape(n_blocks, b)).reshape(-1)
        out.append(x)
    return np.stack(out)


def split_budget(total: int, parts: int) -> list[int]:
    """As even as possible, earlier parts taking the remainder."""
    if parts <= 0:
        return []
    q, rem = divmod(max(total, 0), parts)
    return [q + (i < rem) for i in range(parts)]


# ---------------------------------------------------------------------------- the page system

def _reached(triples: np.ndarray, frontier: np.ndarray, step) -> np.ndarray:
    r, direction = step
    rows = triples[triples[:, 1] == r]
    src, dst = (rows[:, 0], rows[:, 2]) if direction > 0 else (rows[:, 2], rows[:, 0])
    return np.unique(dst[np.isin(src, frontier)])


def load_pages(store: PageStore, x: np.ndarray, topic: int, steps, k: int, order: str = "distance") -> list[int]:
    """The page system's loading (tenth note); x = predicted_states(...). At most k pages.
    order="entity_id" ranks each level's candidates by entity id alone, with no state or rotation (the
    fifteenth note's entity-id run); x is then not read."""
    if order not in ("distance", "entity_id"):
        raise ValueError("order must be 'distance' or 'entity_id'")
    h = len(steps)
    level0 = store.pages_with(topic, steps[0][0]) or [store.pages_of(topic)[0]]
    loaded = level0[:k]
    taken = set(loaded)
    budgets = split_budget(k - len(loaded), h - 1)
    frontier = np.array([topic])
    carry = 0
    for j in range(1, h):
        budget = budgets[j - 1] + carry
        cand = _reached(store.union(loaded), frontier, steps[j - 1])     # sorted by id (np.unique)
        if len(cand) and order == "distance":
            dist = np.linalg.norm(np.asarray(store.states[cand], dtype=np.float64) - x[j], axis=1)
            cand = cand[np.lexsort((cand, dist))]
        new, ents = [], []
        for e in cand:
            if len(new) >= budget:
                break
            ps = [p for p in store.pages_with(int(e), steps[j][0]) if p not in taken][:budget - len(new)]
            if ps:
                new += ps
                taken.update(ps)
                ents.append(int(e))
        carry = budget - len(new)
        loaded += new
        frontier = np.array(ents, dtype=np.int64)
    return loaded


# ---------------------------------------------------------------------------- the FAISS baseline

def page_keys(store: PageStore) -> np.ndarray:
    """(P, d) float32: the mean state of the distinct entities in each page's triples."""
    states = np.asarray(store.states, dtype=np.float64)
    keys = np.empty((store.num_pages, states.shape[1]), dtype=np.float32)
    for p in range(store.num_pages):
        ents = np.unique(store.page(p)[:, [0, 2]])
        keys[p] = states[ents].mean(axis=0)
    return keys


def flat_index(keys: np.ndarray):
    import faiss
    index = faiss.IndexFlatL2(keys.shape[1])
    index.add(np.ascontiguousarray(keys, dtype=np.float32))
    return index


def query_vectors(x: np.ndarray, query_set: str) -> np.ndarray:
    h = len(x) - 1
    return {"a": x[:1], "b": x[:max(h, 1)], "c": x}[query_set]


def take_pages(nn: np.ndarray, k: int) -> list[int]:
    """Exactly k distinct pages from each query's nearest pages (rows of nn, nearest first, at least k
    columns): k split over the queries, each taking its nearest pages not yet taken. A query's share
    plus the pages taken before it is at most k, so its k nearest always suffice."""
    out, taken = [], set()
    for row, n in zip(nn, split_budget(k, len(nn))):
        got = [int(p) for p in row[:k] if p >= 0 and int(p) not in taken][:n]
        out += got
        taken.update(got)
    return out


def faiss_pages(index, queries: np.ndarray, k: int) -> list[int]:
    _, nn = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    return take_pages(nn, k)


# ---------------------------------------------------------------------------- recall

def relation_adjacency(triples: np.ndarray, relations=None) -> dict:
    """{r: {e: set of entities joined to e by a triple of relation r, in either direction}}."""
    triples = np.asarray(triples)
    keep = slice(None) if relations is None else np.isin(triples[:, 1], list(relations))
    adj: dict = {}
    for h, r, t in triples[keep].tolist():
        a = adj.setdefault(r, {})
        a.setdefault(h, set()).add(t)
        a.setdefault(t, set()).add(h)
    return adj


def gold_path_exists(adj: dict, topic: int, relation_sequence, gold) -> bool:
    """A path topic = e_0, e_1, ..., e_h with e_h in gold, no entity twice, whose j-th edge is a triple
    of relation r_j in either direction (ninth note; twelfth note: a path, not a walk)."""
    gold = {int(g) for g in gold}
    seq = list(relation_sequence)

    def extend(path: tuple, j: int) -> bool:
        if j == len(seq):
            return path[-1] in gold
        return any(e not in path and extend(path + (e,), j + 1)
                   for e in adj.get(seq[j], {}).get(path[-1], ()))
    return extend((int(topic),), 0)


def has_gold_path(triples: np.ndarray, topic: int, relation_sequence, gold) -> bool:
    """gold_path_exists over the given triples (e.g. the union of retrieved pages)."""
    return gold_path_exists(relation_adjacency(triples, set(relation_sequence)), topic, relation_sequence, gold)
