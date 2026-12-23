from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 42
    users: int = 30_000
    items: int = 10_000
    history: float = 0.60
    attraction: float = 0.25
    graph_degree: int = 32
    restart: float = 0.40
    hops: int = 4
    graph_k: int = 120
    text_k: int = 40
    topics: int = 80
    shrinkage: float = 10.
    prior: float = 30.
    rrf: int = 20
    budget: int = 100
    k: int = 10
    threads: int = 4
