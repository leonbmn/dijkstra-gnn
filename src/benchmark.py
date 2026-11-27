from src.graphs import erdos_renyi, star, watts_strogatz

SIZES = (16, 64, 256, 1024)
SEEDS = {"val": range(100, 110), "test": range(0, 100)}  # test: 100 graphs per family and size (seeds 0-9 as before)


def benchmark(beta, split="test", sizes=SIZES):
    """Evaluation graphs: Erdős–Rényi, Watts–Strogatz, and star graphs."""
    graphs = {}
    for n in sizes:
        seeds = SEEDS[split]
        graphs[f"er_{n}"] = [erdos_renyi(n, 6.4, s) for s in seeds]
        graphs[f"ws_{n}"] = [watts_strogatz(n, 4, 0.1, s) for s in seeds]
        graphs[f"star_{n}"] = [star(beta, n)]
    return graphs
