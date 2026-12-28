"""Fresh MAT_05 development splits using the frozen historical evaluator."""
from experiments.ablation import cache

SEEDS = tuple(range(30, 40))


if __name__ == "__main__":
    cache.SEEDS = SEEDS
    cache.main()
