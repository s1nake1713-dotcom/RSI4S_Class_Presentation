"""Keep the prior trial's inputs, gate, replay and post-freeze diagnostics intact."""
from experiments.retest import trial as previous
from .design import Graph
from .policy import HERE

base_definition = previous.definition


def definition(root):
    plan = base_definition(root)
    for name in ("policy.py", "design.py", "protocol.md", "trial.py"):
        plan["code"]["forecast/"+name] = previous.tr.digest(HERE/name)
    return plan


if __name__ == "__main__":
    previous.Graph = Graph
    previous.definition = definition
    previous.main()
