"""Run and replay the same four paths, including numeric response validation."""
from experiments.retest import trial as previous
from experiments.hybrid import run
from .design import Graph
from .policy import HERE, number

base_definition = previous.definition
base_validate = run.validate_action


def definition(root):
    plan = base_definition(root)
    for prefix, files in (("forecast", ("design.py", "policy.py")),
                          ("calibration", ("design.py", "policy.py", "protocol.md", "trial.py"))):
        for name in files:
            plan["code"][prefix+"/"+name] = previous.tr.digest(HERE.parent/prefix/name)
    return plan


def validate_action(out, data, api):
    base_validate(out, data, api)
    for key, val in out.items():
        if key.startswith("test_") and key.endswith(("_delta", "_sd", "_worse")):
            number(key, val)


if __name__ == "__main__":
    run.validate_action = validate_action
    previous.Graph = Graph
    previous.definition = definition
    previous.main()
