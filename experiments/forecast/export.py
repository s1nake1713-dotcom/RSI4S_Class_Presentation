"""Export only transition-level forecasts after exact replay and before the privacy scan."""
import sys
from experiments.forecast.trial import previous, Graph, definition
from experiments.memory.source import require

verify_frozen = previous.previous.score.verify


def verify(args):
    # Verification, terminal identifiers and score plans refer to the original private schema.
    public, jobs = verify_frozen(args)
    for i, record in enumerate(public["seeds"]):
        allowed = {(f["parent"], f["model"], f["feature"]):set(f["failures"])
                   for f in record["archive"]["failures"]}
        for item in record["predictions"]:
            require(set(item) == {"stage", "parent", "model", "feature", "conditions",
                                  "expected", "basis", "selected"}, "Unexpected fields")
            key = item["parent"], item["model"], item["feature"]
            require(key in allowed and set(item["conditions"]) == allowed[key]
                    and item["stage"] in ("T01", "T02") and isinstance(item["selected"], bool)
                    and item["expected"] in ("通过", "拒绝") and isinstance(item["basis"], str)
                    and set(item["conditions"].values()) <= {"消失", "仍在"},
                    "Only allow registered feature-level judgments")
        require("forecasts" not in record, "Duplicate forecast table")
        public["seeds"][i] = {("forecasts" if k == "predictions" else k):v for k,v in record.items()}
    return public, jobs


if __name__ == "__main__":
    sys.argv.insert(1, "score")
    previous.Graph = Graph
    previous.definition = definition
    previous.previous.score.verify = verify
    previous.main()
