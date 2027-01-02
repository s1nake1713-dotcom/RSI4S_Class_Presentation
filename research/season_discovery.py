"""Agent-driven interface lookup, repeated-failure diagnosis and replanning."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .season_api import describe, failure, inventory, lookup, resolve, signature, trends, used
from .season_brain import Researcher, feedback
from .season_retry import single_thread


@dataclass
class Protocol:
    task: str
    seed: int

    def search(self, agent, row, state, evidence, retry):
        # No class name, import path, grid, past solutions or benchmark answers in
        # the initial query. The text completion decides what to look for.
        context = ("Search the offline Python API index for a fast implementation. "
                   "Choose the mechanism you want to investigate. Write only a short search query, "
                   "using 2 to 5 capability keywords or an exact class name. For manual math reply SKIP.")
        question = agent.ask("Meta", evidence + "\n" + context, "Query: ", 24, .8)
        query = (question.removeprefix("Query:").strip().splitlines() or [""])[0][:150]
        book = inventory(self.task)
        seed = self.seed*10000 + 2*row["id"] + int(retry)
        hits = lookup(query, book, state, seed) if query else []
        info = dict(query=query, hits=hits, choice="", detail="", intent="", retry=retry)
        row["lookups"].append(info)
        return info


class ToolResearcher(Researcher):
    def __init__(self, task, llm, profile, seed, goal=None, calibrate=False):
        super().__init__(task, llm, profile, seed, goal, calibrate)
        self.protocol = Protocol(task, seed)
        self.book = inventory(task)
        self.context = self.context.replace("multi-output regression", "matrix regression")
        self.context += (" The local catalog can search installed Python interfaces by name or capability. "
                         "A returned class advertises a compatible API; training can still fail.")

    def propose(self, row, rows, plan, left):
        self.record = row
        self.rows = rows
        state = trends(rows, self.book)
        row.update(discovery=state, lookups=row.get('lookups', []), mode="reconsider" if state["explore"] else "review")
        row["feedback"] = feedback(rows[-1]) if rows else "First experiment. No prior results."
        recent = "\n".join(feedback(r)[:300] for r in rows[-4:])
        best = max((r for r in rows if r["score"] is not None), key=lambda r:r["score"], default=None)
        if best:
            recent += "\nBest result: " + feedback(best)[:380]
        notes = [r["reflection"][:160] for r in rows[-5:] if r.get("reflection_ok")]
        if notes:
            recent += "\nPast interpretations to check: " + notes[-1]
        self.context_note = (f"Round {row['id']}; {int(left)} seconds left.\n"
                             + (recent if rows else plan[:430]))
        return self.design(row, state, self.context_note, retry=False)

    def design(self, row, state, evidence, retry):
        if state["explore"] or retry:
            evidence += (f"\nRepeated failures in recent rounds: {', '.join(state['repeated']) or 'none'}. "
                         f"No improvement in {state['plateau']} rounds. "
                         f"Recently unsuccessful or stalled APIs: {', '.join(state['avoid']) or 'none'}. "
                         "Change research direction. Choose an alternative mechanism yourself.")
        info = self.protocol.search(self, row, state, evidence, retry)
        text = describe(self.book, info["hits"]) or "No API results. Implement your own solution."
        msg = (evidence + "\nYour query: " + info["query"] + "\nLive API results:\n" + text
               + "\nPick an appropriate fast method. Give a concrete class name if applicable, "
               "a small number of hyperparameters and expected benefit. Preserve exact API spellings. "
               "You may also write pure numerical code. Do not invent class names. "
               "One proposal, two short sentences. No code or alternatives.")
        proposal = self.ask("Meta", msg, "I propose ", 96, .76 if state["explore"] else .58)
        choice = resolve(proposal, self.book)
        info.update(choice=choice, detail=signature(self.book, choice) if choice else "",
                    intent=proposal)
        row["hypothesis"] = proposal
        if self.task == "H":
            answer = self.ask("Meta", proposal + "\nPropose a retained fraction from 0.01 through 0.50. "
                              "Give just a decimal before training-only calibration.", "0.", 6, .6)
            match = re.match(r"0\.\d+", answer)
            if not match or not .01 <= float(match[0]) <= .50:
                raise ValueError("Proposed selection fraction outside [0.01,0.50]")
            row["fraction"] = round(float(match[0]), 5)
        return self.write(row, info, "")

    def write(self, row, info, correction):
        contract = ("Fit one model on X and the entire continuous matrix Y in a single fit(X,Y). "
                    "Return a matrix of predictions for Q in the ORIGINAL target units. "
                    "Never train one estimator per column. Apply fitted preprocessing to Q too."
                    if self.task == "V" else
                    "Use fit(X,y). Return one continuous score for each row in Q. "
                    "At least 20 different values are required. Use column 1 for probabilities.")
        msg = ("Proposal: " + info["intent"] + "\n" + correction + "\n"
               "Matching API details:\n" + info["detail"] + "\n" + contract
               + "\nWrite a complete executable Python body. Implement the proposed idea. "
               "Keep it fast. Use only supported keywords, random_state=42 when supported. "
               "No markdown, comments, metrics, data splits, helper examples or parallel jobs. "
               "Import all classes in the function. np is available. Use 4 to 12 lines.")
        # The only prefilled import is selected by a model-written proposal.
        prefix = self.sig + "\n    "
        if info["choice"]:
            prefix += info["detail"].splitlines()[0] + "\n    "
        raw = self.ask("Task", msg, prefix, 340, .4 if correction else .32)
        code, edits = single_thread(raw, self.task)
        if edits:
            self.record.setdefault("thread_changes", []).append(
                dict(attempt=1+int(bool(row["repairs"])), changes=edits))
        return code

    def repair(self, failed):
        row = self.record
        kind = failure(failed["error"])
        prior = row["lookups"][-1]
        if kind in ("duplicate", "shape", "runtime", "insufficient spread", "unavailable", "mismatch") or (
                kind in row["discovery"]["repeated"] and kind != "mismatch"):
            bad = used(failed, self.book) or prior["choice"]
            avoid = sorted(set(row["discovery"]["avoid"] + ([bad] if bad else [])))
            state = dict(row["discovery"], avoid=avoid, explore=True)
            note = f"Earlier proposal: {prior['intent'][:185]}\nFailure: {failed['error'][:175]}"
            return self.design(row, state, note, retry=True)
        note = ("Revise your code in response to this observed error: " + failed["error"][:220]
                + "\nEarlier program:\n" + failed["code"][:1250])
        return self.write(row, prior, note)
