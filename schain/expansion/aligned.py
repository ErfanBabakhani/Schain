"""Sequential multi-action LinUCB and its durable arrival-level controller."""

import json
import math
from datetime import datetime, timezone

import numpy as np

from .. import state
from .adaptive import ACTIONS, LinUCB, normalize_reward

POLICY = "aligned_linucb"
VERSION = "sequential-multi-action-v1"
CHECKPOINT = "aligned_selection"
COMPLETE = {"completed_positive", "completed_zero", "failed_zero"}


def positive(value, name, *, zero=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"aligned {name} must be a finite number") from None
    if not math.isfinite(value) or value < 0 or (not value and not zero):
        raise ValueError(f"aligned {name} must be {'nonnegative' if zero else 'positive'} and finite")
    return value


def settings(selection, *, horizon=None, deterministic=False):
    if selection.get("snippet_batch_size", 1) != 1 or selection.get("warmup_candidates", 0) != 0:
        raise ValueError("aligned_linucb requires snippet_batch_size: 1 and warmup_candidates: 0")
    enabled = selection.get("allowed_actions", list(ACTIONS))
    if not isinstance(enabled, list) or not enabled or any(a not in ACTIONS for a in enabled) or len(set(enabled)) != len(enabled):
        raise ValueError("aligned allowed_actions must contain unique paid modes. Skip is implicit.")
    actions = [action for action in ACTIONS if action in enabled]
    rewards = selection.get("reward_weights") or {}
    if rewards.get("new_supply_edge", 1) != 1 or rewards.get("clip_max", 5) != 5:
        raise ValueError("aligned_linucb uses the SChain operational reward min(5, new edges) / 5")
    controller = selection.get("budget_controller") or {}
    if (controller.get("type", "batch_virtual_queue") != "batch_virtual_queue"
            or controller.get("gain_scaling", "sqrt_horizon") != "sqrt_horizon"):
        raise ValueError("aligned controller requires batch_virtual_queue with sqrt_horizon gain")
    if deterministic:
        if controller.get("horizon_mode", "fixed") != "fixed" or controller.get("expected_batches") is not None:
            raise ValueError("known-charge replay takes its fixed horizon from the manifest")
        mode = "fixed"
    else:
        mode = controller.get("horizon_mode", "forecast")
        if mode != "forecast":
            raise ValueError("live aligned selection requires horizon_mode: forecast")
        horizon = controller.get("expected_batches")
    horizon = positive(horizon, "expected_batches (set an explicit live forecast or replay manifest)")
    if not horizon.is_integer():
        raise ValueError("aligned expected_batches must be an integer")
    cost_model = selection.get("cost_model") or {}
    regime = "deterministic_manifest" if deterministic else "actual_tokens"
    if cost_model.get("type", regime) != regime:
        raise ValueError(f"aligned execution requires cost_model.type: {regime}")
    confidence = selection.get("confidence") or {}
    confidence_mode = confidence.get("mode", "self_normalized")
    if confidence_mode == "self_normalized":
        bound = confidence.get("parameter_norm_bound")
        bounds = {a: positive(bound.get(a) if isinstance(bound, dict) else bound,
                              f"confidence.parameter_norm_bound for {a} (supply a justified bound)", zero=True)
                  for a in actions}
        eta = positive(confidence.get("failure_probability", .01), "confidence.failure_probability")
        if eta >= 1:
            raise ValueError("aligned confidence.failure_probability must be below 1")
        noise = confidence.get("noise_scale", .5)
        radii = {"parameter_bounds": bounds, "failure_probability": eta,
                 "noise_scales": {a: positive(noise.get(a) if isinstance(noise, dict) else noise,
                                               f"confidence.noise_scale for {a}", zero=True) for a in actions}}
    elif confidence_mode == "heuristic" and not deterministic:
        radii = {"alpha": positive(confidence.get("alpha", .5), "heuristic confidence.alpha", zero=True)}
    else:
        raise ValueError("known-charge replay requires self_normalized confidence. Live may use heuristic confidence.")
    cap = cost_model.get("transaction_token_cap")
    if cap is not None:
        if deterministic:
            raise ValueError("known-charge replay uses manifest costs, not transaction_token_cap")
        cap = positive(cap, "cost_model.transaction_token_cap")
        if not cap.is_integer():
            raise ValueError("aligned transaction_token_cap must be an integer")
        cap = int(cap)
    diagnostics = selection.get("diagnostics") or {}
    return {"actions": actions, "horizon": int(horizon), "horizon_mode": mode, "regime": regime,
            "cost_reference_tokens": positive(controller.get("cost_reference_tokens", 1000), "cost_reference_tokens"),
            "gain": positive(controller.get("gain_coefficient", 1), "gain_coefficient") * math.sqrt(horizon),
            "ridge": positive(selection.get("ridge_lambda", 1), "ridge_lambda"),
            "confidence": {"mode": confidence_mode, **radii}, "transaction_token_cap": cap,
            "decision_trace": bool(diagnostics.get("decision_trace", True)),
            "structural": bool(diagnostics.get("structural", True)),
            "allocation": bool(diagnostics.get("allocation", True))}


def contexts_array(contexts):
    values = np.asarray(contexts, dtype=float)
    if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("aligned contexts must have eight finite coordinates in [0, 1]")
    return values


def optimistic_scores(model, contexts, spec):
    """Return per-action diagnostics using Cholesky solves and log determinants."""
    x = contexts_array(contexts)
    confidence = spec["confidence"]
    for action in spec["actions"]:
        index = ACTIONS.index(action)
        factor = np.linalg.cholesky(model.A[index])
        solved = np.linalg.solve(factor, x.T)
        leverage = np.maximum(0, np.einsum("ij,ij->j", solved, solved))
        mean = x @ model.W[index]
        logdet_ratio = max(0.0, float(2 * np.log(np.diag(factor)).sum() - 8 * math.log(model.ridge_lambda)))
        if confidence["mode"] == "self_normalized":
            beta = (math.sqrt(model.ridge_lambda) * confidence["parameter_bounds"][action]
                    + confidence["noise_scales"][action] * math.sqrt(
                        logdet_ratio + 2 * math.log(len(spec["actions"]) / confidence["failure_probability"])))
        else:
            beta = confidence["alpha"]
        upper = mean + beta * np.sqrt(leverage)
        for i in range(len(x)):
            yield i, action, {"predicted_reward": float(mean[i]), "leverage": float(leverage[i]),
                              "confidence_radius": beta, "logdet_ratio": logdet_ratio,
                              "unclipped_ucb": float(upper[i]), "clipped_ucb": float(np.clip(upper[i], 0, 1)),
                              "action_observation_count": model.counts[action]}


class AlignedJournal:
    """One SQLite transaction commits a state transition and its associated audit event."""

    def __init__(self, connection, spec, budget, *, policy=POLICY):
        self.db = connection
        self.spec = spec
        self.policy = policy
        connection.execute("""CREATE TABLE IF NOT EXISTS aligned_events (
            seq INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL
        )""")
        saved = state.run_value(connection, CHECKPOINT)
        if saved and (saved["version"], saved["spec"], saved["policy"]) != (VERSION, spec, policy):
            raise ValueError("incompatible aligned checkpoint version, policy or controller configuration")
        self.model = LinUCB.from_dict(saved["model"]) if saved else LinUCB(spec["ridge"])
        self.data = saved or {"version": VERSION, "policy": policy, "spec": spec, "budget": int(budget),
                              "queue": 0.0, "charged": 0, "nonselection": 0, "current": None,
                              "closed": {}, "pending": None, "decisions": 0, "reward": 0.0,
                              "history": {}, "width": 0.0, "outcomes": {}, "auxiliary": {}}
        if budget < self.data["budget"] or (deterministic(spec) and budget != self.data["budget"]):
            raise ValueError("incompatible aligned budget. Fixed-charge checkpoints cannot change budget.")
        if not saved:
            self.save("initialized", effective_budget=budget, settings=spec)
        elif budget > self.data["budget"]:
            old = self.data["budget"]
            self.data["budget"] = budget
            self.save("budget_extended", old_budget=old, new_budget=budget,
                      old_target=old / spec["horizon"], new_target=budget / spec["horizon"],
                      open_batch_target=self.current["nominal_batch_target"] if self.current else None,
                      controller_settings=spec)

    @property
    def current(self):
        return self.data["current"]

    @property
    def pending(self):
        return self.data["pending"]

    @property
    def remaining(self):
        return self.data["budget"] - self.data["charged"] - self.data["nonselection"]

    def save(self, kind, **payload):
        self.data["model"] = self.model.to_dict()
        with self.db:
            self.db.execute("INSERT INTO expansion_run_state VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            (CHECKPOINT, json.dumps(self.data, allow_nan=False)))
            self.db.execute("INSERT INTO aligned_events(timestamp,kind,payload) VALUES(?,?,?)", (
                datetime.now(timezone.utc).isoformat(), kind,
                json.dumps({"policy": self.policy, "policy_version": VERSION, **payload}, allow_nan=False),
            ))

    def sync_nonselection(self, physical_spend):
        if self.pending:
            raise ValueError("settle the pending aligned transaction before classifying other spend")
        delta = physical_spend - self.data["charged"] - self.data["nonselection"]
        if delta < 0 or delta > self.remaining:
            raise ValueError("aligned controller and physical ledger do not reconcile")
        if delta:
            self.data["nonselection"] += delta
            self.save("nonselection_tokens", actual_charged_cost=delta, remaining_global_balance=self.remaining)

    def open(self, arrival_id, menu, *, metadata=None, safe_prefix=None):
        if arrival_id in self.data["closed"]:
            return False
        if self.current:
            if self.current["arrival_id"] != arrival_id:
                raise ValueError("another aligned arrival is already open")
            return True
        self.data["current"] = {"arrival_id": arrival_id, "opening_queue": self.data["queue"],
                                "cumulative_batch_charge": 0, "opening_global_balance": self.remaining,
                                "remaining_global_balance": self.remaining,
                                "nominal_batch_target": self.data["budget"] / self.spec["horizon"],
                                "batch_closed": False, "queue_after_close": None,
                                "controller_version": VERSION, "menu": menu, "consumed": [],
                                "metadata": metadata or {}, "safe_prefix": safe_prefix}
        self.save("arrival_opened", **self.current, opening_price=self.price(opening=True))
        return True

    def price(self, *, opening=False):
        spend = 0 if opening else self.current["cumulative_batch_charge"]
        return ((self.current["opening_queue"] + spend) / self.spec["cost_reference_tokens"]) / self.spec["gain"]

    def choose(self, candidates, contexts, estimates, reservations=None):
        if not candidates:
            return None, []
        if self.pending:
            raise ValueError("aligned selection requires immediate feedback before another choice")
        reservations = estimates if reservations is None else reservations
        scored = []
        for i, action, scores in optimistic_scores(self.model, contexts, self.spec):
            if action not in estimates[i] or candidates[i] in self.current["consumed"]:
                continue
            cost, reserve = estimates[i][action], reservations[i][action]
            if cost <= 0 or reserve <= 0:
                raise ValueError("aligned paid costs and reservations must be positive")
            score = scores["clipped_ucb"] - self.price() * cost / self.spec["cost_reference_tokens"]
            scored.append({"document_id": candidates[i], "selected_action": action,
                           "pre_action_features": list(map(float, contexts[i])), "estimated_cost": cost,
                           "reserved_cost": reserve, "affordable": reserve <= self.remaining,
                           "selected_score": score, **scores})
        eligible = [row for row in scored if row["affordable"] and row["selected_score"] > 0]
        best = min(eligible, key=lambda row: (-row["selected_score"], row["document_id"],
                                             ACTIONS.index(row["selected_action"])), default=None)
        return best, scored

    def select(self, choice, *, trace=None, evidence=None):
        if self.pending or choice["document_id"] in self.current["consumed"] or choice["reserved_cost"] > self.remaining:
            raise ValueError("aligned action is already consumed, pending or unaffordable")
        self.data["decisions"] += 1
        self.data["pending"] = {**choice, "decision_id": self.data["decisions"],
                                "arrival_id": self.current["arrival_id"], "allowed_actions": self.spec["actions"],
                                "opening_queue": self.current["opening_queue"], "opening_price": self.price(opening=True),
                                "within_batch_price": self.price(),
                                "batch_spend_before": self.current["cumulative_batch_charge"],
                                "remaining_budget_before": self.remaining, "transaction_status": "selected",
                                **(evidence or {})}
        self.save("decision_selected", **self.pending, candidates=trace if self.spec["decision_trace"] else None)

    def dispatch(self, **payload):
        self.pending.update(transaction_status="dispatching", **payload)
        self.save("transaction_dispatched", **self.pending)

    def settle(self, charge, transaction_status, *, new_edges=None, detail=None, embedding=None):
        if not self.pending or type(charge) is not int or not 0 <= charge <= self.remaining:
            raise ValueError("aligned settlement is missing or would violate the global budget")
        if deterministic(self.spec) and charge != self.pending["reserved_cost"]:
            raise ValueError("known-charge settlement must match the manifest")
        row = {**self.pending, **(detail or {}), "actual_charged_cost": charge,
               "charged_cost_regime": self.spec["regime"], "transaction_status": transaction_status}
        if transaction_status not in COMPLETE | {"censored"}:
            raise ValueError("unknown aligned feedback status")
        if transaction_status == "censored" and deterministic(self.spec):
            raise ValueError("known-charge replay requires resolved feedback")
        if transaction_status in COMPLETE:
            if new_edges is None or new_edges < 0 or ((transaction_status == "completed_positive") != (new_edges > 0)):
                raise ValueError("resolved feedback status disagrees with its new edge count")
            reward = normalize_reward(new_edges)
            if self.policy != "legacy":
                self.model.update(row["selected_action"], row["pre_action_features"], reward)
            self.data["reward"] += reward
            history = self.data["history"]
            if embedding is not None:
                history.setdefault(self.current["metadata"].get("origin", ""), []).append(embedding)
        else:
            reward = None
        self.data["charged"] += charge
        self.current["cumulative_batch_charge"] += charge
        self.current["remaining_global_balance"] = self.remaining
        self.current["consumed"].append(row["document_id"])
        self.data["pending"] = None
        outcomes = self.data["outcomes"]
        outcomes[transaction_status] = outcomes.get(transaction_status, 0) + 1
        self.data["width"] += max(0, row.get("clipped_ucb", 0) - row.get("predicted_reward", 0))
        self.save("transaction_settled", **row, reward=reward, raw_new_edges=new_edges,
                  batch_spend_after=self.current["cumulative_batch_charge"], remaining_budget_after=self.remaining,
                  reservation_refund=max(0, row["reserved_cost"] - charge),
                  reservation_overrun=max(0, charge - row["reserved_cost"]),
                  observations=self.model.counts)
        return reward

    def skip(self, document_id, reason):
        """Consume an unexecuted opportunity for a sequential comparison adapter."""
        if self.pending or document_id in self.current["consumed"]:
            raise ValueError("cannot skip a consumed or pending opportunity")
        self.current["consumed"].append(document_id)
        self.save("candidate_unexecuted", arrival_id=self.current["arrival_id"], document_id=document_id, reason=reason)

    def close(self, reason, *, trace=None):
        if not self.current:
            return False
        if self.pending:
            raise ValueError("cannot close an arrival with unresolved settlement")
        arrival = self.current
        self.data["queue"] = max(0, arrival["opening_queue"] + arrival["cumulative_batch_charge"]
                                 - arrival["nominal_batch_target"])
        arrival.update(batch_closed=True, queue_after_close=self.data["queue"], remaining_global_balance=self.remaining,
                       close_reason=reason, opening_price=self.price(opening=True))
        self.data["closed"][arrival["arrival_id"]] = {key: value for key, value in arrival.items()
                                                      if key not in ("menu", "consumed")}
        self.data["current"] = None
        self.save("arrival_closed", **arrival, candidates=trace if self.spec["decision_trace"] else None)
        return True


def deterministic(spec):
    return spec["regime"] == "deterministic_manifest"
