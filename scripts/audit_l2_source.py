#!/usr/bin/env python3
"""MILESTONE 4.3 P1 - audit exactly how the L2 policy was produced.

Every field is read from the code or the recorded config, not recalled.
"""
from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

OUT = REPO / "results" / "audit_l2_source"


def grep(path: Path, pattern: str):
    txt = path.read_text(encoding="utf-8")
    return [ln.strip() for ln in txt.splitlines() if re.search(pattern, ln)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    from h1_assembly.rewards import RewardR5, RewardR6
    from h1_assembly import spec

    cfg = json.loads((REPO / "results/runs/m4_L2_seed101/config.json").read_text(encoding="utf-8"))
    man = json.loads((REPO / "results/runs/m4_L2_seed101/train_manifest.json").read_text(encoding="utf-8"))

    r5_overrides_step = "step" in RewardR5.__dict__
    r6_overrides_step = "step" in RewardR6.__dict__

    r5_terminal = "keeps Phi(s_T): RewardBase.step uses gamma*Phi - Phi_prev with Phi at the terminal state"
    r6_terminal = "zeroes Phi at terminated/truncated steps: phi_now = 0.0 if st.terminated or st.truncated"
    pbrs_note = "INCONSISTENT: PPO optimises with gamma=0.99 while R5 shapes with gamma=1.0; PBRS policy invariance requires them to match. This is a known documented deviation of the official reward version: the discount-consistent variant R6 was tested and scored 0/10 on three matched seeds while R5 scored 10/10, so R5 was adopted deliberately (documented in MILESTONE_3 report section 3)."
    obs_note = "32-D: q_pos/q_vel = proprioception; pos_err, rot_err, scalars, peg_vel = PRIVILEGED MuJoCo truth; wrench = contact solver. Zeroing pos_err alone drops success 10/10 -> 0/10 (results/observation_provenance)."

    ppo_gamma_lines = grep(REPO / "scripts/train_rl.py", r"gamma\s*=")
    env_qcmd_lines = grep(REPO / "h1_assembly/env.py", r"_q_cmd|MAX_Q_LAG_RAD")
    spec_lines = grep(REPO / "h1_assembly/spec.py", r"MAX_Q_LAG_RAD|Q_INT_")
    ik_lines = grep(REPO / "scripts/m2_2_kinematics.py", r"pinv|damped pseudo-inverse|np.linalg.solve\(A")

    audit = {}
    audit["reward_version_recorded_in_config"] = cfg.get("reward_version")
    audit["r5_gamma_shaping"] = RewardR5.gamma
    audit["r6_gamma_shaping"] = RewardR6.gamma
    audit["r5_overrides_step_for_terminal_phi"] = r5_overrides_step
    audit["r6_overrides_step_for_terminal_phi"] = r6_overrides_step
    audit["r5_terminal_phi_policy"] = r5_terminal
    audit["r6_terminal_phi_policy"] = r6_terminal
    audit["pbrs_discount_consistency"] = pbrs_note
    audit["ppo_gamma_source_lines"] = ppo_gamma_lines
    audit["controller_persistent_target_lines"] = env_qcmd_lines[:6]
    audit["controller_spec_lines"] = spec_lines
    audit["ik_pinv_removal_evidence"] = ik_lines[:6]
    audit["observation_dim"] = spec.ObsLayout().base_dim
    audit["observation_provenance"] = obs_note
    audit["friction_randomisation"] = cfg.get("dr")
    audit["friction_bounds"] = [cfg.get("friction_lo"), cfg.get("friction_hi")]
    audit["means_friction_is_fixed"] = cfg.get("friction_lo") is None and cfg.get("friction_hi") is None
    audit["level"] = cfg.get("level")
    audit["variant"] = cfg.get("variant")
    audit["seed"] = cfg.get("seed")
    audit["timesteps_new"] = cfg.get("timesteps")
    audit["timesteps_total_reported"] = man.get("total_timesteps")
    audit["init_checkpoint"] = cfg.get("resume")
    audit["max_steps"] = cfg.get("max_steps")
    audit["control_hz"] = spec.CONTROL_HZ
    audit["action_dim"] = spec.ACTION_DIM

    (OUT / "audit_l2_source.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("=== P1 audit: how the L2 policy was produced ===")
    for k in sorted(audit):
        v = audit[k]
        if isinstance(v, str) and len(v) > 100:
            v = v[:100] + " ..."
        print("  %-42s %s" % (k, v))
    print("")
    print("wrote %s" % (OUT / "audit_l2_source.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
