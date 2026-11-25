# Thesis architecture at a glance

The thesis targets one unified multi-terrain **action-matching TruDi** policy: one
canonical-reverse student trained with a teacher action-distance reward, then used
without terrain labels at deployment. The frozen PPO specialists are a separate,
oracle-routed teacher ensemble for the comparison arm. The retained multi-head KD
stack is a candidate branch, not the current thesis path.

> **Profile/status boundary (Phase 1, 2026-08-23).** Base TruDi's repaired
> paper-aligned reverse-trajectory-KL objective is the canonical/current target, with
> shared parity work remaining; full paper parity is not delivered. The forward alternate
> shares the Base TruDi implementation/profile boundary and is implemented and locally
> smoke-verified, but has not been trained/evaluated as a campaign. It reproduces the
> separately old-sampled, mean-only `forward_kl_surrogate` archive-forward-cost
> calculation, not full mathematical forward KL, with no reported upstream-run provenance.
> The canonical base evidence is
> four independent terrain runs, not four heads. Frozen PPO specialists form a
> separate oracle-routed teacher ensemble; that teacher-side route supports training
> and evaluation of the comparison arm and is not a learned MoE. The future student
> uses one canonical-reverse policy plus a teacher action-distance reward and needs no
> terrain labels at deployment. `C-TruDi`/`CTrudi*`/`ctrudi` are compatibility/evidence
> identity names, not an algorithm claim.

> This page is a presentation layer: it authorizes no experiment or new technical decision. Authoritative decisions, status, and implementation details remain in the [decision register](../../.agent/decisions.md), [Run Register](../continuous/run-overview.md), [policy implementation reference](policy-training-modes.md), and [capability registry](../../.agent/capabilities.md).

```mermaid
flowchart TB
  subgraph ENVS["Headline environments — AVAILABLE / VALIDATED"]
    direction LR
    STAIRS["Stairs<br/>AVAILABLE"]:::ready
    SLOPES["Slopes<br/>AVAILABLE"]:::ready
    ROUGH["RandomRough<br/>AVAILABLE"]:::ready
    WAVES["Waves<br/>AVAILABLE"]:::ready
  end

  CONTRACT["SHARED POLICY CONTRACT — AVAILABLE / VALIDATED<br/>actor 285 = 98 proprio + 187 height-scan<br/>clean privileged critic 300<br/>action 29 @ 50 Hz"]:::ready
  UNOISE["HEADLINE Unoise — AVAILABLE / VALIDATED<br/>actor height-scan: add U[-0.1, 0.1], term scale 0.2<br/>critic scan stays clean<br/>v1 / FFS retained only for robustness comparison"]:::ready

  STAIRS --> CONTRACT
  SLOPES --> CONTRACT
  ROUGH --> CONTRACT
  WAVES --> CONTRACT
  CONTRACT --> UNOISE

  subgraph BASELANE["Base TruDi — shared implementation/profile boundary"]
    direction LR
    BASE["Canonical reverse profile — CURRENT REPAIRED OBJECTIVE<br/>paper-aligned target; shared parity work remains<br/>four independent terrain runs; not PPO, not four heads"]:::partial
    FORWARD["Forward alternate profile — IMPLEMENTED / SMOKE-VERIFIED<br/>archive launcher parity; no campaign training/evaluation<br/>emits forward_kl_surrogate only"]:::partial
  end
  SUP["Frozen PPO specialists — AVAILABLE / VALIDATED<br/>four independent terrain experts; separate from Base TruDi<br/>configs/karam_specialists + four *-spec aliases"]:::ready
  ROUTED["Oracle-routed PPO teacher ensemble — PARTIALLY IMPLEMENTED<br/>teacher-side hard route for comparison-arm training/evaluation<br/>not Base TruDi; not a learned MoE"]:::partial
  CORE["Multi-head KD stack — RETAINED CANDIDATE BRANCH<br/>shared encoder, four heads, routing + direct KD tested<br/>separate; not on the current thesis path"]:::partial
  TRUDI["ACTION-MATCHING TruDi STUDENT<br/>PRIMARY THESIS TARGET — IMPLEMENTED / TRAINED<br/>one canonical-reverse policy + teacher action-distance reward<br/>terrain-label-free at deployment"]:::primary
  ROLLOUT["Expert rollout + LeRobot assembly pipeline<br/>AVAILABLE / VALIDATED"]:::ready
  BC["Retrained LeRobot BC — PLANNED TRAINING<br/>carried default: privileged 285-D observation -> 29-D action"]:::planned
  DPPO["D-PPO comparison — PARTIALLY IMPLEMENTED<br/>simulator correctness smoke + exact reload validated<br/>production runner / campaign still planned"]:::partial

  UNOISE --> SUP
  UNOISE --> BASE
  UNOISE --> DPPO
  SUP -->|four independent PPO teachers| ROUTED
  ROUTED -.->|retained direct KD target; candidate branch| CORE
  BASE -->|canonical-reverse student profile| TRUDI
  ROUTED -->|teacher action-distance reward| TRUDI
  SUP -->|PPO expert trajectories| ROLLOUT
  ROLLOUT --> BC

  COMPARE["MATCHED COMPARISON SET — PLANNED BUILD / RUN<br/>our PPO reference | PPO teacher ensemble<br/>action-matching TruDi | D-PPO | retrained LeRobot BC"]:::planned
  SUP -->|PPO reference / teacher set| COMPARE
  ROUTED --> COMPARE
  TRUDI --> COMPARE
  DPPO --> COMPARE
  BC --> COMPARE

  IDENTITY["Legacy `ctrudi` / `C-TruDi` / `CTrudi*`<br/>compatibility + evidence identity across profiles<br/>not an algorithm claim"]:::planned
  IDENTITY -.-> BASE
  IDENTITY -.-> FORWARD

  subgraph PERCEPTION["Dashed future perception lane"]
    direction LR
    DEPTH["depth-history buffer contract — AVAILABLE<br/>5 x 1x58x87"]:::ready
    PROP["proprio-history buffer contract — AVAILABLE<br/>20 / 50 x 98"]:::ready
    RECON["perception reconstructor<br/>FUTURE DEPENDENCY"]:::planned
    SCAN["PLANNED OUTPUT<br/>187-D reconstructed scan + uncertainty"]:::planned
    DEPTH -.-> RECON
    PROP -.-> RECON
    RECON -.-> SCAN
  end
  SCAN -.->|replaces simulator scan| TRUDI

  subgraph LEGEND["Status legend"]
    direction LR
    L1["AVAILABLE / VALIDATED"]:::ready
    L2["PARTIALLY IMPLEMENTED"]:::partial
    L3["PLANNED TRAINING / BUILD"]:::planned
    L4["PRIMARY THESIS TARGET"]:::primary
  end

  classDef ready fill:#e7f6ec,stroke:#2e7d32,color:#163d20,stroke-width:2px;
  classDef partial fill:#fff4d6,stroke:#b26a00,color:#4a2c00,stroke-width:2px;
  classDef planned fill:#f1f3f5,stroke:#667085,color:#252a31,stroke-width:2px,stroke-dasharray:6 4;
  classDef primary fill:#e5efff,stroke:#175cd3,color:#102a56,stroke-width:4px;
```

```mermaid
flowchart LR
  LOCAL["Local<br/>Podman"]:::ready --> SIM["mjlab simulation image"]:::ready
  KIT["KIT<br/>Apptainer + Slurm"]:::ready --> SIM

  SIM --> SURFACES["AVAILABLE EXECUTION SURFACES<br/>PPO | routing | TruDi | D-PPO smoke<br/>evaluation | Viser"]:::ready
  SIM -->|neutral rollout shards| LEROBOT["isolated Torch-compatible image<br/>LeRobot assembly + training"]:::ready
  LEROBOT -->|checkpoint / inference bridge| SIM

  SURFACES --> EVIDENCE["REQUIRED COMPLETED-RUN PACKAGE<br/>checkpoint + matched metrics / CIs + latency<br/>rollout media + W&B evidence"]:::ready
  LEROBOT --> EVIDENCE
  SURFACES --> VISER["Viser<br/>interactive inspection"]:::ready

  classDef ready fill:#e7f6ec,stroke:#2e7d32,color:#163d20,stroke-width:2px;
```

- **Goal —** one unified TruDi locomotion policy across all four headline terrains.
- **Next dependency —** retain the current PPO teacher set; shared Base TruDi parity repairs landed 2026-08-24 (full parity is not claimed); the action-matching student runner is implemented and has trained the W3d stairs campaigns.
- **Comparison set —** our PPO reference, oracle-routed PPO teacher ensemble, action-matching TruDi, D-PPO, and retrained LeRobot BC.
- **Headline contract —** `285` actor / clean `300` critic / `29` action at `50 Hz`; actor scan alone gets Unoise.
- **Out of scope —** sim-to-real validation and any non-locomotion thesis claim.
