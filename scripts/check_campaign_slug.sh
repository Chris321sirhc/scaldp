#!/usr/bin/env bash
# check_campaign_slug.sh — campaign slug and results-tree slug validator.
#
# Plan 06-code Batch J (Plan 5 owns check_doc_layout.sh; that file is not touched).
# Four checks:
#
#   1. every `containers/kit/campaigns/*.env` and `configs/campaigns/*.yaml` name is a
#      date-first slug (^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$);
#   2. every CONFIG/cell config declaration a campaign .env makes is a literal value in
#      a form `submit.sh` accepts (plain, 'single'- or "double"-quoted, with or without
#      export), it is not empty or unparseable, and it names an existing config under
#      `configs/campaigns/` or the kept `configs/trudi/` defaults. A campaign-owned
#      overlay under `configs/campaigns/` must carry a live campaign slug prefix: the
#      owning .env's slug (Batch C's multi-file campaigns) or another live campaign's
#      slug (Batch E's cross-slug cell configs). Kept task defaults under
#      `configs/trudi/` are exempt from the prefix rule (Batch D). A campaign whose
#      ENTRY_POINT is one of train.sbatch's trainers must declare the base CONFIG.
#      Campaign files are parsed as text and never sourced or evaluated;
#   3. `docs/reports/<slug>/` and `logs/analysis/<slug>/` that share a slug share it
#      byte-identically, and a near-match (case, `-`/`_`/space separators, date-first
#      vs date-last) is a defect in either direction (2026-09-20 layout ADR §1a).
#      One-sided slugs are listed, not failed: bundles may predate the analysis output
#      root, and an analysis output may serve a live doc without a bundle (Plan 4's
#      logs taxonomy). A missing or empty logs root fails closed — the pairing cannot
#      be verified from nothing;
#   4. report-only: every `logs/kit/` name listed against the other trees
#      (cluster-written, informational, never fails).
#
# Usage:
#   scripts/check_campaign_slug.sh           # from repo root
#   scripts/check_campaign_slug.sh --quiet   # exit code only
#
# Exit status: 0 = clean, 1 = at least one check failed.
#
# `logs/` is gitignored data and may not exist in a worktree; checks 3-4 read it at
# $LOGS_ROOT (default <repo>/logs), so a worktree run can point at the main checkout's
# tree the way `gen_run_inventory.py --logs-root` does (Batch I note).

set -u
quiet=0
[[ "${1:-}" == "--quiet" ]] && quiet=1

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"
LOGS_ROOT="${LOGS_ROOT:-$REPO_ROOT/logs}"

pass=0
fail=0
report() {
  local status="$1"; shift
  case "$status" in
    PASS) pass=$((pass + 1)); [[ $quiet -eq 0 ]] && echo "PASS  $*" ;;
    FAIL) fail=$((fail + 1)); [[ $quiet -eq 0 ]] && echo "FAIL  $*" ;;
    *)    [[ $quiet -eq 0 ]] && echo "$status  $*" ;;
  esac
}

SLUG_RE='^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$'
TRAIN_ENTRY_RE='^(train_trudi_mjlab|train_trudi_action_matching)\.py$'

# The kept task defaults in configs/trudi/ (plan 06-code's Deferred table), with the
# documented shared/forward entries: shared.yaml is the shared base and
# forward.yaml/profile_forward.yaml are the forward-profile configs. Everything else
# under configs/trudi/ — campaign overlays, deferred test configs, the protected 500M
# configs — is not a task default and may not be a campaign's CONFIG.
KEPT_DEFAULTS="shared.yaml stairs.yaml slopes.yaml rough.yaml waves.yaml ant_flat.yaml ant_flat_vs_ppo.yaml action_matching_ant_flat.yaml action_matching_ant_flat_vs_ppo.yaml action_matching_stairs.yaml action_matching_student.yaml student.yaml forward.yaml profile_forward.yaml"

# Normalize a slug for near-match detection: lowercase, unify separators, and fold the
# date-last form (<slug>-YYYY-MM-DD) onto the date-first form. Two names that collide
# here but differ as bytes are exactly §1a's defect.
norm() {
  local s="$1"
  s="${s,,}"
  s="${s//_/-}"
  s="${s// /-}"
  while [[ "$s" == *--* ]]; do s="${s//--/-}"; done
  s="${s%-}"
  if [[ "$s" =~ ^(.*)-([0-9]{4}-[0-9]{2}-[0-9]{2})$ ]]; then
    s="${BASH_REMATCH[2]}-${BASH_REMATCH[1]}"
  fi
  printf '%s' "$s"
}

# Parse one literal assignment RHS exactly as submit.sh's sourcing would resolve it
# when the value is literal: bare token, 'single' or "double" quotes with no
# expansion. Prints the value and returns 0; returns 1 for anything unparseable
# (empty outside the empty-check, $-expansions, backticks, unbalanced quotes,
# trailing garbage, path traversal).
literal_value() {
  local rhs="$1" value=""
  if [[ "$rhs" =~ ^[[:space:]]*(#.*)?$ ]]; then
    value=""
  elif [[ "$rhs" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
    value="${BASH_REMATCH[1]}"
  elif [[ "$rhs" =~ ^\"([^\$\`\"\\]*)\"[[:space:]]*(#.*)?$ ]]; then
    value="${BASH_REMATCH[1]}"
  elif [[ "$rhs" =~ ^([^[:space:]\"\'\$\`\;\|\&\(\)]+)[[:space:]]*(#.*)?$ ]]; then
    value="${BASH_REMATCH[1]}"
  else
    return 1
  fi
  [[ "$value" == *..* ]] && return 1
  printf '%s' "$value"
}

# --- Check 1: campaign slugs are date-first ------------------------------------

bad_slugs=()
shopt -s nullglob
for f in containers/kit/campaigns/*.env configs/campaigns/*.yaml; do
  base="$(basename "$f")"
  base="${base%.*}"
  [[ "$base" =~ $SLUG_RE ]] || bad_slugs+=("$f")
done
if [[ ${#bad_slugs[@]} -eq 0 ]]; then
  report PASS "every campaign .env and campaign overlay name is a date-first slug"
else
  report FAIL "campaign name(s) not date-first ($SLUG_RE): ${bad_slugs[*]}"
fi

# --- Check 2: config declarations are literal, existing and in the two trees ---

campaign_slugs=()
for f in containers/kit/campaigns/*.env; do
  campaign_slugs+=("$(basename "$f" .env)")
done

bad_links=()
for f in containers/kit/campaigns/*.env; do
  entry_point=""
  array_spec=""
  base_state="absent"          # absent | valid | invalid
  cells_declared=" "           # " <idx>:<valid|invalid> " entries
  set_cell_state() {
    cells_declared="${cells_declared}${1}:${2} "
  }
  cell_state_of() {
    local entry
    entry="$(printf '%s' "$cells_declared" | tr ' ' '\n' | sed -n "s/^${1}:\(.*\)$/\1/p" | head -n 1)"
    printf '%s' "$entry"
  }
  while IFS= read -r line; do
    if [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?(CELL_([0-9]+)_)?CONFIG=(.*)$ ]]; then
      cell_index="${BASH_REMATCH[3]}"
      mark() {
        if [[ -z "$cell_index" ]]; then base_state="$1"; else set_cell_state "$cell_index" "$1"; fi
      }
      if ! cfg="$(literal_value "${BASH_REMATCH[4]}")"; then
        bad_links+=("$f: unparseable config declaration: $line")
        mark invalid
        continue
      fi
      if [[ -z "$cfg" ]]; then
        bad_links+=("$f: empty config declaration: $line")
        mark invalid
        continue
      fi
      if [[ ! -f "$cfg" ]]; then
        bad_links+=("$f -> $cfg (missing)")
        mark invalid
        continue
      fi
      case "$cfg" in
        configs/campaigns/*.yaml)
          overlay="$(basename "$cfg" .yaml)"
          owned=0
          for slug in "${campaign_slugs[@]}"; do
            if [[ "$overlay" == "$slug" || "$overlay" == "$slug"-* ]]; then
              owned=1
              break
            fi
          done
          if [[ $owned -eq 0 ]]; then
            bad_links+=("$f -> $cfg (no live campaign slug prefix)")
            mark invalid
            continue
          fi
          ;;
        configs/trudi/*.yaml)
          name="$(basename "$cfg")"
          if [[ " $KEPT_DEFAULTS " != *" $name "* ]]; then
            bad_links+=("$f -> $cfg (configs/trudi/ path is not a kept task default)")
            mark invalid
            continue
          fi
          ;;
        *)
          bad_links+=("$f -> $cfg (outside configs/campaigns/ and the kept configs/trudi/ defaults)")
          mark invalid
          continue
          ;;
      esac
      mark valid
    elif [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?ENTRY_POINT=(.*)$ ]]; then
      if entry_point="$(literal_value "${BASH_REMATCH[2]}")"; then :; else entry_point=""; fi
    elif [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?ARRAY=(.*)$ ]]; then
      if array_spec="$(literal_value "${BASH_REMATCH[2]}")"; then :; else array_spec=""; fi
    fi
  done < "$f"

  # Coverage: train.sbatch resolves each submitted cell to CELL_<n>_CONFIG when
  # declared (even when that declaration is bad — already reported above) and to the
  # base CONFIG otherwise. A submitted cell with no declaration at all cannot launch.
  if [[ "$entry_point" =~ $TRAIN_ENTRY_RE ]]; then
    submitted=()
    if [[ -z "$array_spec" ]]; then
      submitted=(0)
    elif [[ "$array_spec" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      lo="${BASH_REMATCH[1]}"
      hi="${BASH_REMATCH[2]}"
      if (( 10#$lo > 10#$hi )); then
        bad_links+=("$f: unparseable ARRAY declaration '$array_spec' (submitted cells cannot be checked)")
      else
        for ((i = 10#$lo; i <= 10#$hi; i++)); do submitted+=("$i"); done
      fi
    elif [[ "$array_spec" =~ ^[0-9]+$ ]]; then
      submitted=("$((10#$array_spec))")
    else
      bad_links+=("$f: unparseable ARRAY declaration '$array_spec' (submitted cells cannot be checked)")
    fi
    for c in ${submitted[@]+"${submitted[@]}"}; do
      state="$(cell_state_of "$c")"
      if [[ -z "$state" && "$base_state" == "absent" ]]; then
        bad_links+=("$f: no config declaration covers submitted cell $c")
      fi
    done
  fi
done
if [[ ${#bad_links[@]} -eq 0 ]]; then
  report PASS "every campaign config declaration is literal, exists and lands under a live slug or a kept task default"
else
  for item in "${bad_links[@]}"; do
    report FAIL "campaign config declaration: $item"
  done
fi

# --- Checks 3-4: the result trees, fail closed on an unusable logs root --------

report_slugs=()
for d in docs/reports/*/; do
  [[ -d "$d" ]] && report_slugs+=("$(basename "$d")")
done

if [[ -z "${LOGS_ROOT:-}" || ! -d "$LOGS_ROOT" ]]; then
  report FAIL "logs root missing or empty ('${LOGS_ROOT:-}') — the result-tree checks cannot verify from nothing; set LOGS_ROOT to the logs tree"
elif [[ ! -d "$LOGS_ROOT/analysis" ]]; then
  report FAIL "logs root has no analysis/ tree ($LOGS_ROOT) — treated as an empty logs root; set LOGS_ROOT to the logs tree"
else
  analysis_slugs=()
  for d in "$LOGS_ROOT"/analysis/*/; do
    [[ -d "$d" ]] && analysis_slugs+=("$(basename "$d")")
  done

  near_matches=()
  paired=0
  one_sided=()
  declare -A has_analysis=() has_report=() near_hit=()
  for r in "${report_slugs[@]}"; do
    for a in "${analysis_slugs[@]}"; do
      if [[ "$r" == "$a" ]]; then
        paired=$((paired + 1))
        has_analysis["$r"]=1
        has_report["$a"]=1
      elif [[ "$(norm "$r")" == "$(norm "$a")" ]]; then
        near_matches+=("docs/reports/$r <-> logs/analysis/$a")
        near_hit["$r"]=1
        near_hit["$a"]=1
      fi
    done
  done
  for r in "${report_slugs[@]}"; do
    [[ -n "${has_analysis[$r]:-}${near_hit[$r]:-}" ]] || one_sided+=("docs/reports/$r")
  done
  for a in "${analysis_slugs[@]}"; do
    [[ -n "${has_report[$a]:-}${near_hit[$a]:-}" ]] || one_sided+=("logs/analysis/$a")
  done

  if [[ ${#near_matches[@]} -eq 0 ]]; then
    report PASS "report/analysis slugs shared across trees are byte-identical (no near-match)"
  else
    for item in "${near_matches[@]}"; do
      report FAIL "near-match slug (ADR §1a calls for the byte-identical name): $item"
    done
  fi
  if [[ $paired -gt 0 ]]; then
    report PASS "$paired report/analysis slug pair(s) present in both trees"
  fi
  for item in "${one_sided[@]}"; do
    report INFO "one-sided (listed, not failed — pre-§1a bundle or live-doc analysis output): $item"
  done

  # --- Check 4: logs/kit names against the other trees (report-only) -----------
  if [[ -d "$LOGS_ROOT/kit" ]]; then
    kit_unmatched=0
    for d in "$LOGS_ROOT"/kit/*/; do
      [[ -d "$d" ]] || continue
      name="$(basename "$d")"
      seen=""
      [[ -e "containers/kit/campaigns/$name.env" ]] && seen="$seen campaigns"
      [[ -e "docs/reports/$name" ]] && seen="$seen reports"
      [[ -e "$LOGS_ROOT/analysis/$name" ]] && seen="$seen analysis"
      compgen -G "configs/campaigns/${name}*.yaml" >/dev/null && seen="$seen overlays"
      if [[ -n "$seen" ]]; then
        report INFO "logs/kit/$name ->$seen"
      else
        kit_unmatched=$((kit_unmatched + 1))
        report INFO "logs/kit/$name -> (no campaign/report/analysis slug; run-dir name, informational)"
      fi
    done
    report INFO "logs/kit: $kit_unmatched name(s) without a shared slug (listed above, informational)"
  else
    report INFO "logs/kit absent at $LOGS_ROOT (check 4 has nothing to list)"
  fi
fi

# --- Summary ------------------------------------------------------------------

if [[ $quiet -eq 0 ]]; then
  echo
  echo "=== $pass passed, $fail failed ==="
fi
[[ $fail -eq 0 ]]
