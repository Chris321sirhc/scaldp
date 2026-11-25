# paper-repro. Everything runs through launch/, so a Slurm job and a local shell
# invoke the identical path.

.PHONY: help setup vendor smoke dry-run campaign test tasks compare equivalence

help:
	@echo "make setup      one-shot: sync, fix execstack, vendor, prove imports"
	@echo "make dry-run    print the exact command a smoke run would execute"
	@echo "make smoke      2M steps, 4 evals, reference arm, CartpoleBalance (~2 min)"
	@echo "make campaign   the real 50M run          (TASK=... SEED=... ~90 min)"
	@echo "make compare    both arms on one task, IQM + CI + the 5% gate (TASK=...)"
	@echo "make equivalence  actor-level numerical equivalence, CPU, seconds"
	@echo "make test       unit tests"
	@echo "make tasks      list the task table"
	@echo
	@echo "Every target takes TASK=, ARM=, SEED=, WANDB=. Examples:"
	@echo "  make smoke TASK=WalkerWalk SEED=1"
	@echo "  make campaign TASK=CartpoleBalance SEED=3 WANDB=offline"

setup:
	./launch/setup.sh

vendor:
	uv run python scripts/setup_vendor.py

dry-run:
	DRY_RUN=1 ./launch/train.sh

smoke:
	MODE=smoke ./launch/train.sh

campaign:
	MODE=campaign ./launch/train.sh

compare:
	uv run python scripts/compare.py --task $(or $(TASK),CartpoleBalance)

equivalence:
	uv run python -m equivalence.compare_terms

test:
	uv run python -m unittest discover -s tests -t . -v

tasks:
	@uv run python -c "from repro.registry import load_tasks; \
	[print(f'{t.name:18s} {t.backend:6s} {t.total_steps:>11,} steps  {t.num_envs} envs  anchor: {t.paper_anchor}') \
	 for t in load_tasks().values()]"
