# Compresso × SPEFTR

`examples/compresso/` is a recipe for [SPEFTR](https://github.com/lrei/simple_peft_recipe)
(Simple Parameter-Efficient Fine-Tuning Recipe). It uses Compresso as an
optional dataset-pruning step before `PESFT` training under a fixed
compute budget.

It mirrors SPEFTR's layout: copy `examples/compresso/` into a SPEFTR clone
and run the scripts from the clone's root as modules
(`uv run python -m examples.compresso.compresso_prune --help`). See
[examples/compresso/README.md](examples/compresso/README.md).
