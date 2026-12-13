"""Factory for units_cli --compare moe_swiglu_softcap=cand/glu_compiled.py:candidate --extra examples/glu_unit.py:
the softcapped SwiGLU with compiled recompute from examples/glu_unit.py (sent as module glu_unit,
without copying the code)."""

from glu_unit import FACTORIES

candidate = FACTORIES["recompute_compiled"]
