"""Making a piece: problem files, control primitives and controllers.

Three layers, each replaceable without touching the others:

1. A problem (`schedule.py`, a TOML file): the starting gather and a list of stages. A stage has a
   goal, which is a curve with tolerances, and a strategy, which is primitives in sequence or in
   parallel. This is the discrete, non-differentiable part.
2. Primitives (`primitives.py`): what to do and within which limits, such as "jack the neck to
   20 mm". Each declares its parameters, the resources it uses and its regime of validity.
3. Controllers (`primitives.py`): how to do it. Given the state, they return inputs held over one
   control interval: tool acceleration, breath and place. One primitive may have several.

A stage's strategy maps the state it starts from to a set of shapes, as primitive parameters range
over their bounds and controllers over their choices: its forward reachable set. An estimate of that
set would let a planner accept or reject a goal curve without running this simulator. The pieces it
needs are here (`Primitive.params` with bounds, `Primitive.regime`, `Goal.error`), the estimate is not.
"""
