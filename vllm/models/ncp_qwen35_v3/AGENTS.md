# Instructions for AI agents working in this directory

Read `README.md` in this directory first, in full, before reading or changing
any file here.

It is the design of this model as implemented: the two clocks and what a phase
is, the KV cache layout and why every group's page is the same size, what the
scheduler has to guarantee for a step to be describable, how a step is restated
from text positions into rows, the two ways the attention page is read, how
graphs are captured per phase, and the properties that must not regress.

The same applies to the engine files listed in its final section. This model's
correctness rests on properties of the engine that are not apparent from either
side on its own, so a change there is a change to this model.
